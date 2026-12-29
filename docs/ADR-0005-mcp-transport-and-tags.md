# ADR-0005: Reliable MCP stdio transport, wire-level tool tags, and sandboxed subprocess stdio isolation

## Status

Accepted — post-Phase-2 fixes. Supersedes the Windows-flakiness notes in
ADR-0002.

## Context

Live testing of specialist requests surfaced three defects that made MCP tools
unusable or unsafe:

1. **MCP connect and tool calls hung on Windows.** `MCPClient` entered the
   `stdio_client` stack and constructed a `ClientSession` without entering the
   session context manager, so the session's receive loop never started and
   requests queued behind it timed out. Running anyio task groups/cancel
   scopes from the main API loop also conflicts with caller-side cancellation,
   and resolving a cross-thread asyncio future directly does not reliably wake
   the awaiting loop on Windows.
2. **Tool tags were dropped between server and agent.** Each server's
   `list_tools()` returned MCP `Tool` objects without tags and `MCPClient`
   hardcoded `"tags": []`, so the agent could not tell read tools from
   write/destructive tools. `_is_gated()` treated empty tags as ungated
   (fail-open), which would bypass approval gating.
3. **Sandboxed child processes inherited the MCP JSON-RPC stdin pipe.** Any
   Python subprocess started by an MCP server (`coding_server._run_sandboxed`,
   `git_server._git`) blocked on startup until its timeout when stdin was the
   protocol pipe. Separately, `TimeoutExpired.stdout` is `str` when `text=True`
   but the code called `.decode()` on it.

## Decision

### 1. One background task owns the whole MCP session

Each `MCPClient` starts a dedicated daemon thread running a single long-lived
asyncio task (`_serve`). That task enters and exits `stdio_client` and
`ClientSession` in the same task (same anyio cancel scope), handles
`connect`/`call`/`close` commands sequentially from a queue, and resolves the
caller's future back on the main loop via `call_soon_threadsafe`. Commands use
separate timeouts: `connect_timeout=10s` and `call_timeout=30s` (larger than
the server-side sandbox timeout). If a connect finishes after the caller timed
out, the session is torn down instead of being left connected.

### 2. Tool tags travel over the wire in MCP `Tool._meta`

Every server's `list_tools()` now sets
`_meta={"tags": list(t["tags"])}` on each `Tool`. `MCPClient` extracts those
tags into its discovered tool map. `BaseAgent._is_gated()` fails closed:
missing or empty tags are conservatively treated as gated, and only `read`
tools run without approval.

### 3. Subprocesses never inherit the protocol stdin

`coding_server._run_sandboxed` and `git_server._git` pass
`stdin=subprocess.DEVNULL`. Timeout output handling accepts `str`. Contract
and integration tests now run MCP stdio subprocess tests on Windows as well
as POSIX (the platform skip was removed).

## Consequences

- MCP servers connect in ~1.2s and tool calls execute on Windows and POSIX.
  The previous `mcp_connect_failed` LLM-only fallback is no longer triggered
  in normal operation.
- Tool tags flow end-to-end: read tools (`code.debug`, `search.search`)
  execute directly; write/destructive tools (`code.generate`, `mail.draft`,
  `mail.send`) raise `ApprovalRequired` and produce the `approval_required`
  SSE event before any side effect. Verified live.
- One MCP command runs at a time per client; this is sufficient because each
  agent owns its own client/server pair.
- Sandboxed children can no longer read or block on JSON-RPC protocol bytes
  from stdin.

## Tests

- `tests/integration/test_mcp_client.py` (now enabled on Windows): real stdio
  round-trips for coding and search servers, including discovered tags.
- `tests/integration/test_mcp_tools.py`: sandbox timeout path returns `-1`
  and a string `stdout`.
- `tests/unit/test_agent.py`: empty tags are gated.

## Related

- `docs/ADR-0002-mcp-server-architecture.md`
- `docs/ADR-0004-streaming-direct-chat-session-persistence.md`
