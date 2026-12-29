# ADR-0002: Dedicated stdio MCP server per agent, with tool tags in manifest

## Status

Accepted — Phase 2 (transport and tag propagation updated by ADR-0005)

## Context

The spec requires six specialised agents, each with its own dedicated MCP
server and allowed to use only that server's tools (architecture rule 3).
Every tool must be tagged read/write/destructive (rule 5), and write/
destructive tools trigger a human-approval interrupt (rule 5).

Two design questions are not settled by the spec:

1. How are MCP servers hosted (stdio subprocess vs HTTP vs in-process)?
2. Where do tool read/write/destructive tags live, given the MCP protocol
   itself carries no such tag?

## Decision

1. **One stdio subprocess MCP server per agent**, under `mcp_servers/`.
   Each agent's `BaseAgent` owns an `MCPClient` that launches its server
   via `sys.executable <server_module.py>` over stdio using the official
   `mcp` Python SDK (`ClientSession` + `stdio_client`). Tools are
   discovered via `list_tools()` at startup and re-discovered on `reconnect`
   (rule 3). Agents call tools only through their own client — never the
   coordinator, never another agent (rules 2, 3, 4).

2. **Tags live in each server's `TOOLS` manifest** (a list of
   `ToolManifest` dicts with `name`, `description`, `inputSchema`, `tags`).
   The MCP `Tool` schema has no tag field, so `list_tools()` publishes the
   tags on the wire via `Tool._meta = {"tags": [...]}` (ADR-0005) and
   `BaseAgent._is_gated()` decides whether a tool needs approval. Contract
   tests verify every tool carries a valid tag and that write/destructive
   tools are gated.

3. **Tool business logic is separated from transport.** Each server exposes
   module-level `handle_*` coroutines that the `call_tool()` dispatcher
   invokes. `MCPClient` runs the stdio session on a dedicated background
   task/thread (ADR-0005), so subprocess integration tests now run on Windows
   as well as POSIX; the `handle_*` logic is also tested directly without
   spawning processes.

## Consequences

### Positive

- Matches the spec exactly: six separate MCP server processes, one per
  agent, with per-agent tool allow-lists.
- Clear separation of transport (stdio) from business logic (`handle_*`);
- Contract tests run on any platform; subprocess integration tests run on
  Windows and Linux CI.
- Tool tags are explicit, machine-checkable, and propagate over MCP.

### Negative / Risks

- Six MCP subprocesses plus Postgres/Redis is heavier than in-process;
  mitigated by Docker Compose.
- The `mcp` stdio transport needed a dedicated background task/thread on
  Windows (cancel-scope + thread wakeups); resolved in ADR-0005 and covered
  by integration tests on all platforms.
- Tool tags are not part of the core MCP schema, so they are carried in
  `Tool._meta`; a remote MCP server would need to publish `_meta.tags` too.

## Alternatives considered

- In-process MCP servers: rejected — spec mandates separate processes.
- HTTP/SSE MCP servers: rejected for Phase 2; adds network complexity
  with no benefit for local agents. Could be revisited for remote agents.
- Embedding tags in tool names (e.g. `destructive.git.push`): rejected —
  ugly and couples tag to name; manifest tag is cleaner.

## Related

- `docs/Multi-agent platform build plan and prompt.md` §3 rule 3, §5, §8
- `docs/ADR-0001-monorepo-modular-monolith.md`
