# ADR-0004: Direct general chat, native token streaming, interim SQLite session persistence

## Status

Accepted (post-Phase-2 bug fixes; superseded in part by Phase 3 Postgres store).

## Context

Live use of the Phase 2 platform surfaced three problems:

1. **Every message invoked the Coding Agent.** The registry routed by raw
   substring keyword hints, and general messages matched coding keywords or
   fell through to the first agent instead of being answered directly by the
   coordinator.
2. **Responses were not truly streamed.** The LLM layer only exposed a
   non-streaming `complete()` call; answers arrived whole and were then sliced
   into token events, so users waited for the entire generation before seeing
   text.
3. **Sessions and history disappeared.** Sessions lived in an in-memory store
   from Phase 1, so every backend restart lost the session list, conversation
   history, and follow-up context (the model could not answer "what is my
   name?" after being told).

## Decision

### 1. Coordinator answers general conversation directly

`Coordinator` checks `AgentRegistry.route(task)` before every turn. When no
specialist intent matches — greetings, questions, explanations, small talk,
follow-ups — it streams the reply itself from its own system prompt
(`coordinator/prompts/general.v1.txt`) and never starts an agent or an MCP
connection. Only explicit specialist requests route to an agent. Explicit
`selected_agents` still force a specialist.

Routing uses whole-word/phrase matching (`(?<!\w)…(?!\w)`) over the registry's
example-intent hints so `research` cannot trigger `search` and `decode`
cannot trigger `coding`. The hint lists were widened with realistic whole-word
terms (`email`, `mail`, `inbox`, `search`, `look up`, `git`, `repo`, `blog`,
`docs`, …) so ordinary specialist requests still route.

### 2. Provider-native token streaming

- `LLMProvider` gains `stream()` (default wraps `complete()`), `ModelGateway`
  exposes `stream()`, and `LLMStreamChunk` carries content deltas plus a final
  `done=True` chunk with model/provider/token usage/cost.
- `GeminiProvider.stream()` calls Gemini's
  `:streamGenerateContent?alt=sse` endpoint, parses each SSE `data:` event as
  it arrives, skips `thought` parts, and emits text deltas immediately.
- `FakeProvider.stream()` splits its echo into word-sized chunks for
  deterministic offline tests.
- `BaseAgent.run_stream()` streams plain text chunks as they arrive. It only
  buffers a response while the prefix could still be a `TOOL_CALL:` directive;
  once it is clearly normal text, every chunk is forwarded unchanged. Retries
  happen only before any content has been emitted, so partial answers are
  never silently restarted. Coordinator SSE events stay `token` → `done`
  (plus agent lifecycle events for specialist turns), so the existing React UI
  renders live streaming without protocol changes and hides the Agent
  Activity panel when no agent was invoked.

### 3. Persistent session, message and state store

`SqliteSessionStore` (stdlib `sqlite3`, single file at `SESSION_DB_PATH`,
default `data/sessions.db`) persists:

- `sessions` (`session_id`, `user_id`, `task`, timestamps, JSON state)
- `messages` (`session_id`, `role`, `content`, timestamp, indexed order)

It enforces per-user session ownership (`SessionAccessError`), lists sessions
per user, returns the newest `MAX_HISTORY_MESSAGES` (default 40) messages in
chronological order for the LLM's context window, and stores/loads
`AgentSessionState` as JSON so accumulated token totals and `agent_results`
survive restarts. `Coordinator` loads history before each turn and persists
the user and assistant messages; `GET /api/sessions/{id}/messages` exposes
history to the UI, which loads it when opening a session.

This store is the interim backing (no Docker/Postgres in the current
environment). Phase 3 replaces it with Postgres + the LangGraph Postgres
checkpointer behind the same `Coordinator` usage, as originally planned.

## Consequences

- General chat no longer requires an agent or MCP subprocess (faster, simpler,
  correct answers); specialist requests still produce agent lifecycle events.
- Users see tokens as the model generates them. First-token latency is the
  provider's TTFT (measured ~3s for Gemini on this network); chunk cadence
  after that follows the provider's stream.
- Session list, history and follow-up memory survive API restarts with no
  external services.
- SQLite is a single-host interim store; concurrent multi-writer production
  use waits for Phase 3. A later migration only needs to swap the repository
  implementation, not the coordinator, API schema or UI.
- Tests: added unit coverage for provider/gateway/agent streaming, direct
  coordinator chat, history round-trip across coordinator instances, session
  store ownership/limits/state, whole-word routing, and Gemini SSE parsing.
