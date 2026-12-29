# ADR-0001: Monorepo modular monolith with separate MCP server processes

## Status

Accepted — Phase 0

## Context

The spec requires a modular monolith: one FastAPI app with separate modules
(coordinator, evaluation, observability, session, cost) while the six MCP
servers run as separate processes. The codebase already contained an older
`app/` layout and a `backend/app/` layout that did not match this module
boundary, and there were no git commits, so Phase 0 re-lays the foundation.

## Decision

- Single Python package `agentic_platform/` under the repo root, flat layout
  (not `src/`), so `pip install -e .` and `uvicorn agentic_platform.main:app`
  work directly.
- The package is named `agentic_platform`, not `platform`, because `platform`
  is a reserved Python standard-library module; a package literally named
  `platform` resolves to stdlib when imported from outside the repo root and
  breaks `uvicorn`/pytest/CI. This is the only deviation from the spec's
  `platform/llm/ModelGateway` path; the `llm/gateway/ModelGateway` structure
  is preserved.
- One FastAPI app (`agentic_platform.main.create_app`) owning coordinator,
  session, cost, evaluation and observability modules.
- `mcp_servers/` holds six standalone MCP server processes, each speaking
  stdio/HTTP to its agent via the official MCP Python SDK.
- `tests/` mirrors the source layout (`unit/`, `contract/`,
  `integration/`, `e2e/` added per phase).

## Consequences

### Positive

- Clear module boundaries match the architecture rules; the coordinator never
  imports tool code.
- Alembic, config and logging are versioned together with the app in one
  repo, simplifying CI and deploys.
- MCP servers as separate processes match the spec and keep tool code out of
  the coordinator.

### Negative / Risks

- Operating six MCP server processes plus Postgres/Redis locally is heavier
  than a single process; mitigated by Docker Compose.
- Old `app/`/`backend/app/` directories are left as reference only and are
  not imported by the new code.

## Alternatives considered

- Polyrepo (one repo per agent/MCP server): rejected — spec mandates a
  modular monolith with shared modules.
- `src/` layout: rejected — flat layout is simpler for `pip install -e .`
  and matches the existing repo conventions.

## Related

- `docs/Multi-agent platform build plan and prompt.md` §1–3, §10 Phase 0.
