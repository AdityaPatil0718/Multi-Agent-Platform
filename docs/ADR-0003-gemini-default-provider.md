# ADR-0003: Gemini as the default LLM provider

- Status: accepted
- Date: 2026-12-21

## Context

Phase 0 wired `ModelGateway` with a deterministic `fake` provider for offline
tests plus stubbed `anthropic` and `bedrock` providers. Live testing needs
real model output, and this environment supplies `GEMINI_API_KEY` in `.env`
(no Anthropic or AWS credentials).

## Decision

- Add `GeminiProvider` in `agentic_platform/llm/providers/gemini.py`, selected
  by `LLM_PROVIDER=gemini` and registered in `PROVIDERS`. This preserves the
  spec's "swap providers by configuration only" rule.
- Call the Gemini REST `generateContent` endpoint directly with `httpx`
  instead of adding a vendor SDK dependency. Map `system` messages to
  `systemInstruction`, `assistant` messages to the `model` role, merge
  consecutive same-role turns, and read token counts from `usageMetadata`.
- Default `LLM_PROVIDER` to `gemini` and `LLM_MODEL` to
  `gemini-3.5-flash-lite` (verified live against the key; `gemini-2.5-flash`
  is retired and `gemini-flash-latest`/`gemini-3.5-flash` returned transient
  503s at the time of testing).
- Add `GEMINI_API_KEY` and `LLM_TIMEOUT_SECONDS` settings. Missing key raises
  `GeminiConfigurationError`; API failures raise `GeminiAPIError` with a
  truncated response message and never include the key.
- Keep `fake` as the offline test provider; `tests/conftest.py` pins
  `LLM_PROVIDER=fake` so the suite never calls the network.
- Report `cost_usd=0.0` until the `model_prices` table and cost ledger land
  in Phase 7.

## Consequences

- Chat requests now make real, billed Gemini calls by default.
- Responses are returned non-streaming from Gemini, then chunked to SSE by
  the coordinator (provider-side streaming can be added later without
  changing `LLMProvider` callers).
- `GEMINI_API_KEY` must be present in `.env` (documented in `.env.example`).
