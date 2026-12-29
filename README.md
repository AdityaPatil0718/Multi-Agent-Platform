# Multi-Agent Platform

A chatbot backed by a coordinator that delegates to six specialist agents
(coding, git, blog, RAG, mail, search), each with its own MCP server.
Backend: FastAPI. Frontend: plain HTML, CSS and JavaScript (no npm, no build).

## Run

Needs Python 3.12. From the project root:

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
cp .env.example .env        # then set GEMINI_API_KEY and JWT_SECRET_KEY
uvicorn agentic_platform.main:app --host 127.0.0.1 --port 8000
```
## Generate JWT key
```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Open http://127.0.0.1:8000 and sign in with any username.
To try it without an API key, set `LLM_PROVIDER=fake` (it only echoes).

Do not open `frontend/index.html` directly from disk: the API serves it.

**Keep it on 127.0.0.1.** Sign-in accepts any username with no password, and
the agents can run code and git commands on this machine.

## Guardrails

- Running code, sending mail and changing git repositories need your approval.
  **Read the code or arguments before approving:** approved code is not sandboxed.
- Obvious injection messages are blocked by patterns, and Gemini is asked to
  flag others. Neither catches everything.
- Documents, search results and tool output are marked as data, not instructions.
- Secret values are removed from tool output, and from the environment of code
  that the agents run.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/auth/token` | Get a token for a username |
| GET | `/api/agents` | List specialist agents |
| GET / POST | `/api/sessions` | List / create sessions |
| GET | `/api/sessions/{id}/messages` | Chat history |
| GET | `/api/sessions/{id}/approvals` | Pending tool approvals |
| POST | `/api/approvals/{id}` | Approve or reject (streamed reply) |
| POST | `/api/chat` | Chat (streamed reply) |
| GET / POST | `/api/documents` | List / upload PDF, TXT, MD |
| GET | `/health` | Liveness |

Interactive API docs: http://127.0.0.1:8000/docs

## Layout

```
agentic_platform/   API, coordinator, LLM gateway, auth, session store
mcp_servers/        one MCP server per agent
frontend/           index.html, css/, js/
tests/              pytest suite
docs/               architecture decision records
data/               created at runtime (sessions, uploads, outbox)
```

## Tests

```bash
pip install "pytest>=8" "pytest-asyncio>=0.23,<0.25"
pytest -q
```
