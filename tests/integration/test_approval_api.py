"""HTTP-level tests for ``POST /api/approvals/{id}``."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from agentic_platform.api import routes
from agentic_platform.coordinator.agents import MailAgent
from agentic_platform.coordinator.graph import Coordinator
from agentic_platform.llm.gateway import ModelGateway
from agentic_platform.llm.types import LLMStreamChunk
from agentic_platform.main import create_app
from agentic_platform.security.auth import create_access_token
from agentic_platform.session.store import SqliteSessionStore
from httpx import ASGITransport, AsyncClient

TOOL_ARGS = {"to": "bob@example.com", "subject": "Hi", "body": "Hello Bob"}
HTTP_OK = 200
HTTP_UNAUTHORIZED = 401
HTTP_NOT_FOUND = 404
HTTP_CONFLICT = 409
HTTP_UNPROCESSABLE = 422


class ScriptedGateway(ModelGateway):
    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
        prompt = messages[-1]["content"]
        text = (
            "Email sent."
            if "Tool result for" in prompt
            else "TOOL_CALL:mail.send " + json.dumps(TOOL_ARGS)
        )
        yield LLMStreamChunk(content=text, model=self.model, provider="fake")
        yield LLMStreamChunk(done=True, model=self.model, provider="fake")


def _events(body: str) -> list[dict[str, Any]]:
    return [
        json.loads(line.removeprefix("data:").strip())
        for line in body.splitlines()
        if line.startswith("data:")
    ]


def _auth(user: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(user)}"}


@pytest.fixture
def client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[AsyncClient, Coordinator, Path]:
    outbox = tmp_path / "outbox"
    monkeypatch.setenv("MAIL_OUTBOX_DIR", str(outbox))
    store = SqliteSessionStore(tmp_path / "sessions.db")
    gateway = ScriptedGateway()
    coordinator = Coordinator(store=store, gateway=gateway)
    coordinator._agents["mail"] = MailAgent(gateway=gateway)
    monkeypatch.setattr(routes, "coordinator", coordinator)
    transport = ASGITransport(app=create_app())
    return AsyncClient(transport=transport, base_url="http://test"), coordinator, outbox


@pytest.mark.asyncio
async def test_approve_over_http_sends_the_mail(
    client: tuple[AsyncClient, Coordinator, Path],
) -> None:
    http, _, outbox = client
    async with http:
        chat = await http.post(
            "/api/chat",
            headers=_auth("aditya"),
            json={"task": "send an email to bob@example.com", "session_id": "s1"},
        )
        pending = _events(chat.text)[-1]
        assert pending["event"] == "approval_required"
        approval_id = pending["approval_id"]

        listed = await http.get("/api/sessions/s1/approvals", headers=_auth("aditya"))
        assert [a["approval_id"] for a in listed.json()["approvals"]] == [approval_id]

        # No auth, an empty body (must NOT count as approval), and a stranger.
        url = f"/api/approvals/{approval_id}"
        assert (await http.post(url, json={"approved": True})).status_code == HTTP_UNAUTHORIZED
        empty = await http.post(url, headers=_auth("aditya"), json={})
        assert empty.status_code == HTTP_UNPROCESSABLE
        stranger = await http.post(url, headers=_auth("mallory"), json={"approved": True})
        assert stranger.status_code == HTTP_NOT_FOUND
        assert not list(outbox.glob("*.json"))

        approved = await http.post(url, headers=_auth("aditya"), json={"approved": True})
        assert approved.status_code == HTTP_OK
        events = _events(approved.text)
        assert [e["event"] for e in events][-1] == "done"
        assert events[-1]["answer"] == "Email sent."
        assert len(list(outbox.glob("*.json"))) == 1

        again = await http.post(url, headers=_auth("aditya"), json={"approved": True})
        assert again.status_code == HTTP_CONFLICT
        assert len(list(outbox.glob("*.json"))) == 1

        listed = await http.get("/api/sessions/s1/approvals", headers=_auth("aditya"))
        assert listed.json()["approvals"] == []
