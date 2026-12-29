"""Regression tests for the human-approval flow.

Bug being guarded: a write/destructive tool call paused for approval, the
user clicked Approve, and nothing happened (the endpoint was a stub, the
paused call was never stored, and ``mail.send`` blocked itself anyway).

These tests run the *real* mail MCP server as a subprocess with a fake LLM,
so an approved send must really land in the outbox.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from agentic_platform.coordinator.agents import MailAgent
from agentic_platform.coordinator.graph import Coordinator
from agentic_platform.llm.gateway import ModelGateway
from agentic_platform.llm.types import LLMStreamChunk
from agentic_platform.session.store import (
    ApprovalNotFoundError,
    ApprovalStateError,
    SqliteSessionStore,
)

TASK = "send an email to bob@example.com saying the report is ready"
TOOL_ARGS = {"to": "bob@example.com", "subject": "Report", "body": "The report is ready."}
FINAL_ANSWER = "Done - the email to bob@example.com was sent."


class ScriptedGateway(ModelGateway):
    """Asks for ``mail.send`` first, then writes the final answer."""

    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[str] = []

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        text = FINAL_ANSWER if "Tool result for" in prompt else (
            "TOOL_CALL:mail.send " + json.dumps(TOOL_ARGS)
        )
        yield LLMStreamChunk(content=text, model=self.model, provider="fake")
        yield LLMStreamChunk(
            done=True, model=self.model, provider="fake", input_tokens=2, output_tokens=3
        )


@pytest.fixture
def outbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "outbox"
    monkeypatch.setenv("MAIL_OUTBOX_DIR", str(directory))
    return directory


def _outbox_files(outbox: Path) -> list[dict[str, Any]]:
    if not outbox.exists():
        return []
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(outbox.glob("*.json"))]


def _coordinator(store: SqliteSessionStore) -> tuple[Coordinator, ScriptedGateway]:
    gateway = ScriptedGateway()
    coordinator = Coordinator(store=store, gateway=gateway)
    coordinator._agents["mail"] = MailAgent(gateway=gateway)
    return coordinator, gateway


async def _request_approval(coordinator: Coordinator) -> dict[str, Any]:
    events = [event async for event in coordinator.run("s1", "aditya", TASK)]
    assert events[-1]["event"] == "approval_required", events
    return events[-1]


@pytest.mark.asyncio
async def test_approve_runs_the_tool_and_streams_the_answer(tmp_path: Path, outbox: Path) -> None:
    store = SqliteSessionStore(tmp_path / "sessions.db")
    coordinator, _ = _coordinator(store)

    pending = await _request_approval(coordinator)
    approval_id = str(pending["approval_id"])
    assert pending["tool"] == "mail.send"
    assert pending["arguments"] == TOOL_ARGS
    assert _outbox_files(outbox) == []  # nothing runs before the human decides
    assert [a.approval_id for a in store.list_pending_approvals("s1")] == [approval_id]

    record = coordinator.claim_approval(approval_id, "aditya", approved=True)
    events = [event async for event in coordinator.resume(record)]

    kinds = [event["event"] for event in events]
    assert kinds[0] == "approval_resolved"
    assert events[0]["approved"] is True
    assert "tool_called" in kinds
    assert next(e for e in events if e["event"] == "tool_result")["status"] == "sent"
    assert kinds[-2:] == ["agent_finished", "done"]
    assert "".join(e["content"] for e in events if e["event"] == "token") == FINAL_ANSWER
    assert events[-1]["answer"] == FINAL_ANSWER

    sent = _outbox_files(outbox)
    assert len(sent) == 1
    assert sent[0]["status"] == "sent"
    assert sent[0]["to"] == "bob@example.com"

    stored = store.get_approval(approval_id)
    assert stored is not None
    assert stored.status == "executed"
    assert store.list_pending_approvals("s1") == []
    assert store.list_audit(approval_id) == [
        "approval_requested",
        "approval_approved",
        "tool_executed",
    ]
    # No "waiting" chat line is stored: the model copies such lines in plain chat.
    assert [m.role for m in store.list_messages("s1")] == ["user", "assistant"]
    assert store.list_messages("s1")[-1].content == FINAL_ANSWER
    saved = store.load_state("s1")
    assert saved["pending_approvals"] == []
    assert saved["total_input_tokens"] == 4  # the request call + the follow-up call


@pytest.mark.asyncio
async def test_double_approval_cannot_send_twice(tmp_path: Path, outbox: Path) -> None:
    store = SqliteSessionStore(tmp_path / "sessions.db")
    coordinator, _ = _coordinator(store)
    approval_id = str((await _request_approval(coordinator))["approval_id"])

    record = coordinator.claim_approval(approval_id, "aditya", approved=True)
    _ = [event async for event in coordinator.resume(record)]
    with pytest.raises(ApprovalStateError):
        coordinator.claim_approval(approval_id, "aditya", approved=True)
    with pytest.raises(ApprovalStateError):
        coordinator.claim_approval(approval_id, "aditya", approved=False)

    assert len(_outbox_files(outbox)) == 1


@pytest.mark.asyncio
async def test_reject_runs_nothing(tmp_path: Path, outbox: Path) -> None:
    store = SqliteSessionStore(tmp_path / "sessions.db")
    coordinator, gateway = _coordinator(store)
    approval_id = str((await _request_approval(coordinator))["approval_id"])
    calls_before = len(gateway.prompts)

    record = coordinator.claim_approval(approval_id, "aditya", approved=False)
    events = [event async for event in coordinator.resume(record)]

    assert [e["event"] for e in events] == ["approval_resolved", "done"]
    assert events[0]["approved"] is False
    assert events[-1]["answer"] == "Rejected: mail.send was not run."
    assert _outbox_files(outbox) == []
    assert len(gateway.prompts) == calls_before  # no LLM call either
    stored = store.get_approval(approval_id)
    assert stored is not None
    assert stored.status == "rejected"
    assert store.list_pending_approvals("s1") == []


@pytest.mark.asyncio
async def test_another_user_cannot_decide(tmp_path: Path, outbox: Path) -> None:
    store = SqliteSessionStore(tmp_path / "sessions.db")
    coordinator, _ = _coordinator(store)
    approval_id = str((await _request_approval(coordinator))["approval_id"])

    with pytest.raises(ApprovalNotFoundError):
        coordinator.claim_approval(approval_id, "mallory", approved=True)
    with pytest.raises(ApprovalNotFoundError):
        coordinator.claim_approval("does-not-exist", "aditya", approved=True)

    assert _outbox_files(outbox) == []
    stored = store.get_approval(approval_id)
    assert stored is not None
    assert stored.status == "pending"


@pytest.mark.asyncio
async def test_approval_survives_an_api_restart(tmp_path: Path, outbox: Path) -> None:
    store = SqliteSessionStore(tmp_path / "sessions.db")
    first, _ = _coordinator(store)
    approval_id = str((await _request_approval(first))["approval_id"])

    # A brand-new process: new store connection, new coordinator, new agents.
    restarted_store = SqliteSessionStore(tmp_path / "sessions.db")
    second, _ = _coordinator(restarted_store)
    record = second.claim_approval(approval_id, "aditya", approved=True)
    events = [event async for event in second.resume(record)]

    assert events[-1]["event"] == "done"
    assert len(_outbox_files(outbox)) == 1


@pytest.mark.asyncio
async def test_human_can_edit_arguments_before_approving(tmp_path: Path, outbox: Path) -> None:
    store = SqliteSessionStore(tmp_path / "sessions.db")
    coordinator, _ = _coordinator(store)
    approval_id = str((await _request_approval(coordinator))["approval_id"])

    edited = {**TOOL_ARGS, "to": "alice@example.com"}
    record = coordinator.claim_approval(approval_id, "aditya", approved=True, arguments=edited)
    _ = [event async for event in coordinator.resume(record)]

    sent = _outbox_files(outbox)
    assert [item["to"] for item in sent] == ["alice@example.com"]
    assert "approval_approved" in store.list_audit(approval_id)


@pytest.mark.asyncio
async def test_tool_failure_is_reported_not_swallowed(tmp_path: Path, outbox: Path) -> None:
    store = SqliteSessionStore(tmp_path / "sessions.db")
    coordinator, _ = _coordinator(store)
    approval_id = str((await _request_approval(coordinator))["approval_id"])

    async def boom(tool: str, arguments: dict[str, object]) -> Any:
        raise TimeoutError("mcp tool call timed out: " + tool)

    coordinator._agents["mail"].run_approved_tool = boom  # type: ignore[method-assign]
    record = coordinator.claim_approval(approval_id, "aditya", approved=True)
    events = [event async for event in coordinator.resume(record)]

    assert events[-1]["event"] == "error"
    assert "mail.send" in str(events[-1]["message"])
    stored = store.get_approval(approval_id)
    assert stored is not None
    assert stored.status == "failed"
    assert _outbox_files(outbox) == []
    assert store.list_messages("s1")[-1].role == "assistant"
