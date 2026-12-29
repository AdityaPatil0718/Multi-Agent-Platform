"""Unit tests for the coordinator's streaming chat loop.

Verifies that general conversation streams directly from the gateway without
invoking a specialist agent, that persisted history is sent on follow-ups
(including after a coordinator restart), that session ownership is enforced,
and that only specific requests select a specialist.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from agentic_platform.coordinator.graph import Coordinator
from agentic_platform.llm.gateway import ModelGateway
from agentic_platform.llm.types import LLMStreamChunk
from agentic_platform.session.store import SqliteSessionStore

REPLY_CHUNKS = ("Hello ", "Aditya")
EXPECTED_TOKENS = 3


class RecordingGateway(ModelGateway):
    """Gateway stub that records prompts and streams fixed chunks."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[list[dict[str, str]]] = []

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
        self.calls.append([dict(message) for message in messages])
        for piece in REPLY_CHUNKS:
            yield LLMStreamChunk(content=piece, model=self.model, provider="fake")
        yield LLMStreamChunk(
            done=True,
            model=self.model,
            provider="fake",
            input_tokens=EXPECTED_TOKENS,
            output_tokens=EXPECTED_TOKENS,
        )


def _coordinator(
    tmp_path: Path, gateway: RecordingGateway
) -> tuple[Coordinator, SqliteSessionStore]:
    store = SqliteSessionStore(tmp_path / "sessions.db")
    return Coordinator(store=store, gateway=gateway), store


async def _collect(
    coordinator: Coordinator, session_id: str, user_id: str, task: str
) -> list[dict[str, object]]:
    return [event async for event in coordinator.run(session_id, user_id, task)]


@pytest.mark.asyncio
async def test_general_chat_streams_directly_without_agent(tmp_path: Path) -> None:
    gateway = RecordingGateway()
    coordinator, store = _coordinator(tmp_path, gateway)

    events = await _collect(coordinator, "s1", "aditya", "hi im aditya")

    assert [event["event"] for event in events] == ["token", "token", "done"]
    assert [event["content"] for event in events if event["event"] == "token"] == list(REPLY_CHUNKS)
    assert events[-1]["answer"] == "".join(REPLY_CHUNKS)
    assert store.get_session("s1") is not None
    assert [(m.role, m.content) for m in store.list_messages("s1")] == [
        ("user", "hi im aditya"),
        ("assistant", "Hello Aditya"),
    ]
    saved = store.load_state("s1")
    assert saved["total_input_tokens"] == EXPECTED_TOKENS
    assert saved["total_output_tokens"] == EXPECTED_TOKENS


@pytest.mark.asyncio
async def test_follow_up_receives_persisted_history_after_restart(tmp_path: Path) -> None:
    first_gateway = RecordingGateway()
    first, store = _coordinator(tmp_path, first_gateway)
    await _collect(first, "s1", "aditya", "hi im aditya")

    second_gateway = RecordingGateway()
    second = Coordinator(store=store, gateway=second_gateway)
    events = await _collect(second, "s1", "aditya", "what is my name?")

    assert events[-1]["event"] == "done"
    sent = second_gateway.calls[0]
    assert sent[0]["role"] == "system"
    assert any(message["content"] == "hi im aditya" for message in sent)
    assert any(message["content"] == "Hello Aditya" for message in sent)
    assert sent[-1] == {"role": "user", "content": "what is my name?"}
    assert [m.role for m in store.list_messages("s1")] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]


@pytest.mark.asyncio
async def test_other_user_cannot_use_existing_session(tmp_path: Path) -> None:
    gateway = RecordingGateway()
    coordinator, store = _coordinator(tmp_path, gateway)
    await _collect(coordinator, "s1", "aditya", "hi")

    events = await _collect(coordinator, "s1", "mallory", "steal history")

    assert events == [{"event": "error", "message": "session does not belong to user: s1"}]
    assert len(gateway.calls) == 1
    assert [m.role for m in store.list_messages("s1")] == ["user", "assistant"]


def test_coordinator_selects_specialists_only_for_specific_requests(
    tmp_path: Path,
) -> None:
    coordinator, _ = _coordinator(tmp_path, RecordingGateway())
    assert coordinator._select_agent("hi im aditya", None) is None
    assert coordinator._select_agent("how are you", None) is None
    assert coordinator._select_agent("write a python function", None) == "coding"
    assert coordinator._select_agent("send an email to my boss", None) == "mail"
    assert coordinator._select_agent("hi", ["mail"]) == "mail"
