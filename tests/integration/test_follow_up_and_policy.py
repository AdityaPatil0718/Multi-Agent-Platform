"""Regression tests for the second bug report.

1. "yes send" after a drafted email fell into plain chat, where the model
   invented "I have successfully sent the email".
2. Drafting mail and writing code asked for human approval; only sends,
   pushes and similar side effects should.
3. A model that returns nothing after a tool ran must not lose the result.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest
from agentic_platform.config import settings
from agentic_platform.coordinator.agent import BaseAgent
from agentic_platform.coordinator.agents import MailAgent
from agentic_platform.coordinator.graph import Coordinator
from agentic_platform.coordinator.registry import build_default_registry
from agentic_platform.llm.gateway import ModelGateway
from agentic_platform.llm.types import LLMStreamChunk
from agentic_platform.session.store import SqliteSessionStore

DRAFT_ARGS = {"to": "manager@example.com", "subject": "Sick leave", "body": "I am on leave."}


class MailScript(ModelGateway):
    """Drafts on the first specialist call; sends once it can see the draft id."""

    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[str] = []

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if "Tool result for" in prompt:
            text = "Draft saved. Want me to send it?" if "drafted" in prompt else "Sent."
        elif "draft_id" in prompt and "Earlier tool results" in prompt:
            draft_id = prompt.split('"draft_id": "')[1].split('"')[0]
            text = "TOOL_CALL:mail.send " + json.dumps({"draft_id": draft_id, **DRAFT_ARGS})
        else:
            text = "TOOL_CALL:mail.draft " + json.dumps(DRAFT_ARGS)
        yield LLMStreamChunk(content=text, model=self.model, provider="fake")
        yield LLMStreamChunk(done=True, model=self.model, provider="fake")


def test_follow_up_detection() -> None:
    registry = build_default_registry()
    for text in ["yes send", "yes, send it", "go ahead", "make it shorter", "try again", "ok"]:
        assert registry.is_follow_up(text), text
    for text in ["thanks a lot", "what is the capital of france", "hello there"]:
        assert not registry.is_follow_up(text), text
    assert not registry.is_follow_up("yes " + "word " * 20)  # long messages are new requests


def test_default_policy_gates_only_destructive_and_named_tools() -> None:
    agent = MailAgent()
    agent.discovered_tools = [
        {"name": "mail.draft", "tags": ["write"]},
        {"name": "mail.send", "tags": ["destructive"]},
        {"name": "mail.read", "tags": ["read"]},
    ]
    assert not agent._is_gated("mail.draft")  # drafting needs no approval
    assert not agent._is_gated("mail.read")
    assert agent._is_gated("mail.send")
    assert agent._is_gated("git.commit")  # named in APPROVAL_REQUIRED_TOOLS
    assert agent._is_gated("totally.unknown")  # unknown stays gated


def test_policy_can_be_tightened_with_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "approval_required_tags", "write,destructive")
    agent = MailAgent()
    agent.discovered_tools = [{"name": "mail.draft", "tags": ["write"]}]
    assert agent._is_gated("mail.draft")


@pytest.mark.asyncio
async def test_yes_send_reaches_the_mail_agent_and_asks_for_approval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAIL_OUTBOX_DIR", str(tmp_path / "outbox"))
    store = SqliteSessionStore(tmp_path / "sessions.db")
    gateway = MailScript()
    coordinator = Coordinator(store=store, gateway=gateway)
    coordinator._agents["mail"] = MailAgent(gateway=gateway)

    # Turn 1: the draft runs straight away, with no approval card.
    first = [e async for e in coordinator.run("s1", "aditya", "write a mail to my manager")]
    kinds = [e["event"] for e in first]
    assert "approval_required" not in kinds
    assert kinds[-1] == "done"
    assert len(list((tmp_path / "outbox").glob("*.json"))) == 1
    saved = store.load_state("s1")
    assert saved["last_agent"] == "mail"
    tool_results = saved["tool_results"]
    assert isinstance(tool_results, dict)
    assert tool_results["mail.draft"]["status"] == "drafted"

    # Turn 2: "yes send" is routed to the mail agent and pauses for approval.
    second = [e async for e in coordinator.run("s1", "aditya", "yes send")]
    assert second[-1]["event"] == "approval_required"
    assert second[-1]["tool"] == "mail.send"
    arguments = second[-1]["arguments"]
    assert isinstance(arguments, dict)
    assert arguments["to"] == "manager@example.com"
    outbox = [json.loads(p.read_text()) for p in (tmp_path / "outbox").glob("*.json")]
    assert [m["status"] for m in outbox] == ["draft"]  # nothing sent yet
    # The history has no stored "Waiting for approval" line to be imitated.
    assert not any("Waiting for your approval" in m.content for m in store.list_messages("s1"))


@pytest.mark.asyncio
async def test_plain_chat_after_a_specialist_turn_stays_plain_chat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAIL_OUTBOX_DIR", str(tmp_path / "outbox"))
    store = SqliteSessionStore(tmp_path / "sessions.db")
    gateway = MailScript()
    coordinator = Coordinator(store=store, gateway=gateway)
    coordinator._agents["mail"] = MailAgent(gateway=gateway)
    _ = [e async for e in coordinator.run("s1", "aditya", "write a mail to my manager")]

    events = [e async for e in coordinator.run("s1", "aditya", "thanks, you are great")]

    assert "agent_started" not in [e["event"] for e in events]
    assert store.load_state("s1")["last_agent"] == ""


class _SilentAfterTool(ModelGateway):
    """Asks for a tool, then returns nothing (like Gemini MALFORMED_FUNCTION_CALL)."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
        self.calls += 1
        if "Tool result for" in messages[-1]["content"]:
            raise RuntimeError("Gemini returned empty content: MALFORMED_FUNCTION_CALL")
        yield LLMStreamChunk(
            content='TOOL_CALL:mail.read {"limit": 1}', model=self.model, provider="fake"
        )
        yield LLMStreamChunk(done=True, model=self.model, provider="fake")


@pytest.mark.asyncio
async def test_tool_result_is_not_lost_when_the_model_returns_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAIL_OUTBOX_DIR", str(tmp_path / "outbox"))
    agent: BaseAgent = MailAgent(gateway=_SilentAfterTool(), max_retries=0)
    agent.discovered_tools = [{"name": "mail.read", "tags": ["read"]}]

    async def fake_call(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [], "count": 0, "tags": ["read"]}

    agent.mcp_client = type(  # minimal connected stand-in
        "C", (), {"connected": True, "call": staticmethod(fake_call)}
    )()
    answer = await agent.run("step-1", "read my inbox", "")

    assert "mail.read finished" in answer
    assert "count: 0" in answer
    assert "{" not in answer  # readable text, never raw JSON


class _DescribesThenCalls(ModelGateway):
    """First reply only *describes* mail.send (the bug); the nudged reply is the real call."""

    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[str] = []

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
        prompt = messages[-1]["content"]
        self.prompts.append(prompt)
        if "did not call it" in prompt:
            text = "TOOL_CALL:mail.send " + json.dumps(DRAFT_ARGS)
        elif "Tool result for" in prompt:
            text = "Sent."
        else:
            text = "To send the drafted email, I will use the `mail.send` tool."
        yield LLMStreamChunk(content=text, model=self.model, provider="fake", )
        yield LLMStreamChunk(done=True, model=self.model, provider="fake")


@pytest.mark.asyncio
async def test_announcing_a_tool_without_calling_it_still_asks_for_approval() -> None:
    """Regression: 'I will use mail.send' used to end the turn with no approval card."""
    from agentic_platform.coordinator.agent import ApprovalRequired

    gateway = _DescribesThenCalls()
    agent: BaseAgent = MailAgent(gateway=gateway)
    agent.discovered_tools = [{"name": "mail.send", "tags": ["destructive"]}]

    with pytest.raises(ApprovalRequired) as caught:
        _ = [c async for c in agent.run_stream("step-1", "send this mail to manager@example.com")]

    assert caught.value.tool == "mail.send"
    assert caught.value.arguments["to"] == "manager@example.com"
    assert any("did not call it" in prompt for prompt in gateway.prompts)


@pytest.mark.asyncio
async def test_long_answers_that_mention_a_tool_are_not_nudged() -> None:
    class Explains(ModelGateway):
        async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
            yield LLMStreamChunk(
                content="Here is the full email you asked for. " * 40 + "(mail.send needs approval)",
                model=self.model,
                provider="fake",
            )
            yield LLMStreamChunk(done=True, model=self.model, provider="fake")

    agent: BaseAgent = MailAgent(gateway=Explains())
    answer = await agent.run("step-1", "draft an email", "")
    assert answer.startswith("Here is the full email")
    assert agent.metrics.calls == 1  # no second, corrective call


@pytest.mark.asyncio
async def test_followup_prompt_includes_arguments_and_forbids_json() -> None:
    seen: list[str] = []

    class Capture(ModelGateway):
        async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
            seen.append(messages[-1]["content"])
            yield LLMStreamChunk(content="ok", model=self.model, provider="fake")
            yield LLMStreamChunk(done=True, model=self.model, provider="fake")

    agent: BaseAgent = MailAgent(gateway=Capture())
    chunks = [
        c
        async for c in agent.stream_tool_followup(
            "step-1", "save my post", "blog.write", {"status": "written", "tags": ["write"]},
            arguments={"content": "THE FULL POST TEXT"},
        )
    ]
    assert chunks[-1].done
    assert "THE FULL POST TEXT" in seen[0]  # so the model can show what it saved
    assert "status: written" in seen[0]
    assert "do not output JSON" in seen[0]


class _OneWordAfterTool(_SilentAfterTool):
    """After the tool ran, the model answers with the single word "Tool"."""

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
        if "Tool result for" in messages[-1]["content"]:
            yield LLMStreamChunk(content="Tool", model=self.model, provider="fake")
            yield LLMStreamChunk(done=True, model=self.model, provider="fake")
            return
        async for chunk in super().stream(messages):
            yield chunk


@pytest.mark.asyncio
async def test_one_word_follow_up_is_replaced_by_the_tool_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAIL_OUTBOX_DIR", str(tmp_path / "outbox"))
    agent: BaseAgent = MailAgent(gateway=_OneWordAfterTool(), max_retries=0)
    agent.discovered_tools = [{"name": "mail.read", "tags": ["read"]}]

    async def fake_call(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"messages": [], "count": 0, "tags": ["read"]}

    agent.mcp_client = type("C", (), {"connected": True, "call": staticmethod(fake_call)})()
    answer = await agent.run("step-1", "read my inbox", "")

    assert answer != "Tool"
    assert "mail.read finished" in answer
