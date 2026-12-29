"""Unit tests for :mod:`agentic_platform.coordinator.agent`.

Verifies allow-list enforcement, gated-tool detection, metrics, and the
ApprovalRequired interrupt, without launching MCP server subprocesses.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import pytest
from agentic_platform.coordinator.agent import ApprovalRequired, BaseAgent
from agentic_platform.coordinator.agents import CodingAgent, MailAgent
from agentic_platform.llm.gateway import ModelGateway
from agentic_platform.llm.types import LLMStreamChunk

TOOL_DIRECTIVE = 'TOOL_CALL:mail.send {"to": "a@b.com"}'


class _DummyAgent(BaseAgent):
    name = "dummy"
    server_module = "mcp_servers.search_server"
    tool_allow_list = ["search.search"]


class _ToolCallGateway(ModelGateway):
    """Gateway stub that always asks to call a gated mail tool."""

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
        yield LLMStreamChunk(content=TOOL_DIRECTIVE, model=self.model, provider="fake")
        yield LLMStreamChunk(
            done=True,
            model=self.model,
            provider="fake",
            input_tokens=1,
            output_tokens=1,
        )


def test_agent_allow_list() -> None:
    agent = CodingAgent()
    assert agent.allowed_tools == ["code.generate", "code.debug", "code.test"]
    assert agent._is_allowed("code.generate")
    assert not agent._is_allowed("mail.send")


def test_agent_gated_tool_detection() -> None:
    agent = _DummyAgent()
    # Not connected yet: unknown tools are conservatively gated.
    assert agent._is_gated("search.search")

    # After discovery, read-only tools are not gated.
    agent.discovered_tools = [
        {"name": "search.search", "tags": ["read"]},
        {"name": "mail.send", "tags": ["destructive"]},
    ]
    assert not agent._is_gated("search.search")
    assert agent._is_gated("mail.send")

    # Empty tags are unknown metadata: conservatively gated.
    agent.discovered_tools = [{"name": "search.search", "tags": []}]
    assert agent._is_gated("search.search")


def test_agent_metrics_start_empty() -> None:
    agent = _DummyAgent()
    assert agent.metrics.calls == 0
    assert agent.metrics.tool_calls == 0
    assert agent.metrics.errors == 0
    assert agent.metrics.cost_usd == 0.0


@pytest.mark.asyncio
async def test_execute_tool_rejects_non_allowed() -> None:
    agent = _DummyAgent()
    with pytest.raises(PermissionError):
        await agent._execute_tool("mail.send", {})


@pytest.mark.asyncio
async def test_execute_tool_requires_approval_for_gated() -> None:
    agent = _DummyAgent()
    agent.discovered_tools = [{"name": "mail.send", "tags": ["destructive"]}]
    # mail.send is not in the allow-list either, so PermissionError first.
    with pytest.raises(PermissionError):
        await agent._execute_tool("mail.send", {})

    # An allowed-but-gated tool raises ApprovalRequired.
    agent.tool_allow_list = ["mail.send"]
    with pytest.raises(ApprovalRequired) as exc:
        await agent._execute_tool("mail.send", {"to": "a@b.com"})
    assert exc.value.tool == "mail.send"
    assert exc.value.arguments == {"to": "a@b.com"}


def test_mail_agent_allow_list() -> None:
    agent = MailAgent()
    assert "mail.send" in agent.allowed_tools
    assert "mail.read" in agent.allowed_tools
    assert "code.generate" not in agent.allowed_tools


@pytest.mark.asyncio
async def test_agent_streams_answer_token_chunks() -> None:
    agent = _DummyAgent()
    chunks = [chunk async for chunk in agent.run_stream("step-1", "say hello there")]
    content_chunks = [chunk for chunk in chunks if chunk.content]
    assert len(content_chunks) > 1
    assert "Goal: say hello there" in "".join(chunk.content for chunk in content_chunks)
    assert chunks[-1].done
    assert agent.metrics.calls == 1
    assert agent.metrics.input_tokens > 0
    assert agent.metrics.output_tokens > 0
    assert agent.execution_state.status == "completed"


@pytest.mark.asyncio
async def test_agent_buffers_tool_directive_and_requires_approval() -> None:
    agent = _DummyAgent(gateway=_ToolCallGateway())
    agent.tool_allow_list = ["mail.send"]
    agent.discovered_tools = [{"name": "mail.send", "tags": ["destructive"]}]
    yielded: list[LLMStreamChunk] = []
    with pytest.raises(ApprovalRequired) as exc:
        async for chunk in agent.run_stream("step-1", "email bob"):
            yielded.append(chunk)  # noqa: PERF401
    assert yielded == []
    assert exc.value.tool == "mail.send"
    assert exc.value.arguments == {"to": "a@b.com"}
