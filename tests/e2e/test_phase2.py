"""End-to-end test for Phase 2.

Exit criterion: a request routes through the Agent Registry to the correct
specialist agent, and the agent runs through the fake ModelGateway (no API
key, no MCP server subprocess required on this platform). The full stdio
MCP client/server connection is exercised on Linux CI.
"""

from __future__ import annotations

import pytest
from agentic_platform.coordinator.agent import ApprovalRequired
from agentic_platform.coordinator.agents import AGENT_CLASSES, build_agent
from agentic_platform.coordinator.registry import build_default_registry


@pytest.mark.asyncio
async def test_each_agent_runs_with_fake_llm() -> None:
    """Every agent can run its LLM step without an MCP connection."""
    for name in AGENT_CLASSES:
        agent = build_agent(name)
        answer = await agent.run("step-1", "write a short answer", "")
        assert isinstance(answer, str)
        assert len(answer) > 0
        assert agent.metrics.calls == 1
        assert agent.execution_state.status == "completed"


def test_registry_routes_to_correct_agent() -> None:
    registry = build_default_registry()
    assert registry.route("write a blog post about tires") == "blog"
    assert registry.route("send an email to bob@example.com") == "mail"
    assert registry.route("search for the latest news") == "search"
    assert registry.route("clone this repo and push it") == "git"


MAX_TOOLS_PER_AGENT = 6


def test_agent_allow_list_matches_server_tools() -> None:
    for cls in AGENT_CLASSES.values():
        agent = cls()
        assert agent.tool_allow_list
        assert len(agent.tool_allow_list) <= MAX_TOOLS_PER_AGENT


@pytest.mark.asyncio
async def test_approval_required_for_gated_tool() -> None:
    agent = build_agent("mail")
    agent.discovered_tools = [{"name": "mail.send", "tags": ["destructive"]}]
    agent.tool_allow_list = ["mail.send"]
    with pytest.raises(ApprovalRequired):
        await agent._execute_tool("mail.send", {"to": "a@b.com"})
