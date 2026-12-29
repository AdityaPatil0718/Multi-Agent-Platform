"""Agent Coordinator — LangGraph supervisor routing to six specialist agents.

Phase 2: real agents backed by dedicated MCP servers via
:class:`agentic_platform.coordinator.mcp_client.MCPClient`. The coordinator
knows only an :class:`agentic_platform.coordinator.registry.AgentRegistry`
and never imports tool code or calls MCP tools itself (architecture rule 2).
"""

from agentic_platform.coordinator.agent import ApprovalRequired, BaseAgent
from agentic_platform.coordinator.agents import (
    AGENT_CLASSES,
    BlogAgent,
    CodingAgent,
    GitAgent,
    MailAgent,
    RAGAgent,
    SearchAgent,
    build_agent,
)
from agentic_platform.coordinator.graph import Coordinator
from agentic_platform.coordinator.mcp_client import MCPClient
from agentic_platform.coordinator.registry import AgentRegistry, build_default_registry

__all__ = [
    "Coordinator",
    "AgentRegistry",
    "build_default_registry",
    "MCPClient",
    "BaseAgent",
    "ApprovalRequired",
    "CodingAgent",
    "GitAgent",
    "BlogAgent",
    "RAGAgent",
    "MailAgent",
    "SearchAgent",
    "AGENT_CLASSES",
    "build_agent",
]
