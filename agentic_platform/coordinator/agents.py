"""Concrete specialist agents, one per MCP server.

Each agent connects to its own dedicated MCP server process and can only
use that server's tools (architecture rule 3).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentic_platform.llm.gateway import ModelGateway

from agentic_platform.coordinator.agent import ApprovalRequired, BaseAgent

__all__ = [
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


class CodingAgent(BaseAgent):
    name = "coding"
    server_module = "mcp_servers.coding_server"
    tool_allow_list = ["code.generate", "code.debug", "code.test"]


class GitAgent(BaseAgent):
    name = "git"
    server_module = "mcp_servers.git_server"
    tool_allow_list = [
        "git.clone",
        "git.branch",
        "git.commit",
        "git.push",
        "git.pr",
    ]


class BlogAgent(BaseAgent):
    name = "blog"
    server_module = "mcp_servers.blog_server"
    tool_allow_list = ["blog.research", "blog.write", "blog.edit"]


class RAGAgent(BaseAgent):
    name = "rag"
    server_module = "mcp_servers.rag_server"
    tool_allow_list = ["rag.ingest", "rag.retrieve", "rag.evaluate"]


class MailAgent(BaseAgent):
    name = "mail"
    server_module = "mcp_servers.mail_server"
    tool_allow_list = ["mail.read", "mail.draft", "mail.send"]


class SearchAgent(BaseAgent):
    name = "search"
    server_module = "mcp_servers.search_server"
    tool_allow_list = ["search.search", "search.extract", "search.summarize"]


AGENT_CLASSES: dict[str, type[BaseAgent]] = {
    "coding": CodingAgent,
    "git": GitAgent,
    "blog": BlogAgent,
    "rag": RAGAgent,
    "mail": MailAgent,
    "search": SearchAgent,
}


def build_agent(name: str, gateway: ModelGateway | None = None) -> BaseAgent:
    cls = AGENT_CLASSES[name]
    return cls(gateway=gateway)
