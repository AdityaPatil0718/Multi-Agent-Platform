"""Agent registry.

The coordinator knows *only* this registry (name, description, capabilities,
example intents). It never imports tool code and never calls MCP tools itself
(architecture rule 2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass


def _mentions(text: str, phrase: str) -> bool:
    """True when *phrase* appears in *text* as whole word(s).

    Whole-word matching keeps general chat direct: ``research`` must not
    trigger the ``search`` agent and ``decode`` must not trigger ``coding``.
    """
    pattern = rf"(?<!\w){re.escape(phrase.lower())}(?!\w)"
    return re.search(pattern, text) is not None


# Short replies that only make sense as a continuation of the previous
# specialist turn ("yes send", "go ahead", "make it shorter", "try again").
_FOLLOW_UP_PHRASES = (
    "yes",
    "yeah",
    "yep",
    "yup",
    "ok",
    "okay",
    "sure",
    "go ahead",
    "do it",
    "proceed",
    "confirm",
    "send",
    "send it",
    "resend",
    "retry",
    "try again",
    "make it",
    "make that",
    "change it",
    "change that",
    "edit it",
    "rewrite it",
    "shorter",
    "longer",
)
MAX_FOLLOW_UP_WORDS = 10


@dataclass(frozen=True)
class AgentCapability:
    """A single capability an agent can exercise through its MCP server."""

    name: str  # e.g. "code.generate"
    description: str


@dataclass(frozen=True)
class AgentEntry:
    """Registration for one specialist agent."""

    name: str  # e.g. "coding"
    description: str
    capabilities: list[AgentCapability]
    example_intents: list[str]


class AgentRegistry:
    """Registry of specialist agents known to the coordinator."""

    def __init__(self) -> None:
        self._agents: dict[str, AgentEntry] = {}

    def register(self, entry: AgentEntry) -> None:
        """Register *entry*, replacing any previous entry with the same name."""
        self._agents[entry.name] = entry

    def get(self, name: str) -> AgentEntry | None:
        """Return the registered entry for *name*, or ``None``."""
        return self._agents.get(name)

    def list(self) -> list[AgentEntry]:
        """Return all registered agents."""
        return list(self._agents.values())

    @staticmethod
    def is_follow_up(task: str) -> bool:
        """True for a short reply that continues the previous specialist turn.

        Used only when :meth:`route` found no agent and the previous turn was a
        specialist turn, so "yes send" after a drafted email still reaches the
        mail agent instead of falling into plain chat.
        """
        lowered = task.lower()
        words = re.findall(r"[\w']+", lowered)
        if not words or len(words) > MAX_FOLLOW_UP_WORDS:
            return False
        return any(_mentions(lowered, phrase) for phrase in _FOLLOW_UP_PHRASES)

    def route(self, task: str) -> str | None:
        """Pick the best agent for *task* using example-intent keyword hints.

        Returns the agent name, or ``None`` if no agent matches.
        """
        lowered = task.lower()
        scored: list[tuple[int, str]] = []
        for entry in self._agents.values():
            score = sum(1 for intent in entry.example_intents if _mentions(lowered, intent))
            if score:
                scored.append((score, entry.name))
        if not scored:
            return None
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1]


def build_default_registry() -> AgentRegistry:
    """Build the six-agent registry described in the product spec."""
    registry = AgentRegistry()

    agents = [
        AgentEntry(
            name="coding",
            description="Generate, debug, and test code.",
            capabilities=[
                AgentCapability("code.generate", "Generate code from a description."),
                AgentCapability("code.debug", "Debug an error or failing code."),
                AgentCapability("code.test", "Write and run tests for code."),
            ],
            example_intents=[
                "write a python function",
                "debug this error",
                "test my implementation",
                "implement",
                "python",
                "code",
                "function",
                "script",
                "bug",
                "refactor",
                "typescript",
                "javascript",
                "compile",
            ],
        ),
        AgentEntry(
            name="git",
            description="Manage repos, branches, commits, and pull requests.",
            capabilities=[
                AgentCapability("git.clone", "Clone a repository."),
                AgentCapability("git.branch", "Create a branch."),
                AgentCapability("git.commit", "Commit changes."),
                AgentCapability("git.push", "Push a branch (requires approval)."),
                AgentCapability("git.pr", "Open a pull request (requires approval)."),
            ],
            example_intents=[
                "clone this repo",
                "create a branch",
                "commit my changes",
                "open a pull request",
                "push",
                "git",
                "repo",
                "commit",
                "branch",
                "pull request",
                "merge",
            ],
        ),
        AgentEntry(
            name="blog",
            description="Research, write, and edit blog posts.",
            capabilities=[
                AgentCapability("blog.research", "Research a topic."),
                AgentCapability("blog.write", "Write a blog post."),
                AgentCapability("blog.edit", "Edit a draft."),
            ],
            example_intents=[
                "write a blog post",
                "draft a post",
                "edit this draft",
                "blog",
                "article",
                "write a post",
                "publish",
            ],
        ),
        AgentEntry(
            name="rag",
            description="Ingest, retrieve, and evaluate knowledge.",
            capabilities=[
                AgentCapability("rag.ingest", "Ingest documents."),
                AgentCapability("rag.retrieve", "Retrieve relevant passages."),
                AgentCapability("rag.evaluate", "Evaluate retrieval quality."),
            ],
            example_intents=[
                "ingest these documents",
                "what do our documents say",
                "evaluate retrieval",
                "documents",
                "document",
                "docs",
                "pdf",
                "uploaded",
                "attachment",
                "knowledge base",
                "retrieve",
                "ingest",
            ],
        ),
        AgentEntry(
            name="mail",
            description="Read, draft, and send email.",
            capabilities=[
                AgentCapability("mail.read", "Read the inbox."),
                AgentCapability("mail.draft", "Draft an email."),
                AgentCapability("mail.send", "Send an email (requires approval)."),
            ],
            example_intents=[
                "read my inbox",
                "draft an email",
                "send the summary",
                "send an email",
                "email",
                "mail",
                "inbox",
                "draft a reply",
                "send it to",
            ],
        ),
        AgentEntry(
            name="search",
            description="Search, extract, and summarize web content.",
            capabilities=[
                AgentCapability("search.search", "Search the web."),
                AgentCapability("search.extract", "Extract content from a page."),
                AgentCapability("search.summarize", "Summarize results."),
            ],
            example_intents=[
                "search for",
                "extract from this page",
                "summarize these results",
                "search",
                "look up",
                "latest news",
                "find on the web",
                "web results",
            ],
        ),
    ]

    for entry in agents:
        registry.register(entry)

    return registry
