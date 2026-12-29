"""Unit tests for :mod:`agentic_platform.coordinator.registry`.

Verifies the six-agent registry, capability lookup, and keyword-based
routing used by the Phase 1 supervisor.
"""

from __future__ import annotations

from agentic_platform.coordinator.registry import (
    AgentCapability,
    AgentEntry,
    AgentRegistry,
    build_default_registry,
)


def test_registry_register_and_get() -> None:
    registry = AgentRegistry()
    entry = AgentEntry(
        name="coding",
        description="Generate, debug, and test code.",
        capabilities=[AgentCapability("code.generate", "Generate code.")],
        example_intents=["write a python function"],
    )
    registry.register(entry)
    assert registry.get("coding") is entry
    assert registry.get("nonexistent") is None


def test_default_registry_has_six_agents() -> None:
    registry = build_default_registry()
    names = {entry.name for entry in registry.list()}
    assert names == {"coding", "git", "blog", "rag", "mail", "search"}


def test_route_matches_keyword_intent() -> None:
    registry = build_default_registry()
    assert registry.route("write a blog post about tires") == "blog"
    assert registry.route("send an email to bob@example.com") == "mail"
    assert registry.route("search for the latest news") == "search"
    assert registry.route("clone this repo and push it") == "git"


def test_route_defaults_none_for_unknown() -> None:
    registry = build_default_registry()
    assert registry.route("frobnicate the widget") is None


def test_route_leaves_general_chat_to_direct_coordinator() -> None:
    registry = build_default_registry()
    for message in (
        "hi im aditya",
        "how are you",
        "what is my name?",
        "look also LLM dont have memory of current session.",
    ):
        assert registry.route(message) is None


def test_route_matches_whole_words_only() -> None:
    registry = build_default_registry()
    # "search" inside "research", "code" inside "decode", "mail" inside "email"
    assert registry.route("research quantum computing") is None
    assert registry.route("decode this message") is None
    # Whole-word specialist requests still route.
    assert registry.route("help me research a blog topic") == "blog"
