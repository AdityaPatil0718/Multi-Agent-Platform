"""Model-based agent selection and live-search result parsing."""

from __future__ import annotations

from pathlib import Path

import pytest
from agentic_platform.coordinator.agent import BaseAgent
from agentic_platform.coordinator.graph import Coordinator
from agentic_platform.llm.gateway import LLMResponse, ModelGateway
from agentic_platform.session.store import SqliteSessionStore
from mcp_servers.search_server import handle_search_search, parse_grounded, parse_serper


class Router(ModelGateway):
    def __init__(self, reply: str) -> None:
        super().__init__()
        self.reply = reply

    async def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        return LLMResponse(self.reply, "m", "fake", 0, 0, 0.0)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [("search", "search"), ("Search.\n", "search"), ("none", "none"), ("banana", None)],
)
async def test_router_reply_is_validated(reply: str, expected: str | None, tmp_path: Path) -> None:
    coordinator = Coordinator(
        store=SqliteSessionStore(tmp_path / "s.db"), gateway=Router(reply)
    )
    history = [{"role": "user", "content": "whats todays weather in Pune"}]
    assert await coordinator._ask_router(history, "", False) == expected


def test_grounded_reply_keeps_answer_and_safe_links() -> None:
    result = parse_grounded(
        {
            "candidates": [
                {
                    "content": {"parts": [{"text": "Sunny."}]},
                    "groundingMetadata": {
                        "groundingChunks": [
                            {"web": {"uri": "https://a.example/x_(1)", "title": "a.example"}},
                            {"web": {"uri": "javascript:alert(1)", "title": "bad"}},
                        ]
                    },
                }
            ]
        }
    )
    assert result["answer"] == "Sunny."
    links = BaseAgent._source_links(result)
    assert "(https://a.example/x_(1%29)" in links
    assert "javascript" not in links


def test_serper_reply_keeps_answer_box_snippets_and_links() -> None:
    result = parse_serper(
        {
            "answerBox": {"temperature": "27"},
            "organic": [{"title": "Pune", "link": "https://w.example", "snippet": "Sunny"}],
        },
        5,
    )
    assert result["answerBox"] == {"temperature": "27"}
    assert result["results"] == [{"title": "Pune", "snippet": "Sunny"}]
    assert "https://w.example" in BaseAgent._source_links(result)


async def test_serper_without_key_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SEARCH_PROVIDER", "serper")
    monkeypatch.delenv("SERPER_API_KEY", raising=False)
    result = await handle_search_search("weather")
    assert "SERPER_API_KEY" in result["error"]
