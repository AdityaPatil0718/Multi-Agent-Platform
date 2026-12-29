"""Files attached to a chat reach the model without any routing keyword."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from agentic_platform.config import settings
from agentic_platform.coordinator.graph import Coordinator
from agentic_platform.llm.gateway import ModelGateway
from agentic_platform.llm.types import LLMStreamChunk
from agentic_platform.session.store import SqliteSessionStore


class RecordingGateway(ModelGateway):
    def __init__(self) -> None:
        super().__init__()
        self.system = ""

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
        self.system = messages[0]["content"]
        yield LLMStreamChunk(content="ok then", model=self.model, provider="fake")
        yield LLMStreamChunk(done=True, model=self.model, provider="fake")


@pytest.mark.parametrize("task", ["summarize it", "summarize", "summarize the pdf"])
async def test_attached_document_is_read_and_remembered(
    task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "rag_kb_dir", str(tmp_path))
    (tmp_path / "report-1.txt").write_text("report.pdf\n\nDrone perimeter findings", "utf-8")
    gateway = RecordingGateway()
    coordinator = Coordinator(store=SqliteSessionStore(tmp_path / "s.db"), gateway=gateway)

    async for _ in coordinator.run("s1", "u", task, document_ids=["report-1", "../secret"]):
        pass
    assert "Drone perimeter findings" in gateway.system

    gateway.system = ""
    async for _ in coordinator.run("s1", "u", "and the key points?"):
        pass
    assert "Drone perimeter findings" in gateway.system
