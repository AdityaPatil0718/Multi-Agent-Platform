"""Deterministic offline provider used for tests and demos.

No network and no API key required. Output is a templated echo so the
coordinator and graph are testable without a real LLM. The stream is split
into word-sized chunks to exercise the streaming path deterministically.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from agentic_platform.llm.providers.base import LLMProvider
from agentic_platform.llm.types import LLMResponse, LLMStreamChunk


class FakeProvider(LLMProvider):
    """Fake provider returning a deterministic echo of the last user message."""

    async def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        last = messages[-1]["content"] if messages else ""
        content = f"[fake:{model}] echo: {last[:80]}"
        input_tokens = sum(len(m.get("content", "")) // 4 for m in messages)
        output_tokens = len(content) // 4
        return LLMResponse(
            content=content,
            model=model,
            provider="fake",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=0.0,
        )

    async def stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[LLMStreamChunk]:
        response = await self.complete(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        words = response.content.split(" ")
        for index, word in enumerate(words):
            piece = word if index == 0 else f" {word}"
            yield LLMStreamChunk(content=piece, model=response.model, provider=response.provider)
            await asyncio.sleep(0)
        yield LLMStreamChunk(
            done=True,
            model=response.model,
            provider=response.provider,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=response.cost_usd,
        )
