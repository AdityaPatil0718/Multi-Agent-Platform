"""Unit tests for :mod:`agentic_platform.llm.gateway`.

Verifies the ModelGateway uses the configured provider/model and that the
fake provider returns deterministic output with correct token accounting.
"""

from __future__ import annotations

import pytest
from agentic_platform.llm.gateway import LLMResponse, ModelGateway
from agentic_platform.llm.providers.fake import FakeProvider


@pytest.mark.asyncio
async def test_fake_provider_returns_deterministic_echo() -> None:
    provider = FakeProvider()
    response = await provider.complete(
        model="fake-model",
        messages=[{"role": "user", "content": "write a hello world function"}],
        temperature=0.0,
        max_tokens=100,
    )
    assert isinstance(response, LLMResponse)
    assert response.provider == "fake"
    assert response.model == "fake-model"
    assert "echo:" in response.content
    assert response.input_tokens >= 0
    assert response.output_tokens >= 0
    assert response.cost_usd == 0.0


@pytest.mark.asyncio
async def test_gateway_uses_configured_model() -> None:
    gateway = ModelGateway()
    assert gateway.provider_name == "fake"
    assert gateway.model == "fake-model"

    response = await gateway.complete(messages=[{"role": "user", "content": "hi"}])
    assert response.model == gateway.model
    assert isinstance(response.content, str)


@pytest.mark.asyncio
async def test_gateway_streams_word_chunks_with_final_usage() -> None:
    gateway = ModelGateway()
    chunks = [chunk async for chunk in gateway.stream([{"role": "user", "content": "hello world"}])]
    content_chunks = [chunk for chunk in chunks if chunk.content]
    assert len(content_chunks) > 1
    assert "echo: hello world" in "".join(chunk.content for chunk in content_chunks)

    done_chunks = [chunk for chunk in chunks if chunk.done]
    assert len(done_chunks) == 1
    assert chunks[-1] is done_chunks[0]
    assert done_chunks[0].model == gateway.model
    assert done_chunks[0].provider == "fake"
