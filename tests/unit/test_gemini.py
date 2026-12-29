"""Unit tests for the Gemini provider.

Uses ``httpx.MockTransport`` so the offline suite never makes a network call
or needs a real API key.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from agentic_platform.config import settings
from agentic_platform.llm.providers.gemini import (
    GeminiAPIError,
    GeminiConfigurationError,
    GeminiProvider,
)

EXPECTED_PROMPT_TOKENS = 11
EXPECTED_OUTPUT_TOKENS = 5
EXPECTED_STREAM_PROMPT_TOKENS = 7
EXPECTED_STREAM_OUTPUT_TOKENS = 3
EXPECTED_STREAM_CHUNKS = 2

SUCCESS_BODY: dict[str, Any] = {
    "candidates": [
        {
            "content": {"parts": [{"text": "Hello from Gemini"}], "role": "model"},
            "finishReason": "STOP",
        }
    ],
    "usageMetadata": {"promptTokenCount": 11, "candidatesTokenCount": 5},
    "modelVersion": "gemini-test",
}


@pytest.mark.asyncio
async def test_gemini_complete_sends_system_instruction_and_usage() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["key"] = request.headers.get("x-goog-api-key")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=SUCCESS_BODY)

    provider = GeminiProvider(api_key="test-key", transport=httpx.MockTransport(handler))
    response = await provider.complete(
        model="models/gemini-test",
        messages=[
            {"role": "system", "content": "Be terse."},
            {"role": "user", "content": "Hi"},
        ],
        temperature=0.2,
        max_tokens=64,
    )

    assert captured["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-test:generateContent"
    )
    assert captured["key"] == "test-key"
    payload = captured["payload"]
    assert payload["systemInstruction"] == {"parts": [{"text": "Be terse."}]}
    assert payload["contents"] == [{"role": "user", "parts": [{"text": "Hi"}]}]
    assert payload["generationConfig"] == {"temperature": 0.2, "maxOutputTokens": 64}
    assert response.content == "Hello from Gemini"
    assert response.provider == "gemini"
    assert response.model == "gemini-test"
    assert response.input_tokens == EXPECTED_PROMPT_TOKENS
    assert response.output_tokens == EXPECTED_OUTPUT_TOKENS
    assert response.cost_usd == 0.0


@pytest.mark.asyncio
async def test_gemini_maps_assistant_role_and_merges_consecutive_turns() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, json=SUCCESS_BODY)

    provider = GeminiProvider(api_key="test-key", transport=httpx.MockTransport(handler))
    await provider.complete(
        model="gemini-test",
        messages=[
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
            {"role": "assistant", "content": "answer"},
        ],
        temperature=0.0,
        max_tokens=32,
    )

    contents = captured["payload"]["contents"]
    assert contents[0] == {
        "role": "user",
        "parts": [{"text": "one"}, {"text": "two"}],
    }
    assert contents[1] == {"role": "model", "parts": [{"text": "answer"}]}


@pytest.mark.asyncio
async def test_gemini_http_error_is_reported_without_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"error": {"message": "quota exceeded for project"}},
        )

    provider = GeminiProvider(api_key="test-key", transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiAPIError, match="429.*quota exceeded"):
        await provider.complete(
            model="gemini-test",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.0,
            max_tokens=16,
        )


@pytest.mark.asyncio
async def test_gemini_transport_error_is_wrapped() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)  # noqa: TRY003

    provider = GeminiProvider(api_key="test-key", transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiAPIError, match="request failed"):
        await provider.complete(
            model="gemini-test",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.0,
            max_tokens=16,
        )


@pytest.mark.asyncio
async def test_gemini_blocked_prompt_raises() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})

    provider = GeminiProvider(api_key="test-key", transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiAPIError, match="no candidates: SAFETY"):
        await provider.complete(
            model="gemini-test",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.0,
            max_tokens=16,
        )


@pytest.mark.asyncio
async def test_gemini_rejects_message_list_without_contents() -> None:
    provider = GeminiProvider(api_key="test-key")
    with pytest.raises(GeminiAPIError, match="at least one user"):
        await provider.complete(
            model="gemini-test",
            messages=[{"role": "system", "content": "only a system prompt"}],
            temperature=0.0,
            max_tokens=16,
        )


def test_gemini_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", None)
    with pytest.raises(GeminiConfigurationError):
        GeminiProvider()


@pytest.mark.asyncio
async def test_gemini_streams_sse_chunks_and_usage() -> None:
    events: list[dict[str, Any]] = [
        {"candidates": [{"content": {"parts": [{"text": "Hello"}]}}]},
        {
            "candidates": [
                {
                    "content": {"parts": [{"text": " world"}]},
                    "finishReason": "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": EXPECTED_STREAM_PROMPT_TOKENS,
                "candidatesTokenCount": EXPECTED_STREAM_OUTPUT_TOKENS,
            },
            "modelVersion": "gemini-test",
        },
    ]
    sse_body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["key"] = request.headers.get("x-goog-api-key")
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            text=sse_body,
            headers={"content-type": "text/event-stream"},
        )

    provider = GeminiProvider(api_key="test-key", transport=httpx.MockTransport(handler))
    chunks = [
        chunk
        async for chunk in provider.stream(
            model="gemini-test",
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0.0,
            max_tokens=32,
        )
    ]

    assert captured["url"] == (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        "gemini-test:streamGenerateContent?alt=sse"
    )
    assert captured["key"] == "test-key"
    assert captured["payload"]["contents"] == [{"role": "user", "parts": [{"text": "Hi"}]}]
    content_chunks = [chunk for chunk in chunks if chunk.content]
    assert len(content_chunks) == EXPECTED_STREAM_CHUNKS
    assert [chunk.content for chunk in content_chunks] == ["Hello", " world"]
    assert all(chunk.provider == "gemini" for chunk in chunks)
    done = chunks[-1]
    assert done.done
    assert done.model == "gemini-test"
    assert done.input_tokens == EXPECTED_STREAM_PROMPT_TOKENS
    assert done.output_tokens == EXPECTED_STREAM_OUTPUT_TOKENS
    assert done.cost_usd == 0.0
