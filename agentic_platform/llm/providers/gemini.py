"""Google Gemini provider.

Selected with ``LLM_PROVIDER=gemini``. The API key is read from
``GEMINI_API_KEY`` and model names from ``LLM_MODEL``. Calls the Gemini REST
``generateContent`` endpoint through ``httpx`` so no vendor SDK is required.

Cost is recorded as ``0.0`` until the cost ledger and ``model_prices`` table
land in Phase 7; token counts come from Gemini's ``usageMetadata``.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from agentic_platform.config import settings
from agentic_platform.llm.providers.base import LLMProvider
from agentic_platform.llm.types import LLMResponse, LLMStreamChunk

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
MAX_ERROR_DETAIL_CHARS = 300
HTTP_ERROR_THRESHOLD = 400
STREAM_ALT_FORMAT = "sse"


class GeminiConfigurationError(ValueError):
    """Raised when Gemini is selected without an API key."""

    def __init__(self) -> None:
        super().__init__("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")


class GeminiAPIError(RuntimeError):
    """Base error for Gemini provider failures."""


class GeminiRequestError(GeminiAPIError):
    """Raised when no user/assistant messages are available to send."""

    def __init__(self) -> None:
        super().__init__("Gemini request needs at least one user or assistant message")


class GeminiNoCandidatesError(GeminiAPIError):
    """Raised when Gemini returns no candidates (e.g. safety block)."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"Gemini returned no candidates: {reason}")


class GeminiEmptyResponseError(GeminiAPIError):
    """Raised when Gemini returns candidates without text content."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"Gemini returned empty content: {reason}")


class GeminiTransportError(GeminiAPIError):
    """Raised when the HTTP request to Gemini fails at transport level."""

    def __init__(self, error_name: str) -> None:
        super().__init__(f"Gemini request failed: {error_name}")


class GeminiHTTPError(GeminiAPIError):
    """Raised when Gemini responds with a 4xx/5xx status."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(f"Gemini API error {status_code}: {detail}")


class GeminiInvalidResponseError(GeminiAPIError):
    """Raised when Gemini responds with a non-JSON body."""

    def __init__(self) -> None:
        super().__init__("Gemini returned a non-JSON response")


def _build_payload(
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    """Convert chat messages to the Gemini ``generateContent`` payload."""
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    for message in messages:
        text = message.get("content", "")
        if not text:
            continue
        role = message.get("role", "user")
        if role == "system":
            system_parts.append(text)
            continue
        gemini_role = "model" if role == "assistant" else "user"
        if contents and contents[-1]["role"] == gemini_role:
            parts = contents[-1]["parts"]
            parts.append({"text": text})
        else:
            contents.append({"role": gemini_role, "parts": [{"text": text}]})

    if not contents:
        raise GeminiRequestError

    payload: dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
    return payload


def _error_detail(response: httpx.Response) -> str:
    """Extract a short, credential-free error message from a Gemini response."""
    try:
        data = response.json()
    except ValueError:
        return response.text[:MAX_ERROR_DETAIL_CHARS]
    error = data.get("error") or {}
    message = error.get("message") or response.text
    return str(message)[:MAX_ERROR_DETAIL_CHARS]


def _parse_response(data: dict[str, Any], model: str) -> LLMResponse:
    """Map a Gemini ``generateContent`` response to :class:`LLMResponse`."""
    candidates = data.get("candidates") or []
    if not candidates:
        feedback = data.get("promptFeedback") or {}
        reason = str(feedback.get("blockReason") or "no candidates returned")
        raise GeminiNoCandidatesError(reason)

    candidate = candidates[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    content = "".join(
        str(part.get("text", "")) for part in parts if not part.get("thought")
    ).strip()
    if not content:
        reason = str(candidate.get("finishReason") or "empty response")
        raise GeminiEmptyResponseError(reason)

    usage = data.get("usageMetadata") or {}
    return LLMResponse(
        content=content,
        model=str(data.get("modelVersion") or model),
        provider="gemini",
        input_tokens=int(usage.get("promptTokenCount") or 0),
        output_tokens=int(usage.get("candidatesTokenCount") or 0),
        cost_usd=0.0,
    )


class GeminiProvider(LLMProvider):
    """Google Gemini provider using the REST ``generateContent`` endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str = GEMINI_API_BASE,
        timeout_seconds: float | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        key = api_key or settings.gemini_api_key
        if not key:
            raise GeminiConfigurationError
        self._api_key = key
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds or settings.llm_timeout_seconds
        self._transport = transport

    async def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """Generate a completion through the Gemini API."""
        payload = _build_payload(messages, temperature, max_tokens)
        model_name = model.removeprefix("models/")
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await client.post(
                    f"{self._base_url}/models/{model_name}:generateContent",
                    headers={"x-goog-api-key": self._api_key},
                    json=payload,
                )
        except httpx.HTTPError as exc:
            raise GeminiTransportError(exc.__class__.__name__) from exc

        if response.status_code >= HTTP_ERROR_THRESHOLD:
            raise GeminiHTTPError(response.status_code, _error_detail(response))

        try:
            data = response.json()
        except ValueError as exc:
            raise GeminiInvalidResponseError from exc
        return _parse_response(data, model_name)

    async def stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream text deltas from Gemini's ``streamGenerateContent`` SSE API."""
        payload = _build_payload(messages, temperature, max_tokens)
        model_name = model.removeprefix("models/")
        model_version = model_name
        usage: dict[str, Any] = {}
        finish_reason = ""
        saw_text = False
        try:
            async with httpx.AsyncClient(
                timeout=self._timeout_seconds,
                transport=self._transport,
            ) as client:
                async with client.stream(
                    "POST",
                    f"{self._base_url}/models/{model_name}:streamGenerateContent",
                    params={"alt": STREAM_ALT_FORMAT},
                    headers={"x-goog-api-key": self._api_key},
                    json=payload,
                ) as response:
                    if response.status_code >= HTTP_ERROR_THRESHOLD:
                        await response.aread()
                        raise GeminiHTTPError(response.status_code, _error_detail(response))
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line.removeprefix("data:").strip()
                        if not raw:
                            continue
                        try:
                            data: dict[str, Any] = json.loads(raw)
                        except ValueError as exc:
                            raise GeminiInvalidResponseError from exc
                        model_version = str(data.get("modelVersion") or model_version)
                        metadata = data.get("usageMetadata")
                        if isinstance(metadata, dict):
                            usage = metadata
                        candidates = data.get("candidates") or []
                        if not candidates:
                            continue
                        candidate = candidates[0]
                        finish_reason = str(candidate.get("finishReason") or finish_reason)
                        parts = (candidate.get("content") or {}).get("parts") or []
                        for part in parts:
                            text = str(part.get("text", ""))
                            if text and not part.get("thought"):
                                saw_text = True
                                yield LLMStreamChunk(
                                    content=text,
                                    model=model_version,
                                    provider="gemini",
                                )
        except httpx.HTTPError as exc:
            raise GeminiTransportError(exc.__class__.__name__) from exc

        if not saw_text:
            if finish_reason and finish_reason != "STOP":
                raise GeminiEmptyResponseError(finish_reason)
            raise GeminiNoCandidatesError(finish_reason or "empty stream")

        yield LLMStreamChunk(
            done=True,
            model=model_version,
            provider="gemini",
            input_tokens=int(usage.get("promptTokenCount") or 0),
            output_tokens=int(usage.get("candidatesTokenCount") or 0),
            cost_usd=0.0,
        )
