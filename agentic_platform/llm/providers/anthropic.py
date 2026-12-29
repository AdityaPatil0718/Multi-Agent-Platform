"""Anthropic provider (default real provider).

Wired up when ``LLM_PROVIDER=anthropic``. The streaming completion and
token counting are implemented when real-LLM tuning is scheduled; the
interface here matches :class:`agentic_platform.llm.providers.base.LLMProvider`.
"""

from __future__ import annotations

from agentic_platform.config import settings
from agentic_platform.llm.providers.base import LLMProvider
from agentic_platform.llm.types import LLMResponse


class AnthropicProvider(LLMProvider):
    """Anthropic Claude provider."""

    def __init__(self, api_key: str | None = None) -> None:
        self._api_key = api_key or settings.anthropic_api_key

    async def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        raise NotImplementedError("Anthropic streaming completion is wired in the real-LLM phase")
