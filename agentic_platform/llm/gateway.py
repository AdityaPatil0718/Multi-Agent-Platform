"""ModelGateway — the single point through which the platform calls LLMs.

The gateway routes every LLM call to a provider selected by configuration
(``LLM_PROVIDER``). Model names are never hard-coded: they come from
configuration (``LLM_MODEL``) and, once the ``model_prices`` table exists
(Phase 7), prices are read per call from the row effective at call time.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

from agentic_platform.config import settings
from agentic_platform.llm.providers import PROVIDERS, LLMProvider
from agentic_platform.llm.types import LLMResponse, LLMStreamChunk
from agentic_platform.structured_logging import get_logger

logger = get_logger(__name__)


class ModelGateway:
    """Gateway that routes LLM calls to the configured provider."""

    def __init__(self) -> None:
        self._provider: LLMProvider = PROVIDERS[settings.llm_provider]()
        # Model is read from configuration, never hard-coded (spec rule 2).
        self._model: str = settings.llm_model

    @property
    def model(self) -> str:
        """The model used for completions."""
        return self._model

    @property
    def provider_name(self) -> str:
        """The name of the underlying provider."""
        return settings.llm_provider

    async def complete(self, messages: list[dict[str, str]]) -> LLMResponse:
        """Complete a chat through the configured provider/model.

        Args:
            messages: Chat messages in ``[{"role": "...", "content": "..."}]`` form.

        Returns:
            An :class:`LLMResponse` with content, token counts and cost.
        """
        logger.debug(
            "llm_call",
            extra={
                "provider": self.provider_name,
                "model": self._model,
                "message_count": len(messages),
            },
        )
        response = await self._provider.complete(
            model=self._model,
            messages=messages,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        logger.info(
            "llm_call_completed",
            extra={
                "provider": response.provider,
                "model": response.model,
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "cost_usd": response.cost_usd,
            },
        )
        return response

    async def stream(self, messages: list[dict[str, str]]) -> AsyncIterator[LLMStreamChunk]:
        """Stream a chat completion, yielding deltas as the model generates them.

        Yields content chunks followed by a final ``done=True`` chunk with
        provider/model and usage totals.
        """
        logger.debug(
            "llm_stream_started",
            extra={
                "provider": self.provider_name,
                "model": self._model,
                "message_count": len(messages),
            },
        )
        async for chunk in self._provider.stream(
            model=self._model,
            messages=messages,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        ):
            if chunk.done:
                logger.info(
                    "llm_stream_completed",
                    extra={
                        "provider": chunk.provider,
                        "model": chunk.model,
                        "input_tokens": chunk.input_tokens,
                        "output_tokens": chunk.output_tokens,
                        "cost_usd": chunk.cost_usd,
                    },
                )
            yield chunk
