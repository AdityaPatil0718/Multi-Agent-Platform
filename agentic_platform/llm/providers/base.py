"""Abstract base class for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator

from agentic_platform.llm.types import LLMResponse, LLMStreamChunk


class LLMProvider(ABC):
    """Abstract LLM provider.

    Concrete providers implement :meth:`complete` (and should override
    :meth:`stream` to yield tokens as the model generates them). Providers
    must never log credentials, tokens or full document contents (rule 7).
    """

    @abstractmethod
    async def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        """Generate a completion for *messages*.

        Args:
            model: Model identifier (from configuration, never hard-coded).
            messages: Chat messages.
            temperature: Sampling temperature.
            max_tokens: Maximum output tokens.

        Returns:
            An :class:`LLMResponse`.
        """
        raise NotImplementedError

    async def stream(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[LLMStreamChunk]:
        """Stream a completion incrementally for *messages*.

        The default implementation wraps :meth:`complete` as a single content
        chunk followed by a final usage chunk. Providers that support native
        streaming should override this.
        """
        response = await self.complete(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        if response.content:
            yield LLMStreamChunk(
                content=response.content,
                model=response.model,
                provider=response.provider,
            )
        yield LLMStreamChunk(
            done=True,
            model=response.model,
            provider=response.provider,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cost_usd=response.cost_usd,
        )
