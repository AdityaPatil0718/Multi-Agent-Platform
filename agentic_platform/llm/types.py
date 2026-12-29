"""Shared LLM types.

Kept in a dedicated module so that both the gateway and the concrete
providers can reference :class:`LLMResponse` without creating a circular
import between :mod:`agentic_platform.llm.gateway` and
:mod:`agentic_platform.llm.providers`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LLMResponse:
    """Result of a single (non-streaming) LLM call."""

    content: str
    model: str
    provider: str
    input_tokens: int
    output_tokens: int
    cost_usd: float


@dataclass(frozen=True)
class LLMStreamChunk:
    """One event from a streaming completion.

    Content chunks carry incremental ``content`` with ``done=False``. The
    final chunk has ``done=True`` and carries provider/model plus token usage
    and cost totals for the whole stream.
    """

    content: str = ""
    model: str = ""
    provider: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    done: bool = False
