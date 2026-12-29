"""AWS Bedrock / AgentCore provider (stubbed until Phase 9).

Selected by ``LLM_PROVIDER=bedrock`` — a configuration-only change, no code
rewrite required (spec rule 2).
"""

from __future__ import annotations

from agentic_platform.llm.providers.base import LLMProvider
from agentic_platform.llm.types import LLMResponse


class BedrockProvider(LLMProvider):
    """AWS Bedrock provider (implemented in Phase 9)."""

    async def complete(
        self,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> LLMResponse:
        raise NotImplementedError("Bedrock provider is implemented in Phase 9")
