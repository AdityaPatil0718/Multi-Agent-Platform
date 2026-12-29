"""LLM abstraction layer.

All LLM calls go through :class:`agentic_platform.llm.gateway.ModelGateway`,
which is the single swap point for changing the model backend (Anthropic <-> AWS
Bedrock/AgentCore) by configuration only.

Additional modules:

* ``token_counter`` — pre-call estimates and post-call usage recording.
* ``rate_limiter`` — Redis token bucket per user / agent / model.
* ``chainer`` — multi-step LLM + tool chains.
* ``chain_prompts`` — named YAML prompt templates.
"""

from agentic_platform.llm.gateway import ModelGateway
from agentic_platform.llm.types import LLMResponse

__all__ = ["ModelGateway", "LLMResponse"]
