"""LLM provider registry.

Maps provider names (from ``LLM_PROVIDER``) to provider classes. Adding a
new backend requires only registering it here plus config.
"""

from agentic_platform.llm.providers.anthropic import AnthropicProvider
from agentic_platform.llm.providers.base import LLMProvider
from agentic_platform.llm.providers.bedrock import BedrockProvider
from agentic_platform.llm.providers.fake import FakeProvider
from agentic_platform.llm.providers.gemini import GeminiProvider

PROVIDERS: dict[str, type[LLMProvider]] = {
    "fake": FakeProvider,
    "gemini": GeminiProvider,
    "anthropic": AnthropicProvider,
    "bedrock": BedrockProvider,
}

__all__ = [
    "LLMProvider",
    "PROVIDERS",
    "FakeProvider",
    "GeminiProvider",
    "AnthropicProvider",
    "BedrockProvider",
]
