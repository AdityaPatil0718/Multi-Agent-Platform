"""Unit tests for :mod:`agentic_platform.config`.

Verifies that configuration is read from the environment (no hard-coded
model names or providers) and that the provider can be swapped by config.
"""

from __future__ import annotations

import pytest
from agentic_platform.config import Settings
from pydantic import ValidationError

EXPECTED_BUDGET_USD = 10.0
EXPECTED_HISTORY_LIMIT = 12


def test_settings_loads_from_environment() -> None:
    settings = Settings()
    assert settings.app_name == "agentic-platform"
    assert settings.env == "test"
    assert settings.llm_provider == "fake"
    assert settings.llm_model == "fake-model"
    assert settings.default_session_budget_usd == EXPECTED_BUDGET_USD


def test_provider_swap_is_config_only(monkeypatch) -> None:
    """Changing LLM_PROVIDER must swap the backend without code changes."""
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.setenv("LLM_MODEL", "bedrock-claude-sonnet")
    settings = Settings()
    assert settings.llm_provider == "bedrock"
    assert settings.llm_model == "bedrock-claude-sonnet"


def test_gemini_provider_is_config_only(monkeypatch) -> None:
    """Gemini is selected and configured entirely through the environment."""
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "gemini-test")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    settings = Settings()
    assert settings.llm_provider == "gemini"
    assert settings.llm_model == "gemini-test"
    assert settings.gemini_api_key == "test-key"


def test_unknown_provider_is_rejected(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "not-a-real-provider")
    with pytest.raises(ValidationError, match="llm_provider"):
        Settings()


def test_history_limit_is_configurable(monkeypatch) -> None:
    monkeypatch.setenv("MAX_HISTORY_MESSAGES", str(EXPECTED_HISTORY_LIMIT))
    assert Settings().max_history_messages == EXPECTED_HISTORY_LIMIT
