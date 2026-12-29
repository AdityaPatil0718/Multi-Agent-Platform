"""Pytest configuration.

Sets deterministic, offline configuration before any platform module is
imported so tests run without API keys or external services.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("ENV", "test")
os.environ.setdefault("LOG_LEVEL", "DEBUG")
os.environ.setdefault("LLM_PROVIDER", "fake")
os.environ.setdefault("LLM_MODEL", "fake-model")
os.environ.setdefault("JWT_SECRET_KEY", "test-insecure-secret")
os.environ.setdefault(
    "SESSION_DB_PATH",
    str(Path(tempfile.gettempdir()) / f"agentic_platform_test_{os.getpid()}_sessions.db"),
)
