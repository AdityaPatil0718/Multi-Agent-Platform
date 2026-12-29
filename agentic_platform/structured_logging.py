"""Structured JSON logging.

Emits one JSON object per log line carrying the standard request/session/agent
IDs so logs can be correlated with OpenTelemetry traces. Credentials, tokens
and full document contents are never logged (rule 7).
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

# Correlation attributes that may be attached to a log record via ``extra``.
CORRELATION_ATTRS = (
    "request_id",
    "session_id",
    "agent",
    "mcp_server",
    "tool",
    "step_id",
)


class JSONFormatter(logging.Formatter):
    """Format a :class:`logging.LogRecord` as a single-line JSON object."""

    def format(self, record: logging.LogRecord) -> str:  # noqa: D401
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "line": record.lineno,
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        for attr in CORRELATION_ATTRS:
            value = getattr(record, attr, None)
            if value is not None:
                payload[attr] = value
        return json.dumps(payload)


def setup_logging(level: str = "INFO") -> None:
    """Configure the root logger to emit structured JSON to stdout.

    Calling this replaces any previously configured handlers so repeated
    setup (e.g. in tests) is idempotent.
    """
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)


def get_logger(name: str) -> logging.Logger:
    """Return a logger for *name*."""
    return logging.getLogger(name)
