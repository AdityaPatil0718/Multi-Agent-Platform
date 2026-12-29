"""Unit tests for :mod:`agentic_platform.structured_logging`.

Verifies structured JSON output and that correlation IDs flow through.
"""

from __future__ import annotations

import json
import logging

from agentic_platform.structured_logging import JSONFormatter

LOGGER_NAME = "agentic_platform.test.logger"
LOGGER_MODULE = "module"
LOGGER_LINE = 42


def test_json_formatter_emits_valid_json_with_correlation_ids() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JSONFormatter())
    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers = [handler]
    logger.setLevel(logging.INFO)

    record = logging.LogRecord(
        name=LOGGER_NAME,
        level=logging.INFO,
        pathname="module.py",
        lineno=LOGGER_LINE,
        msg="agent started",
        args=None,
        exc_info=None,
    )
    record.request_id = "req-abc"
    record.session_id = "sess-123"
    record.agent = "coding"
    record.tool = "code.generate"

    output = handler.format(record)
    data = json.loads(output)

    assert data["message"] == "agent started"
    assert data["level"] == "INFO"
    assert data["logger"] == LOGGER_NAME
    assert data["module"] == LOGGER_MODULE
    assert data["line"] == LOGGER_LINE
    assert data["request_id"] == "req-abc"
    assert data["session_id"] == "sess-123"
    assert data["agent"] == "coding"
    assert data["tool"] == "code.generate"
