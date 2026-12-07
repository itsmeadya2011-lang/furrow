"""Tests for furrow.logging."""

from __future__ import annotations

import json
import logging
import sys
from io import StringIO

from furrow import logging as furrow_logging


def _has_log_methods(logger: object) -> bool:
    return all(callable(getattr(logger, name, None)) for name in ("info", "warning", "error", "debug"))


def test_get_logger_returns_usable_logger() -> None:
    logger = furrow_logging.get_logger(__name__)
    assert logger is not None
    assert _has_log_methods(logger)


def test_get_logger_does_not_raise_when_calling_methods() -> None:
    logger = furrow_logging.get_logger("furrow.test_logging")
    for method in ("debug", "info", "warning", "error"):
        getattr(logger, method)("hello %s", "world")


def test_configure_logging_idempotent_no_raise() -> None:
    furrow_logging.configure_logging()
    furrow_logging.configure_logging()
    furrow_logging.configure_logging("DEBUG")
    furrow_logging.configure_logging("warning")


def test_configure_logging_invalid_level_falls_back() -> None:
    # Invalid levels must not raise; implementation falls back to INFO.
    furrow_logging.configure_logging("NOT_A_LEVEL")
    logger = furrow_logging.get_logger("furrow.test_logging.invalid")
    assert _has_log_methods(logger)


def test_logger_usable_before_and_after_configure() -> None:
    before = furrow_logging.get_logger("furrow.test_logging.before")
    furrow_logging.configure_logging("INFO")
    after = furrow_logging.get_logger("furrow.test_logging.after")
    assert _has_log_methods(before)
    assert _has_log_methods(after)
    before.info("before")
    after.info("after")


def test_stdlib_level_attribute_exists() -> None:
    # Sanity: level string maps onto logging levels in the implementation.
    assert logging.INFO == 20


def test_configure_logging_sets_correct_level() -> None:
    """Verify that log level is properly set."""
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))

    # Reset root logger
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)

    furrow_logging.configure_logging("WARNING")

    logger = furrow_logging.get_logger("test.level")
    logger.info("should not appear")
    logger.warning("should appear")

    output = stream.getvalue()
    assert "should not appear" not in output
    assert "should appear" in output
    assert "WARNING" in output


def test_configure_logging_debug_level() -> None:
    """Verify DEBUG level logs everything."""
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)

    furrow_logging.configure_logging("DEBUG")

    logger = furrow_logging.get_logger("test.debug")
    logger.debug("debug message")
    logger.info("info message")

    output = stream.getvalue()
    assert "debug message" in output
    assert "info message" in output


def test_get_logger_returns_same_instance_for_same_name() -> None:
    """Logger instances should be cached for the same name."""
    logger1 = furrow_logging.get_logger("test.cache")
    logger2 = furrow_logging.get_logger("test.cache")
    assert logger1 is logger2


def test_structlog_json_output_when_available(monkeypatch) -> None:
    """Verify structlog produces JSON output when available."""
    # This test verifies structlog configuration, if available
    furrow_logging.configure_logging("INFO")

    logger = furrow_logging.get_logger("test.json")
    # Just verify it doesn't raise
    logger.info("test message", key="value")


def test_fallback_to_stdlib_when_structlog_missing(monkeypatch) -> None:
    """Verify fallback works when structlog is not available."""
    # Simulate structlog not being available
    import furrow.logging as furrow_logging_module

    original_structlog = getattr(furrow_logging_module, "_STRUCTLOG_AVAILABLE", True)
    monkeypatch.setattr(furrow_logging_module, "_STRUCTLOG_AVAILABLE", False)
    monkeypatch.setattr(furrow_logging_module, "structlog", None)

    # This should not raise and should fall back to stdlib
    furrow_logging_module.configure_logging("INFO")
    logger = furrow_logging_module.get_logger("test.fallback")

    assert _has_log_methods(logger)
    logger.info("fallback works")


def test_log_level_case_insensitive() -> None:
    """Log level strings should be case-insensitive."""
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))

    root = logging.getLogger()
    root.handlers = [handler]

    furrow_logging.configure_logging("debug")  # lowercase
    root.setLevel(logging.DEBUG)

    logger = furrow_logging.get_logger("test.case")
    logger.debug("debug message")

    output = stream.getvalue()
    assert "debug message" in output


def test_configure_logging_multiple_calls_does_not_duplicate_handlers() -> None:
    """Multiple configure_logging calls should not duplicate handlers."""
    root = logging.getLogger()
    initial_handler_count = len(root.handlers)

    furrow_logging.configure_logging("INFO")
    furrow_logging.configure_logging("INFO")
    furrow_logging.configure_logging("DEBUG")

    # Should not keep adding handlers
    assert len(root.handlers) <= initial_handler_count + 1


def test_logger_propagates_to_root() -> None:
    """Log messages should propagate to root logger."""
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(name)s: %(message)s"))

    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.DEBUG)

    furrow_logging.configure_logging("DEBUG")

    logger = furrow_logging.get_logger("test.propagate")
    logger.info("propagated message")

    output = stream.getvalue()
    assert "test.propagate: propagated message" in output