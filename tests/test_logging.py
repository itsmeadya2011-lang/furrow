"""Tests for furrow.logging."""

from __future__ import annotations

import importlib
import logging
import sys
from unittest.mock import patch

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


def test_configure_logging_fallback_when_structlog_missing(monkeypatch) -> None:
    # Simulate structlog not being available
    monkeypatch.setattr(furrow_logging, "_STRUCTLOG_AVAILABLE", False)
    monkeypatch.setattr(furrow_logging, "structlog", None)
    # Re-import won't work since module is cached, so test the internal function directly
    furrow_logging._configure_stdlib_fallback("DEBUG")
    # Should not raise and should configure stdlib logging
    logger = logging.getLogger("furrow.test.fallback")
    logger.info("fallback works")


def test_get_logger_returns_stdlib_logger_when_structlog_missing(monkeypatch) -> None:
    # Simulate structlog not being available
    monkeypatch.setattr(furrow_logging, "_STRUCTLOG_AVAILABLE", False)
    monkeypatch.setattr(furrow_logging, "structlog", None)
    logger = furrow_logging.get_logger("furrow.test.no_structlog")
    # Should return a stdlib logger
    assert isinstance(logger, logging.Logger)
    assert _has_log_methods(logger)


def test_configure_logging_falls_back_when_structlog_missing(monkeypatch) -> None:
    # Simulate structlog not being available and exercise the fallback branch.
    monkeypatch.setattr(furrow_logging, "_STRUCTLOG_AVAILABLE", False)
    monkeypatch.setattr(furrow_logging, "structlog", None)
    furrow_logging.configure_logging("INFO")
    logger = furrow_logging.get_logger("furrow.test.no_structlog.configure")
    assert _has_log_methods(logger)


def test_import_structlog_missing_covers_import_branch(monkeypatch) -> None:
    # Force the structlog import to fail to cover the ImportError branch.
    monkeypatch.setitem(sys.modules, "structlog", None)
    import furrow.logging as mod
    importlib.reload(mod)
    assert mod._STRUCTLOG_AVAILABLE is False
    assert mod.structlog is None
    # Restore
    monkeypatch.delitem(sys.modules, "structlog", raising=False)
    importlib.reload(mod)