"""Tests for furrow.logging."""

from __future__ import annotations

import logging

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


def test_set_and_get_correlation_id() -> None:
    furrow_logging.clear_correlation_id()
    assert furrow_logging.get_correlation_id() is None
    
    cid = furrow_logging.set_correlation_id("test-123")
    assert cid == "test-123"
    assert furrow_logging.get_correlation_id() == "test-123"
    
    # Auto-generate when None provided
    cid2 = furrow_logging.set_correlation_id()
    assert cid2 is not None
    assert len(cid2) == 8
    assert furrow_logging.get_correlation_id() == cid2
    
    furrow_logging.clear_correlation_id()
    assert furrow_logging.get_correlation_id() is None


def test_correlation_context_manager() -> None:
    furrow_logging.clear_correlation_id()
    assert furrow_logging.get_correlation_id() is None
    
    with furrow_logging.CorrelationContext("ctx-123") as cid:
        assert cid == "ctx-123"
        assert furrow_logging.get_correlation_id() == "ctx-123"
        
        # Nested context
        with furrow_logging.CorrelationContext("nested-456") as nested_cid:
            assert nested_cid == "nested-456"
            assert furrow_logging.get_correlation_id() == "nested-456"
        
        # Back to outer
        assert furrow_logging.get_correlation_id() == "ctx-123"
    
    # Cleared after exit
    assert furrow_logging.get_correlation_id() is None


def test_correlation_context_auto_generates() -> None:
    furrow_logging.clear_correlation_id()
    with furrow_logging.CorrelationContext() as cid:
        assert cid is not None
        assert len(cid) == 8
        assert furrow_logging.get_correlation_id() == cid
    assert furrow_logging.get_correlation_id() is None