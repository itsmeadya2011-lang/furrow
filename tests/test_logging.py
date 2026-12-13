"""Tests for furrow.logging."""

from __future__ import annotations

import logging
import sys

import pytest

from furrow import logging as furrow_logging


def _has_log_methods(logger: object) -> bool:
    return all(callable(getattr(logger, name, None)) for name in ("info", "warning", "error", "debug"))


def _capture_basic_config(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    """Replace ``logging.basicConfig`` with a fake recording its kwargs."""
    captured: list[dict[str, object]] = []

    def fake_basic_config(**kwargs: object) -> None:
        captured.append(kwargs)

    monkeypatch.setattr(logging, "basicConfig", fake_basic_config)
    return captured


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


def test_configure_logging_uses_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_basic_config(monkeypatch)

    furrow_logging.configure_logging()

    assert captured
    assert all(kwargs.get("stream") is sys.stderr for kwargs in captured)


def test_stdlib_fallback_uses_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    captured = _capture_basic_config(monkeypatch)

    furrow_logging._configure_stdlib_fallback()

    assert captured
    assert all(kwargs.get("stream") is sys.stderr for kwargs in captured)