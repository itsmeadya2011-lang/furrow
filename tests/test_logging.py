from __future__ import annotations

import logging
from typing import Any

import pytest

from furrow import logging as furrow_logging
from furrow.logging import (
    _configure_stdlib_fallback,
    configure_logging,
    get_logger,
)


@pytest.fixture
def basic_config_spy(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture calls to ``logging.basicConfig`` for deterministic assertions.

    pytest's logging plugin keeps a handler on the root logger, which makes
    ``logging.basicConfig`` a no-op during tests. Spying on the call lets us
    assert the level mapping without depending on global logger state.
    """
    calls: list[dict[str, Any]] = []

    def fake_basic_config(*args: Any, **kwargs: Any) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(logging, "basicConfig", fake_basic_config)
    return calls


def test_configure_logging_valid_level_string(basic_config_spy):
    # Should not raise and should request INFO level configuration.
    configure_logging("INFO")
    assert len(basic_config_spy) >= 1
    assert basic_config_spy[0]["level"] == logging.INFO


def test_configure_logging_lowercase_level_string(basic_config_spy):
    # Level parsing is case-insensitive via ``level.upper()``.
    configure_logging("debug")
    assert basic_config_spy[0]["level"] == logging.DEBUG


def test_configure_logging_invalid_level_defaults_to_info(basic_config_spy):
    # Invalid level strings must not raise and fall back to INFO.
    configure_logging("NOTALEVEL")
    assert basic_config_spy[0]["level"] == logging.INFO


def test_configure_stdlib_fallback_configures_root(basic_config_spy):
    # Direct invocation of the fallback path must configure stdlib logging.
    _configure_stdlib_fallback("INFO")
    assert len(basic_config_spy) == 1
    assert basic_config_spy[0]["level"] == logging.INFO


def test_configure_stdlib_fallback_invalid_level_defaults_to_info(basic_config_spy):
    _configure_stdlib_fallback("NOTALEVEL")
    assert basic_config_spy[0]["level"] == logging.INFO


def test_configure_logging_fallback_when_structlog_missing(
    monkeypatch: pytest.MonkeyPatch, basic_config_spy
):
    # Simulate structlog being unavailable and ensure the fallback path runs.
    monkeypatch.setattr(furrow_logging, "_STRUCTLOG_AVAILABLE", False)
    monkeypatch.setattr(furrow_logging, "structlog", None)

    configure_logging("INFO")  # must not raise
    # Both the primary basicConfig and the fallback basicConfig are invoked.
    assert len(basic_config_spy) == 2
    assert all(call["level"] == logging.INFO for call in basic_config_spy)


def test_configure_logging_configures_structlog_when_available(
    monkeypatch: pytest.MonkeyPatch, basic_config_spy
):
    # When structlog is present, configure_logging must call structlog.configure.
    if not furrow_logging._STRUCTLOG_AVAILABLE:
        pytest.skip("structlog is not installed")

    configured: list[dict[str, Any]] = []
    monkeypatch.setattr(
        furrow_logging.structlog,
        "configure",
        lambda **kwargs: configured.append(kwargs),
    )

    configure_logging("INFO")
    assert len(configured) == 1
    assert configured[0]["context_class"] is dict


def test_get_logger_returns_usable_logger():
    logger = get_logger("furrow.test")
    assert logger is not None
    # Loggers (structlog or stdlib) expose the standard logging methods.
    for method in ("debug", "info", "warning", "error", "critical"):
        assert callable(getattr(logger, method))
    # Calling a method must not raise.
    logger.info("hello")


def test_get_logger_fallback_when_structlog_missing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(furrow_logging, "_STRUCTLOG_AVAILABLE", False)
    monkeypatch.setattr(furrow_logging, "structlog", None)

    logger = get_logger("furrow.test.fallback")
    # Fallback returns a stdlib logger.
    assert isinstance(logger, logging.Logger)
    assert logger.name == "furrow.test.fallback"
    for method in ("debug", "info", "warning", "error", "critical"):
        assert callable(getattr(logger, method))
    logger.info("hello")