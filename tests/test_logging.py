"""Tests for furrow.logging."""

import logging

from furrow.logging import configure_logging, get_logger


def test_configure_logging_sets_level():
    configure_logging("DEBUG")
    root = logging.getLogger()
    assert root.level == logging.DEBUG


def test_configure_logging_invalid_level_falls_back_to_info():
    configure_logging("NOT_A_LEVEL")
    root = logging.getLogger()
    assert root.level == logging.INFO


def test_get_logger_returns_logger():
    logger = get_logger("furrow.test")
    assert logger is not None
    assert isinstance(logger, logging.Logger)


def test_get_logger_same_name_returns_cached():
    logger1 = get_logger("furrow.test.same")
    logger2 = get_logger("furrow.test.same")
    assert logger1 is logger2
