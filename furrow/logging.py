"""Logging configuration for Furrow.

Configures structlog to wrap stdlib logging when available, with a defensive
fallback to stdlib logging if structlog is missing. Provides correlation ID
support for distributed tracing across the orchestrator, agents, and web server.
"""

from __future__ import annotations

import contextvars
import logging
import sys
import uuid
from typing import Any

# Context variable to hold the correlation ID for the current request/run
_correlation_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "correlation_id", default=None
)


def _configure_stdlib_fallback(level: str = "INFO") -> None:
    """Configure standard library logging as a fallback."""
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        level=getattr(logging, level.upper(), logging.INFO),
        stream=sys.stdout,
    )


def _correlation_processor(_, __, event_dict: dict[str, Any]) -> dict[str, Any]:
    """Add correlation ID to log events if present."""
    cid = _correlation_id.get()
    if cid is not None:
        event_dict["correlation_id"] = cid
    return event_dict


try:
    import structlog
    _STRUCTLOG_AVAILABLE = True
except ImportError:
    structlog = None  # type: ignore[assignment]
    _STRUCTLOG_AVAILABLE = False


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog to wrap stdlib logging with correlation ID support."""
    log_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        level=log_level,
        stream=sys.stdout,
    )

    if not _STRUCTLOG_AVAILABLE:
        # Fall back to stdlib logging if structlog is not available
        _configure_stdlib_fallback(level)
        return

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _correlation_processor,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.UnicodeDecoder(),
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> Any:
    """Return a structlog logger, falling back to stdlib if needed."""
    if _STRUCTLOG_AVAILABLE:
        return structlog.get_logger(name)
    return logging.getLogger(name)


def set_correlation_id(correlation_id: str | None = None) -> str:
    """Set the correlation ID for the current context.

    If no ID is provided, generates a new UUID. Returns the ID that was set.
    """
    cid = correlation_id or str(uuid.uuid4())[:8]
    _correlation_id.set(cid)
    return cid


def get_correlation_id() -> str | None:
    """Get the current correlation ID, or None if not set."""
    return _correlation_id.get()


def clear_correlation_id() -> None:
    """Clear the correlation ID from the current context."""
    _correlation_id.set(None)


class CorrelationContext:
    """Context manager for setting a correlation ID temporarily.

    Usage:
        with CorrelationContext("my-run-123"):
            logger.info("Starting run")  # includes correlation_id
        # correlation ID is restored to previous value
    """

    def __init__(self, correlation_id: str | None = None):
        self._new_id = correlation_id or str(uuid.uuid4())[:8]
        self._old_id: str | None = None

    def __enter__(self) -> str:
        self._old_id = _correlation_id.get()
        _correlation_id.set(self._new_id)
        return self._new_id

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._old_id is not None:
            _correlation_id.set(self._old_id)
        else:
            _correlation_id.set(None)

    @property
    def correlation_id(self) -> str:
        return self._new_id
