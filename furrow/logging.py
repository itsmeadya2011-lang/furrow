"""Logging configuration for Furrow.

Configures structlog to wrap stdlib logging when available, with a defensive
fallback to stdlib logging if structlog is missing.
"""

from __future__ import annotations

import contextvars
import logging
import sys
import uuid
from typing import Any

# Context variable for run correlation ID
_run_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("run_id", default=None)


def _configure_stdlib_fallback(level: str = "INFO") -> None:
    """Configure standard library logging as a fallback."""
    logging.basicConfig(
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        level=getattr(logging, level.upper(), logging.INFO),
        stream=sys.stdout,
    )


try:
    import structlog
    _STRUCTLOG_AVAILABLE = True
except ImportError:
    structlog = None  # type: ignore[assignment]
    _STRUCTLOG_AVAILABLE = False


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog to wrap stdlib logging."""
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


def set_run_id(run_id: str | None = None) -> str:
    """Set the run correlation ID for the current context. Returns the ID."""
    if run_id is None:
        run_id = uuid.uuid4().hex[:12]
    _run_id_var.set(run_id)
    return run_id


def get_run_id() -> str | None:
    """Get the current run correlation ID."""
    return _run_id_var.get()


def clear_run_id() -> None:
    """Clear the run correlation ID."""
    _run_id_var.set(None)


def bind_run_context(logger: Any, **kwargs: Any) -> Any:
    """Bind run context (run_id, cycle, task_id, etc.) to a logger."""
    run_id = get_run_id()
    if run_id:
        kwargs.setdefault("run_id", run_id)
    if _STRUCTLOG_AVAILABLE and hasattr(logger, "bind"):
        return logger.bind(**kwargs)
    return logger
