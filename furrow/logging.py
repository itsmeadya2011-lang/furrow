"""Logging configuration for Furrow.

Configures structlog to wrap stdlib logging when available, with a defensive
fallback to stdlib logging if structlog is missing.

Provides context-aware logging with support for task IDs, cycle numbers,
and other structured context.
"""

from __future__ import annotations

import contextvars
import logging
import sys
from typing import Any

# Context variables for structured logging
_task_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("furrow_task_id", default=None)
_cycle_number: contextvars.ContextVar[int | None] = contextvars.ContextVar("furrow_cycle_number", default=None)
_run_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("furrow_run_id", default=None)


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


def _add_context(_, __, event_dict: dict[str, Any]) -> dict[str, Any]:
    """Add context variables to log events."""
    task_id = _task_id.get()
    cycle_number = _cycle_number.get()
    run_id = _run_id.get()
    if task_id is not None:
        event_dict["task_id"] = task_id
    if cycle_number is not None:
        event_dict["cycle"] = cycle_number
    if run_id is not None:
        event_dict["run_id"] = run_id
    return event_dict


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
            _add_context,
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


def set_task_context(task_id: str | None = None, cycle: int | None = None, run_id: str | None = None) -> None:
    """Set context variables for structured logging."""
    if task_id is not None:
        _task_id.set(task_id)
    if cycle is not None:
        _cycle_number.set(cycle)
    if run_id is not None:
        _run_id.set(run_id)


def clear_task_context() -> None:
    """Clear all context variables."""
    _task_id.set(None)
    _cycle_number.set(None)
    _run_id.set(None)


class TaskContext:
    """Context manager for setting task logging context."""

    def __init__(self, task_id: str | None = None, cycle: int | None = None, run_id: str | None = None) -> None:
        self.task_id = task_id
        self.cycle = cycle
        self.run_id = run_id
        self._tokens: list[contextvars.Token] = []

    def __enter__(self) -> None:
        if self.task_id is not None:
            self._tokens.append(_task_id.set(self.task_id))
        if self.cycle is not None:
            self._tokens.append(_cycle_number.set(self.cycle))
        if self.run_id is not None:
            self._tokens.append(_run_id.set(self.run_id))

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        for token in reversed(self._tokens):
            if token is not None:
                try:
                    if token.var is _task_id:
                        _task_id.reset(token)
                    elif token.var is _cycle_number:
                        _cycle_number.reset(token)
                    elif token.var is _run_id:
                        _run_id.reset(token)
                except (ValueError, LookupError):
                    pass
