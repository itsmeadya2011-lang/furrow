"""Logging configuration for Furrow.

Configures structlog to wrap stdlib logging when available, with a defensive
fallback to stdlib logging if structlog is missing.

Adds correlation IDs (run_id, task_id, cycle_id) for request tracing.
"""

from __future__ import annotations

import contextvars
import logging
import sys
import uuid
from typing import Any


# Context variables for correlation IDs
run_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("run_id", default=None)
task_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("task_id", default=None)
cycle_id_var: contextvars.ContextVar[int | None] = contextvars.ContextVar("cycle_id", default=None)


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


def _add_correlation_ids(logger: Any, method_name: str, event_dict: dict[str, Any]) -> dict[str, Any]:
    """Add correlation IDs from contextvars to log entries."""
    run_id = run_id_var.get()
    if run_id is not None:
        event_dict["run_id"] = run_id
    task_id = task_id_var.get()
    if task_id is not None:
        event_dict["task_id"] = task_id
    cycle_id = cycle_id_var.get()
    if cycle_id is not None:
        event_dict["cycle_id"] = cycle_id
    return event_dict


def configure_logging(level: str = "INFO") -> None:
    """Configure structlog to wrap stdlib logging with correlation IDs."""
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
            _add_correlation_ids,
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


def new_run_id() -> str:
    """Generate a new run ID."""
    return str(uuid.uuid4())[:8]


def set_run_id(run_id: str | None) -> None:
    """Set the run ID in context."""
    run_id_var.set(run_id)


def get_run_id() -> str | None:
    """Get the current run ID from context."""
    return run_id_var.get()


def set_task_id(task_id: str | None) -> None:
    """Set the task ID in context."""
    task_id_var.set(task_id)


def get_task_id() -> str | None:
    """Get the current task ID from context."""
    return task_id_var.get()


def set_cycle_id(cycle_id: int | None) -> None:
    """Set the cycle ID in context."""
    cycle_id_var.set(cycle_id)


def get_cycle_id() -> int | None:
    """Get the current cycle ID from context."""
    return cycle_id_var.get()


class CorrelationContext:
    """Context manager for setting correlation IDs."""

    def __init__(
        self,
        run_id: str | None = None,
        task_id: str | None = None,
        cycle_id: int | None = None,
    ) -> None:
        self.run_id = run_id
        self.task_id = task_id
        self.cycle_id = cycle_id
        self._tokens: list[contextvars.Token[Any]] = []

    def __enter__(self) -> CorrelationContext:
        if self.run_id is not None:
            self._tokens.append(run_id_var.set(self.run_id))
        if self.task_id is not None:
            self._tokens.append(task_id_var.set(self.task_id))
        if self.cycle_id is not None:
            self._tokens.append(cycle_id_var.set(self.cycle_id))
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        for token in reversed(self._tokens):
            try:
                if token.var is run_id_var:
                    run_id_var.reset(token)
                elif token.var is task_id_var:
                    task_id_var.reset(token)
                elif token.var is cycle_id_var:
                    cycle_id_var.reset(token)
            except (ValueError, LookupError):
                pass