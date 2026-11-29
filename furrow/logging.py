"""Logging configuration for Furrow.

Configures structlog to wrap stdlib logging when available, with a defensive
fallback to stdlib logging if structlog is missing.
"""

from __future__ import annotations

import logging
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator
from threading import Lock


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


@dataclass
class MetricsCollector:
    """Thread-safe metrics collector for structured observability."""
    
    _counters: dict[str, int] = field(default_factory=dict)
    _gauges: dict[str, float] = field(default_factory=dict)
    _histograms: dict[str, list[float]] = field(default_factory=dict)
    _lock: Lock = field(default_factory=Lock)
    
    def increment(self, name: str, value: int = 1, tags: dict[str, str] | None = None) -> None:
        """Increment a counter."""
        key = self._make_key(name, tags)
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + value
    
    def gauge(self, name: str, value: float, tags: dict[str, str] | None = None) -> None:
        """Set a gauge value."""
        key = self._make_key(name, tags)
        with self._lock:
            self._gauges[key] = value
    
    def histogram(self, name: str, value: float, tags: dict[str, str] | None = None) -> None:
        """Record a histogram value."""
        key = self._make_key(name, tags)
        with self._lock:
            if key not in self._histograms:
                self._histograms[key] = []
            self._histograms[key].append(value)
    
    def _make_key(self, name: str, tags: dict[str, str] | None) -> str:
        if not tags:
            return name
        tag_str = ",".join(f"{k}={v}" for k, v in sorted(tags.items()))
        return f"{name}{{{tag_str}}}"
    
    def snapshot(self) -> dict[str, Any]:
        """Get a snapshot of all metrics."""
        with self._lock:
            histograms = {}
            for key, values in self._histograms.items():
                if values:
                    sorted_vals = sorted(values)
                    histograms[key] = {
                        "count": len(values),
                        "sum": sum(values),
                        "min": sorted_vals[0],
                        "max": sorted_vals[-1],
                        "mean": sum(values) / len(values),
                        "p50": sorted_vals[len(values) // 2],
                        "p95": sorted_vals[int(len(values) * 0.95)] if len(values) > 1 else sorted_vals[0],
                        "p99": sorted_vals[int(len(values) * 0.99)] if len(values) > 1 else sorted_vals[0],
                    }
            return {
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "histograms": histograms,
            }
    
    def reset(self) -> None:
        """Reset all metrics."""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()


# Global metrics collector instance
metrics = MetricsCollector()


@contextmanager
def measure_duration(name: str, tags: dict[str, str] | None = None) -> Generator[None, None, None]:
    """Context manager to measure and record duration of an operation."""
    start = time.perf_counter()
    try:
        yield
    finally:
        duration = time.perf_counter() - start
        metrics.histogram(f"{name}.duration_seconds", duration, tags)
        metrics.increment(f"{name}.calls", 1, tags)


@contextmanager
def trace_operation(name: str, logger: Any, tags: dict[str, str] | None = None) -> Generator[None, None, None]:
    """Context manager for tracing an operation with structured logging."""
    start = time.perf_counter()
    log_tags = {"operation": name}
    if tags:
        log_tags.update(tags)
    logger.info("operation_started", **log_tags)
    try:
        yield
        duration = time.perf_counter() - start
        logger.info("operation_completed", duration_seconds=duration, **log_tags)
        metrics.histogram(f"{name}.duration_seconds", duration, tags)
        metrics.increment(f"{name}.success", 1, tags)
    except Exception as exc:
        duration = time.perf_counter() - start
        logger.error("operation_failed", duration_seconds=duration, error=str(exc), exc_info=True, **log_tags)
        metrics.increment(f"{name}.failure", 1, tags)
        raise


def log_llm_call(
    logger: Any,
    provider: str,
    model: str,
    operation: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
    duration_seconds: float,
    success: bool,
    error: str | None = None,
) -> None:
    """Log an LLM API call with structured fields."""
    logger.info(
        "llm_call",
        provider=provider,
        model=model,
        operation=operation,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        cost_usd=cost_usd,
        duration_seconds=duration_seconds,
        success=success,
        error=error,
    )
    tags = {"provider": provider, "model": model, "operation": operation}
    metrics.increment("llm.calls", 1, tags)
    metrics.increment("llm.input_tokens", input_tokens, tags)
    metrics.increment("llm.output_tokens", output_tokens, tags)
    metrics.histogram("llm.cost_usd", cost_usd, tags)
    metrics.histogram("llm.duration_seconds", duration_seconds, tags)
    if not success:
        metrics.increment("llm.errors", 1, tags)


def log_tool_call(
    logger: Any,
    tool_name: str,
    duration_seconds: float,
    success: bool,
    error: str | None = None,
    **extra: Any,
) -> None:
    """Log a tool call with structured fields."""
    logger.info(
        "tool_call",
        tool=tool_name,
        duration_seconds=duration_seconds,
        success=success,
        error=error,
        **extra,
    )
    tags = {"tool": tool_name}
    metrics.increment("tool.calls", 1, tags)
    metrics.histogram("tool.duration_seconds", duration_seconds, tags)
    if not success:
        metrics.increment("tool.errors", 1, tags)


def log_task_event(
    logger: Any,
    task_id: str,
    event: str,
    status: str,
    cycle: int,
    **extra: Any,
) -> None:
    """Log a task lifecycle event."""
    logger.info(
        "task_event",
        task_id=task_id,
        event=event,
        status=status,
        cycle=cycle,
        **extra,
    )
    tags = {"event": event, "status": status}
    metrics.increment("task.events", 1, tags)


def log_cycle_event(
    logger: Any,
    cycle: int,
    event: str,
    tasks_planned: int = 0,
    tasks_completed: int = 0,
    tasks_failed: int = 0,
    tests_passed: bool | None = None,
    **extra: Any,
) -> None:
    """Log a cycle lifecycle event."""
    logger.info(
        "cycle_event",
        cycle=cycle,
        event=event,
        tasks_planned=tasks_planned,
        tasks_completed=tasks_completed,
        tasks_failed=tasks_failed,
        tests_passed=tests_passed,
        **extra,
    )
    tags = {"event": event}
    metrics.increment("cycle.events", 1, tags)
    if event == "started":
        metrics.gauge("cycle.current", cycle)


def get_metrics_snapshot() -> dict[str, Any]:
    """Get a snapshot of all collected metrics."""
    return metrics.snapshot()


def reset_metrics() -> None:
    """Reset all metrics."""
    metrics.reset()
