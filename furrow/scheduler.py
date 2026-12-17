"""Cron-based scheduler for recurring Furrow runs.

Parses standard 5-field cron expressions (minute hour day month day_of_week)
and interval specifications (every N seconds), calculates the next run time,
and executes Furrow orchestrator runs on the schedule until cancelled.

The scheduler is deliberately dependency-free: cron expressions are parsed with
the standard library only, so no new runtime dependency is introduced.
"""

from __future__ import annotations

import asyncio
import re
from datetime import datetime, timezone, timedelta
from typing import Optional

from furrow.cli.main import _execute, _run_settings
from furrow.config import RunResult, Settings


#: A 5-field cron expression: minute hour day-of-month month day-of-week
_CRON_RE = re.compile(r"^(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)$")


def _parse_cron_field(field: str, min_value: int, max_value: int) -> set[int]:
    """Parse a single cron field into a set of allowed integer values.

    Supports ``*``, ``*/N``, ``N-M``, ``N,M,O`` and plain ``N``.
    Raises :class:`ValueError` for out-of-range or unparseable values.
    """
    values: set[int] = set()
    for part in field.split(","):
        part = part.strip()
        if not part:
            continue
        if part == "*":
            values.update(range(min_value, max_value + 1))
            continue
        step = 1
        if "/" in part:
            range_part, step_part = part.split("/", 1)
            step = int(step_part)
            if step < 1:
                raise ValueError(f"Cron step must be >= 1: {part!r}")
        else:
            range_part = part
        if range_part == "*":
            start, end = min_value, max_value
        elif "-" in range_part:
            lo, hi = range_part.split("-", 1)
            start, end = int(lo), int(hi)
        else:
            start = end = int(range_part)
        if start < min_value or end > max_value or start > end:
            raise ValueError(
                f"Cron field value out of range [{min_value},{max_value}]: {part!r}"
            )
        for v in range(start, end + 1, step):
            values.add(v)
    return values


def parse_cron(expression: str) -> tuple[set[int], set[int], set[int], set[int], set[int]]:
    """Parse a 5-field cron expression.

    Returns ``(minutes, hours, days, months, weekdays)`` where weekdays use
    cron convention (0 = Sunday, 1 = Monday, ..., 6 = Saturday).

    Raises :class:`ValueError` when the expression is malformed or contains
    out-of-range values.
    """
    match = _CRON_RE.match(expression.strip())
    if not match:
        raise ValueError(f"Invalid cron expression: {expression!r}")
    return (
        _parse_cron_field(match.group(1), 0, 59),      # minute
        _parse_cron_field(match.group(2), 0, 23),      # hour
        _parse_cron_field(match.group(3), 1, 31),      # day of month
        _parse_cron_field(match.group(4), 1, 12),      # month
        _parse_cron_field(match.group(5), 0, 6),       # day of week (0=Sunday)
    )


def _cron_weekday(python_weekday: int) -> int:
    """Convert Python's ``weekday()`` (Mon=0..Sun=6) to cron (Sun=0..Sat=6)."""
    return (python_weekday + 1) % 7


def next_run_time(
    expression: str,
    after: Optional[datetime] = None,
) -> datetime:
    """Return the next datetime at which *expression* fires, strictly after *after*.

    When both day-of-month and day-of-week are restricted (not ``*``), the job
    fires when *either* condition matches (traditional cron OR semantics).

    Raises :class:`ValueError` when no future run time exists within 4 years.
    """
    if after is None:
        after = datetime.now(timezone.utc)
    minutes, hours, days, months, weekdays = parse_cron(expression)
    day_restricted = days != set(range(1, 32))
    week_restricted = weekdays != set(range(0, 7))

    candidate = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
    limit = after.replace(year=after.year + 4)
    while candidate <= limit:
        if (
            candidate.month in months
            and candidate.hour in hours
            and candidate.minute in minutes
        ):
            dom_match = candidate.day in days
            dow_match = _cron_weekday(candidate.weekday()) in weekdays
            if day_restricted and week_restricted:
                if dom_match or dow_match:
                    return candidate
            else:
                if dom_match and dow_match:
                    return candidate
        candidate += timedelta(minutes=1)
    raise ValueError(
        f"Cron expression {expression!r} has no future run times within 4 years"
    )


class Scheduler:
    """Runs Furrow on a cron or interval schedule.

    The scheduler computes the next run time, sleeps until then, executes a
    Furrow orchestrator run in a worker thread (so the event loop is not
    blocked), and repeats until cancelled.
    """

    def __init__(
        self,
        goal: str,
        *,
        cron: Optional[str] = None,
        every: Optional[float] = None,
        max_cycles: Optional[int] = None,
        workspace: Optional[str] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        if cron is None and every is None:
            raise ValueError("either --cron or --every must be provided")
        if cron is not None and every is not None:
            raise ValueError("provide only one of --cron or --every")
        self.goal = goal
        self.cron = cron
        self.every = every
        self.max_cycles = max_cycles
        self.workspace = workspace
        self.settings = settings
        self._last_result: Optional[RunResult] = None
        self._run_count = 0

    @property
    def last_result(self) -> Optional[RunResult]:
        """Result of the most recent scheduled run, or None if none has run."""
        return self._last_result

    @property
    def run_count(self) -> int:
        """Number of scheduled runs that have been executed."""
        return self._run_count

    def _next_interval_seconds(self, now: datetime) -> float:
        """Seconds until the next scheduled run."""
        if self.cron is not None:
            next_time = next_run_time(self.cron, after=now)
            return max(0.0, (next_time - now).total_seconds())
        # every: align to the interval boundary so runs land on clean intervals
        return float(self.every)

    async def _run_once(self) -> None:
        """Execute a single Furrow run in a worker thread."""
        run_settings = _run_settings(
            max_cycles=self.max_cycles,
            workspace=self.workspace if self.workspace is not None else None,
        )
        self._run_count += 1
        try:
            result = await asyncio.to_thread(
                _execute,
                self.goal,
                run_settings,
                False,  # resume
            )
        except Exception as exc:  # a scheduled run must never crash the scheduler
            from furrow.logging import get_logger

            logger = get_logger(__name__)
            logger.error("Scheduled Furrow run %d failed: %s", self._run_count, exc)
            return
        self._last_result = result

    async def run_forever(self) -> None:
        """Run the scheduler loop until cancelled.

        On cancellation, the loop exits cleanly without raising
        ``asyncio.CancelledError``.
        """
        while True:
            now = datetime.now(timezone.utc)
            wait_seconds = self._next_interval_seconds(now)
            if wait_seconds > 0:
                try:
                    await asyncio.sleep(wait_seconds)
                except asyncio.CancelledError:
                    return
            try:
                await self._run_once()
            except asyncio.CancelledError:
                return