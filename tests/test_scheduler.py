"""Tests for the Furrow cron-based scheduler.

Tests run offline with no API keys and no real orchestrator execution.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone, timedelta

import pytest

from furrow.scheduler import (
    Scheduler,
    _cron_weekday,
    _parse_cron_field,
    next_run_time,
    parse_cron,
)


# ---------------------------------------------------------------------------
# _parse_cron_field
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "field,min_value,max_value,expected",
    [
        ("*", 0, 59, set(range(0, 60))),
        ("0", 0, 59, {0}),
        ("30", 0, 59, {30}),
        ("0,30", 0, 59, {0, 30}),
        ("0-30", 0, 59, set(range(0, 31))),
        ("*/15", 0, 59, set(range(0, 60, 15))),
        ("1-30/5", 0, 59, set(range(1, 31, 5))),
        ("0,15,30,45", 0, 59, {0, 15, 30, 45}),
        ("1", 1, 31, {1}),
        ("* /2".replace(" ", ""), 0, 23, set(range(0, 24, 2))),
    ],
)
def test_parse_cron_field(field, min_value, max_value, expected):
    assert _parse_cron_field(field, min_value, max_value) == expected


def test_parse_cron_field_rejects_out_of_range():
    with pytest.raises(ValueError, match="out of range"):
        _parse_cron_field("70", 0, 59)


def test_parse_cron_field_rejects_bad_step():
    with pytest.raises(ValueError, match="step must be >= 1"):
        _parse_cron_field("*/0", 0, 59)


# ---------------------------------------------------------------------------
# parse_cron
# ---------------------------------------------------------------------------

def test_parse_cron_basic():
    minutes, hours, days, months, weekdays = parse_cron("0 2 * * *")
    assert minutes == {0}
    assert hours == {2}
    assert days == set(range(1, 32))
    assert months == set(range(1, 13))
    assert weekdays == set(range(0, 7))


def test_parse_cron_all_fields():
    minutes, hours, days, months, weekdays = parse_cron("30 4 1 6 0")
    assert minutes == {30}
    assert hours == {4}
    assert days == {1}
    assert months == {6}
    assert weekdays == {0}  # Sunday


def test_parse_cron_invalid():
    with pytest.raises(ValueError, match="Invalid cron expression"):
        parse_cron("0 2 * *")  # only 4 fields


def test_parse_cron_invalid_field():
    with pytest.raises(ValueError, match="out of range"):
        parse_cron("70 2 * * *")


# ---------------------------------------------------------------------------
# _cron_weekday
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "python_weekday,expected_cron",
    [
        (0, 1),  # Monday -> cron 1
        (1, 2),  # Tuesday -> cron 2
        (2, 3),  # Wednesday -> cron 3
        (3, 4),  # Thursday -> cron 4
        (4, 5),  # Friday -> cron 5
        (5, 6),  # Saturday -> cron 6
        (6, 0),  # Sunday -> cron 0
    ],
)
def test_cron_weekday_mapping(python_weekday, expected_cron):
    assert _cron_weekday(python_weekday) == expected_cron


# ---------------------------------------------------------------------------
# next_run_time
# ---------------------------------------------------------------------------

def test_next_run_time_minute_field():
    after = datetime(2026, 12, 17, 4, 30, 0, tzinfo=timezone.utc)
    # "*/15 * * * *" fires at :00, :15, :30, :45. After 04:30 -> 04:45.
    result = next_run_time("*/15 * * * *", after=after)
    assert result == datetime(2026, 12, 17, 4, 45, 0, tzinfo=timezone.utc)


def test_next_run_time_hour_field():
    after = datetime(2026, 12, 17, 4, 0, 0, tzinfo=timezone.utc)
    # "0 2 * * *" fires at 02:00 daily. After 04:00 today -> 02:00 tomorrow.
    result = next_run_time("0 2 * * *", after=after)
    assert result == datetime(2026, 12, 18, 2, 0, 0, tzinfo=timezone.utc)


def test_next_run_time_day_of_month():
    after = datetime(2026, 12, 15, 0, 0, 0, tzinfo=timezone.utc)
    # "0 0 1 * *" fires on the 1st of each month. After Dec 15 -> Jan 1.
    result = next_run_time("0 0 1 * *", after=after)
    assert result == datetime(2027, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


def test_next_run_time_month_field():
    after = datetime(2026, 6, 15, 0, 0, 0, tzinfo=timezone.utc)
    # "0 0 1 1 *" fires on Jan 1. After Jun 15 2026 -> Jan 1 2027.
    result = next_run_time("0 0 1 1 *", after=after)
    assert result == datetime(2027, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


def test_next_run_time_day_of_week():
    after = datetime(2026, 12, 17, 0, 0, 0, tzinfo=timezone.utc)  # Thursday
    # "0 0 * * 0" fires on Sundays (cron 0 = Sunday). Next Sunday after Dec 17.
    result = next_run_time("0 0 * * 0", after=after)
    # Dec 17 2026 is Thursday; next Sunday is Dec 20
    assert result == datetime(2026, 12, 20, 0, 0, 0, tzinfo=timezone.utc)


def test_next_run_time_day_or_week_semantics():
    # When both day-of-month and day-of-week are restricted, either can match.
    after = datetime(2026, 12, 17, 0, 0, 0, tzinfo=timezone.utc)  # Thursday
    # "0 0 20 * 0" fires on the 20th OR on Sundays.
    # Dec 18 is Friday, Dec 19 is Saturday, Dec 20 is Sunday -> both match
    result = next_run_time("0 0 20 * 0", after=after)
    assert result == datetime(2026, 12, 20, 0, 0, 0, tzinfo=timezone.utc)


def test_next_run_time_strictly_after():
    after = datetime(2026, 12, 17, 4, 0, 0, tzinfo=timezone.utc)
    # "0 4 * * *" fires at 04:00. Since `after` is exactly 04:00, the next
    # fire is 04:00 the next day (strictly after).
    result = next_run_time("0 4 * * *", after=after)
    assert result == datetime(2026, 12, 18, 4, 0, 0, tzinfo=timezone.utc)


def test_next_run_time_no_future_within_four_years():
    # A cron expression that never fires again (e.g., Feb 30 doesn't exist).
    # Actually Feb 30 never exists so "0 0 30 2 *" never fires.
    with pytest.raises(ValueError, match="no future run times"):
        next_run_time("0 0 30 2 *", after=datetime(2026, 1, 1, tzinfo=timezone.utc))


# ---------------------------------------------------------------------------
# Scheduler construction
# ---------------------------------------------------------------------------

def test_scheduler_requires_cron_or_every():
    with pytest.raises(ValueError, match="either --cron or --every"):
        Scheduler(goal="test")


def test_scheduler_rejects_both_cron_and_every():
    with pytest.raises(ValueError, match="only one of"):
        Scheduler(goal="test", cron="0 2 * * *", every=3600.0)


def test_scheduler_with_cron():
    s = Scheduler(goal="test", cron="0 2 * * *")
    assert s.goal == "test"
    assert s.cron == "0 2 * * *"
    assert s.every is None
    assert s.run_count == 0
    assert s.last_result is None


def test_scheduler_with_every():
    s = Scheduler(goal="test", every=3600.0)
    assert s.goal == "test"
    assert s.cron is None
    assert s.every == 3600.0


def test_scheduler_with_max_cycles_and_workspace():
    s = Scheduler(
        goal="test",
        cron="0 2 * * *",
        max_cycles=5,
        workspace="/tmp/ws",
    )
    assert s.max_cycles == 5
    assert s.workspace == "/tmp/ws"


# ---------------------------------------------------------------------------
# Scheduler interval calculation
# ---------------------------------------------------------------------------

def test_next_interval_seconds_cron():
    s = Scheduler(goal="test", cron="0 2 * * *")
    after = datetime(2026, 12, 17, 4, 0, 0, tzinfo=timezone.utc)
    wait = s._next_interval_seconds(after)
    # Next run is 2026-12-18 02:00 UTC. From 2026-12-17 04:00 = 22 hours = 79200s
    expected = (datetime(2026, 12, 18, 2, 0, 0, tzinfo=timezone.utc) - after).total_seconds()
    assert wait == expected


def test_next_interval_seconds_every():
    s = Scheduler(goal="test", every=300.0)
    after = datetime(2026, 12, 17, 4, 0, 0, tzinfo=timezone.utc)
    assert s._next_interval_seconds(after) == 300.0


# ---------------------------------------------------------------------------
# Scheduler run_once (mocked execution)
# ---------------------------------------------------------------------------

class FakeRunResult:
    pass


@pytest.mark.asyncio
async def test_scheduler_run_once_updates_state(monkeypatch):
    from furrow.cli.main import _execute

    calls = []

    async def fake_to_thread(func, *args, **kwargs):
        calls.append((func, args, kwargs))
        from furrow.config import RunResult
        return RunResult(passed=True, cycles=1, summary="done")

    monkeypatch.setattr(asyncio, "to_thread", fake_to_thread)

    s = Scheduler(goal="test goal", cron="0 2 * * *", workspace="/tmp/ws")
    await s._run_once()

    assert s.run_count == 1
    assert s.last_result is not None
    assert s.last_result.passed is True
    assert len(calls) == 1
    # _execute was called with (goal, run_settings, resume=False)
    assert calls[0][1][0] == "test goal"
    assert calls[0][1][2] is False


@pytest.mark.asyncio
async def test_scheduler_run_once_swallows_execution_error(monkeypatch):
    from furrow.logging import get_logger

    logged = []

    def fake_error(msg, *args):
        logged.append(msg % args if args else msg)

    monkeypatch.setattr(get_logger("furrow.scheduler"), "error", fake_error)

    async def fake_to_thread(func, *args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(asyncio, "to_thread", fake_to_thread)

    s = Scheduler(goal="test", cron="0 2 * * *")
    await s._run_once()

    assert s.run_count == 1
    assert s.last_result is None  # no result stored on failure
    assert any("boom" in str(m) for m in logged)


# ---------------------------------------------------------------------------
# Scheduler run_forever (mocked)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_scheduler_run_forever_exits_on_cancellation(monkeypatch):
    """run_forever returns cleanly on cancellation rather than propagating."""

    class FakeScheduler(Scheduler):
        async def _run_once(self):
            self._run_count += 1

    s = FakeScheduler(goal="test", cron="* * * * *")
    # Cancel immediately: the sleep should be interrupted and the loop exits.
    task = asyncio.create_task(s.run_forever())
    await asyncio.sleep(0)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pytest.fail("run_forever should swallow cancellation, not re-raise")


@pytest.mark.asyncio
async def test_scheduler_run_forever_runs_once_then_cancels(monkeypatch):
    run_count = {"n": 0}

    class FakeScheduler(Scheduler):
        async def _run_once(self):
            run_count["n"] += 1
            if run_count["n"] >= 1:
                raise asyncio.CancelledError()

    s = FakeScheduler(goal="test", every=0.01)
    task = asyncio.create_task(s.run_forever())
    try:
        await task
    except asyncio.CancelledError:
        pytest.fail("run_forever should not propagate CancelledError")
    assert run_count["n"] == 1