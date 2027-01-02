"""Tests for the durable append-only JSONL event log.

Everything here runs offline: the log is a plain file and the orchestrator test
uses fakes for the planner, tester and worker instead of an LLM.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from fastapi.testclient import TestClient

from furrow.agents.planner import Plan
from furrow.agents.tester import TestResult
from furrow.agents.worker import WorkerResult
from furrow.cli.main import main
from furrow.config import Settings, TaskModel
from furrow.core.eventlog import EventLog
from furrow.core.events import Event, EventBus, EventType
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import StateStore
from furrow.web import server


class FakePlanner:
    """Planner stub that always returns a fixed one-task plan."""

    def __init__(self, tasks: list[TaskModel] | None = None) -> None:
        self.tasks = tasks or [TaskModel(id="t1", description="do t1")]
        self.calls = 0

    async def plan(self, goal: str, context: str = "") -> Plan:
        self.calls += 1
        return Plan(
            tasks=[
                TaskModel(
                    id=task.id,
                    description=task.description,
                    dependencies=list(task.dependencies),
                )
                for task in self.tasks
            ],
            rationale="r",
        )


class FakeTester:
    """Tester stub that reports a fixed verdict."""

    def __init__(self, passed: bool = True) -> None:
        self.passed = passed

    async def run(self, goal: str, tasks: list[TaskModel]) -> TestResult:
        return TestResult(passed=self.passed, summary="ok", failures=[], skipped=False)


class FakeWorker:
    """Worker stub that records nothing and always succeeds."""

    def __init__(
        self,
        task: TaskModel,
        client: Any = None,
        settings: Any = None,
        workspace: Any = None,
        goal: str = "",
        plugins: Any = (),
    ) -> None:
        self.task = task

    async def run(self) -> WorkerResult:
        return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(_env_file=None, workspace=tmp_path, max_cycles=1, **overrides)


def _write_events(path: Path, events: list[Event]) -> None:
    """Append *events* to *path* using a real EventLog and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    log = EventLog(path)
    try:
        for event in events:
            log.record(event)
    finally:
        log.close()


def test_eventlog_roundtrip_and_read_limit(tmp_path: Path) -> None:
    """Events are appended one compact JSON object per line and read back."""
    path = tmp_path / "events.jsonl"
    log = EventLog(path)

    first = Event(type=EventType.CYCLE_STARTED, message="start", data={"n": 1})
    second = Event(type=EventType.TASK_STARTED, message="second", data={"n": 2})
    third = Event(type=EventType.STATE_SAVED, message="third")

    log.record(first)
    log.record(second)
    log.record(third)

    assert [event.message for event in log.read()] == ["start", "second", "third"]
    assert [event.type for event in log.read()] == [
        EventType.CYCLE_STARTED,
        EventType.TASK_STARTED,
        EventType.STATE_SAVED,
    ]
    assert log.read(2)[0].data == {"n": 2}
    assert log.count() == 3

    raw_lines = path.read_text(encoding="utf-8").splitlines()
    assert len(raw_lines) == 3
    for line in raw_lines:
        assert json.loads(line)
        assert ": " not in line  # compact separators

    parsed = [json.loads(line) for line in raw_lines]
    assert parsed[0]["data"] == {"n": 1}
    for event in log.read():
        datetime.fromisoformat(event.timestamp)

    log.close()
    assert log.read() == log.read()


def test_eventlog_skips_malformed_and_partial_lines(tmp_path: Path) -> None:
    """Invalid lines are skipped; a valid event after a partial line still reads."""
    path = tmp_path / "events.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "cycle_started",
                "message": "ok",
                "data": {},
                "timestamp": "2026-01-01T00:00:00+00:00",
            }
        )
        + "\n"
        + "not json\n"
        + "[1, 2, 3]\n"
        + json.dumps({"type": "bogus", "message": "unknown"})
        + "\n"
        + '{"type": "test_finished", "message": "par',
        encoding="utf-8",
    )

    log = EventLog(path)
    log.record(Event(type=EventType.LOG, message="after"))

    events = log.read()
    assert [event.message for event in events] == ["ok", "after"]
    assert log.count() == 2
    log.close()


def test_eventlog_trim_keeps_newest_lines(tmp_path: Path) -> None:
    """Appends past max_bytes trim the file to the newest keep_lines lines."""
    path = tmp_path / "events.jsonl"
    # A small limit keeps the final append past max_bytes so the trim is
    # observable on the last write rather than depending on cycle alignment.
    log = EventLog(path, max_bytes=300, keep_lines=3)

    for index in range(50):
        log.record(Event(type=EventType.LOG, message=f"m{index}"))

    events = log.read()
    assert len(events) == 3
    assert [event.message for event in events] == ["m47", "m48", "m49"]
    assert path.stat().st_size < 300

    log.close()


def test_eventlog_write_failure_disables_logging(tmp_path: Path) -> None:
    """A log that cannot be opened disables itself instead of raising."""
    blocked = tmp_path / "blocked"
    blocked.mkdir()

    log = EventLog(blocked)
    log.record(Event(type=EventType.LOG, message="first"))  # must not raise
    assert log.enabled is False
    assert log.last_error

    log.record(Event(type=EventType.LOG, message="second"))
    assert log.enabled is False
    assert list(blocked.iterdir()) == []


def test_eventlog_missing_file_is_lazy(tmp_path: Path) -> None:
    """Constructing a log never creates the file; the first record does."""
    path = tmp_path / "missing" / "events.jsonl"

    log = EventLog(path)
    assert path.exists() is False
    assert log.read() == []
    assert log.count() == 0

    log.record(Event(type=EventType.LOG, message="first"))
    assert path.exists()
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["message"] == "first"
    log.close()


def test_eventlog_close_is_idempotent_and_context_manager(tmp_path: Path) -> None:
    """close() is idempotent and the context manager writes and closes."""
    path = tmp_path / "events.jsonl"

    log = EventLog(path)
    log.record(Event(type=EventType.LOG, message="one"))
    log.close()
    log.close()
    assert log.read()[0].message == "one"

    with EventLog(path) as context:
        context.record(Event(type=EventType.LOG, message="two"))
    assert [event.message for event in context.read()] == ["one", "two"]
    assert context.enabled


def test_eventbus_sink_receives_events_and_raising_sink_is_isolated(tmp_path: Path) -> None:
    """The bus sink sees every event; a broken sink never blocks subscribers."""
    path = tmp_path / "events.jsonl"
    log = EventLog(path)
    bus = EventBus(sink=log.record)
    queue = bus.subscribe()

    bus.emit(Event(type=EventType.CYCLE_STARTED, message="a"))
    bus.emit(Event(type=EventType.LOG, message="b"))
    assert [event.message for event in log.read()] == ["a", "b"]
    assert queue.qsize() == 2

    log.close()

    def exploding_sink(event: Event) -> None:
        raise RuntimeError("sink boom")

    bus2 = EventBus(sink=exploding_sink)
    queue2 = bus2.subscribe()
    bus2.emit(Event(type=EventType.LOG, message="ok"))
    assert queue2.get_nowait().message == "ok"


@pytest.mark.asyncio
async def test_orchestrator_writes_and_closes_event_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run with event_log persists lifecycle events and closes the log."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = _make_settings(tmp_path)
    store = StateStore(tmp_path / ".furrow" / "state.json")
    log_path = tmp_path / ".furrow" / "events.jsonl"

    orchestrator = Orchestrator(
        goal="g",
        settings=settings,
        state_store=store,
        event_log=log_path,
    )
    orchestrator.planner = FakePlanner()
    orchestrator.tester = FakeTester(passed=True)

    result = await orchestrator.run()

    assert result.passed is True
    assert orchestrator._event_log is not None
    assert orchestrator._event_log._file is None  # closed by run()

    events = EventLog(log_path).read()
    assert events, "expected events in the log"
    assert events[0].type == EventType.CYCLE_STARTED
    types = [event.type for event in events]
    assert EventType.TASK_STARTED in types
    assert EventType.TEST_FINISHED in types
    assert EventType.STATE_SAVED in types


@pytest.mark.asyncio
async def test_orchestrator_does_not_create_log_without_event_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without event_log a run leaves no events.jsonl behind."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = _make_settings(tmp_path)
    store = StateStore(tmp_path / ".furrow" / "state.json")

    orchestrator = Orchestrator(goal="g", settings=settings, state_store=store)
    orchestrator.planner = FakePlanner()
    orchestrator.tester = FakeTester(passed=True)

    await orchestrator.run()

    assert not (tmp_path / ".furrow" / "events.jsonl").exists()


def test_cli_log_text_newest_first_and_limit(tmp_path: Path) -> None:
    """`furrow log` prints newest-first and honours --limit."""
    _write_events(
        tmp_path / ".furrow" / "events.jsonl",
        [
            Event(type=EventType.LOG, message="msg0", data={"i": 0}),
            Event(type=EventType.LOG, message="msg1", data={"i": 1}),
            Event(type=EventType.LOG, message="msg2", data={"i": 2}),
        ],
    )

    result = CliRunner().invoke(main, ["log", "--workspace", str(tmp_path)])
    assert result.exit_code == 0
    assert "(showing all 3)" in result.output
    assert result.output.index("msg2") < result.output.index("msg1")
    assert result.output.index("msg1") < result.output.index("msg0")

    limited = CliRunner().invoke(main, ["log", "--workspace", str(tmp_path), "--limit", "2"])
    assert limited.exit_code == 0
    assert "(showing newest 2 of 3)" in limited.output
    assert "msg2" in limited.output
    assert "msg0" not in limited.output


def test_cli_log_json_shape(tmp_path: Path) -> None:
    """`furrow log --json` prints one object with newest-first events."""
    _write_events(
        tmp_path / ".furrow" / "events.jsonl",
        [
            Event(type=EventType.LOG, message="msg0"),
            Event(type=EventType.LOG, message="msg1"),
            Event(type=EventType.LOG, message="msg2"),
        ],
    )

    result = CliRunner().invoke(main, ["log", "--workspace", str(tmp_path), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["exists"] is True
    assert payload["count"] == 3
    assert payload["log"].endswith(".furrow/events.jsonl")
    assert [event["message"] for event in payload["events"]] == ["msg2", "msg1", "msg0"]


def test_cli_log_missing_file_does_not_create_it(tmp_path: Path) -> None:
    """Read-only `furrow log` reports a missing log without creating one."""
    log_path = tmp_path / ".furrow" / "events.jsonl"

    result = CliRunner().invoke(main, ["log", "--workspace", str(tmp_path)])
    assert result.exit_code == 0
    assert "No furrow run log found" in result.output
    assert not log_path.exists()

    result = CliRunner().invoke(main, ["log", "--workspace", str(tmp_path), "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["exists"] is False
    assert payload["count"] == 0
    assert payload["events"] == []
    assert not log_path.exists()


def test_web_api_log_newest_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """GET /api/log returns the newest events first with a correct count."""
    monkeypatch.setattr(
        server,
        "settings",
        server.settings.model_copy(update={"workspace": tmp_path}),
    )
    _write_events(
        tmp_path / ".furrow" / "events.jsonl",
        [
            Event(type=EventType.LOG, message="web0"),
            Event(type=EventType.LOG, message="web1"),
            Event(type=EventType.LOG, message="web2"),
        ],
    )

    with TestClient(server.app) as client:
        response = client.get("/api/log?limit=2")

    assert response.status_code == 200
    body = response.json()
    assert body["exists"] is True
    assert body["count"] == 3
    assert [event["message"] for event in body["events"]] == ["web2", "web1"]


def test_web_api_log_missing_file_does_not_create_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GET /api/log with no log reports exists=false and creates nothing."""
    monkeypatch.setattr(
        server,
        "settings",
        server.settings.model_copy(update={"workspace": tmp_path}),
    )
    log_path = tmp_path / ".furrow" / "events.jsonl"

    with TestClient(server.app) as client:
        body = client.get("/api/log").json()

    assert body["exists"] is False
    assert body["count"] == 0
    assert body["events"] == []
    assert not log_path.exists()