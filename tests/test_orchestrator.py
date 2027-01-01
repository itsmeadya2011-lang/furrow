from __future__ import annotations

import asyncio
import time
from typing import ClassVar

import pytest

from furrow.agents.planner import Plan
from furrow.agents.tester import TestResult
from furrow.agents.worker import WorkerResult
from furrow.config import RunResult, Settings, TaskModel, Usage
from furrow.core.events import EventType
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import RunState, StateStore


class FakeWorker:
    def __init__(
        self, task, client=None, settings=None, workspace=None, goal="", plugins=()
    ):
        self.task = task
        self._order = None

    async def run(self):
        return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])


class TrackingWorker(FakeWorker):
    instances: ClassVar[list[TrackingWorker]] = []
    block_t2 = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.calls = 0
        TrackingWorker.instances.append(self)

    async def run(self):
        self.calls += 1
        if TrackingWorker.block_t2 and self.task.id == "t2":
            await asyncio.Event().wait()
        return await super().run()


@pytest.mark.asyncio
async def test_cancel_persists_completed_work_for_resume(tmp_path, monkeypatch):
    """Cancelling mid-cycle persists finished work so a resume skips it."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", TrackingWorker)
    TrackingWorker.instances = []
    TrackingWorker.block_t2 = True
    settings = make_settings(tmp_path, max_cycles=3, max_parallel_tasks=2)
    store = StateStore(tmp_path / "state.json")
    tasks = [TaskModel(id="t1", description="one"), TaskModel(id="t2", description="two")]
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=tasks)
    orch.tester = FakeTester(passed=False)

    runner = asyncio.create_task(orch.run())
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        statuses = {t.id: t.status for t in orch.tasks}
        if statuses.get("t1") == "completed" and statuses.get("t2") == "running":
            break
        await asyncio.sleep(0.01)
    else:
        runner.cancel()
        pytest.fail("timed out waiting for t1 to finish and t2 to start")

    runner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await runner

    saved = store.load()
    assert saved is not None
    assert saved.cycles == 0
    saved_statuses = {t.id: t.status for t in saved.tasks}
    assert saved_statuses["t1"] == "completed"
    assert saved_statuses["t2"] == "running"

    # Resume must skip t1 and only run t2.
    TrackingWorker.block_t2 = False
    TrackingWorker.instances = []
    orch2 = Orchestrator(goal="g", settings=settings, state_store=store, resume=True)
    orch2.planner = FakePlanner(tasks=tasks)
    orch2.tester = FakeTester(passed=True)
    result = await orch2.run()
    assert result.passed is True
    calls = {w.task.id: w.calls for w in TrackingWorker.instances}
    assert calls.get("t1", 0) == 0
    assert calls.get("t2", 0) == 1


class FakePlanner:
    def __init__(self, tasks=None, raise_valueerror=False, raise_runtimeerror=False):
        self.tasks = (
            [TaskModel(id="t1", description="do t1")]
            if tasks is None
            else list(tasks)
        )
        self.raise_valueerror = raise_valueerror
        self.raise_runtimeerror = raise_runtimeerror
        self.calls = 0

    async def plan(self, goal, context=""):
        self.calls += 1
        if self.raise_valueerror:
            raise ValueError("boom")
        if self.raise_runtimeerror:
            raise RuntimeError("boom")
        return Plan(
            tasks=[
                TaskModel(id=t.id, description=t.description, dependencies=list(t.dependencies))
                for t in self.tasks
            ],
            rationale="r",
        )


class FakeTester:
    def __init__(self, passed=False, skipped=False):
        self.passed = passed
        self.skipped = skipped

    async def run(self, goal, tasks):
        return TestResult(passed=self.passed, summary="s", failures=["fail"],
                          skipped=self.skipped)


class BoomConsole:
    """A console whose print always fails, like a broken terminal."""

    def print(self, *args, **kwargs):
        raise RuntimeError("boom")


class RecordingConsole:
    """A console that records every message instead of printing it."""

    def __init__(self):
        self.messages = []

    def print(self, *args, **kwargs):
        self.messages.append(" ".join(self._plain(arg) for arg in args))

    @staticmethod
    def _plain(text):
        from rich.markup import render

        return "".join(str(part) for part in render(str(text)))


def make_settings(tmp_path, max_cycles=3, max_parallel_tasks=2, max_task_retries=1):
    return Settings(_env_file=None, workspace=tmp_path, max_cycles=max_cycles,
                    max_parallel_tasks=max_parallel_tasks,
                    max_task_retries=max_task_retries)


class FakeClient:
    """LLM client stub whose total usage grows as the run spends money."""

    def __init__(self, cost_usd: float = 0.0) -> None:
        self.total_usage = Usage(cost_usd=cost_usd)

    def spend(self, cost_usd: float) -> None:
        self.total_usage = Usage(
            input_tokens=self.total_usage.input_tokens + 10,
            output_tokens=self.total_usage.output_tokens + 10,
            calls=self.total_usage.calls + 1,
            cost_usd=round(self.total_usage.cost_usd + cost_usd, 6),
        )


class SpendingWorker:
    """Worker stub that records that it ran and adds a fixed cost per task."""

    cost_per_task: float = 0.4
    instances: ClassVar[list[SpendingWorker]] = []

    def __init__(
        self, task, client=None, settings=None, workspace=None, goal="", plugins=()
    ):
        self.task = task
        self.client = client
        SpendingWorker.instances.append(self)

    async def run(self):
        self.client.spend(SpendingWorker.cost_per_task)
        return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])


def _budget_settings(tmp_path, max_cost_usd: float, **kwargs):
    settings = make_settings(tmp_path, **kwargs)
    return settings.model_copy(update={"max_cost_usd": max_cost_usd})


@pytest.mark.asyncio
async def test_loops_three_cycles(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=3)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)
    result = await orch.run()
    assert result.cycles == 3


@pytest.mark.asyncio
async def test_original_goal_survives(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="ORIG", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)
    await orch.run()
    assert orch.original_goal == "ORIG"
    assert "fail" in orch.goal


@pytest.mark.asyncio
async def test_tasks_tracked(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    assert len(orch.tasks) == 1
    assert orch.tasks[0].status == "completed"


@pytest.mark.asyncio
async def test_history_task_summaries_include_id_description_and_status(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner([TaskModel(id="1", description="the thing")])
    orch.tester = FakeTester(passed=True)
    await orch.run()
    summaries = orch.history[-1].task_summaries
    assert summaries == ["1: the thing (completed)"]
    # A long description is clipped to one line but id and status are kept.
    class FW(FakeWorker):
        async def run(self):
            return WorkerResult(summary="nope", success=False, files_changed=[], error="boom")

    settings2 = make_settings(tmp_path / "ws2", max_cycles=1)
    store2 = StateStore(tmp_path / "ws2" / "state.json")
    orch2 = Orchestrator(goal="g", settings=settings2, state_store=store2)
    long_desc = "a very long description that exceeds sixty characters and should be clipped"
    orch2.planner = FakePlanner([TaskModel(id="2", description=long_desc)])
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    orch2.tester = FakeTester(passed=False)
    await orch2.run()
    long_summary = orch2.history[-1].task_summaries[0]
    assert long_summary.startswith("2: ")
    assert long_summary.endswith("(failed)")
    assert "…" in long_summary
    assert len(long_summary.split("\n")) == 1


@pytest.mark.asyncio
async def test_dependency_ordering(tmp_path, monkeypatch):
    order = []

    class OW(FakeWorker):
        async def run(self):
            order.append(self.task.id)
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", OW)
    t1 = TaskModel(id="1", description="one")
    t2 = TaskModel(id="2", description="two", dependencies=["1"])
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[t1, t2])
    orch.tester = FakeTester(passed=True)
    await orch.run()
    assert order.index("1") < order.index("2")


@pytest.mark.asyncio
async def test_failed_dep_blocked(tmp_path, monkeypatch):
    class FW(FakeWorker):
        async def run(self):
            if self.task.id == "1":
                self.task.status = "failed"
                return WorkerResult(summary="fail", success=False, files_changed=[])
            return WorkerResult(summary="ok", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    t1 = TaskModel(id="1", description="one")
    t2 = TaskModel(id="2", description="two", dependencies=["1"])
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[t1, t2])
    orch.tester = FakeTester(passed=True)
    await orch.run()
    t2o = next(t for t in orch.tasks if t.id == "2")
    assert t2o.status == "blocked"


@pytest.mark.asyncio
async def test_max_parallel(tmp_path, monkeypatch):
    maxc = {"v": 0}
    cur = {"v": 0}

    class SW(FakeWorker):
        async def run(self):
            cur["v"] += 1
            maxc["v"] = max(maxc["v"], cur["v"])
            await asyncio.sleep(0.05)
            cur["v"] -= 1
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", SW)
    tasks = [TaskModel(id=f"t{i}", description=f"d{i}") for i in range(4)]
    settings = make_settings(tmp_path, max_cycles=1, max_parallel_tasks=2)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=tasks)
    orch.tester = FakeTester(passed=True)
    await orch.run()
    assert maxc["v"] <= 2


@pytest.mark.asyncio
async def test_no_progress_guard(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=10)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)
    result = await orch.run()
    assert result.stopped_reason == "no progress"


@pytest.mark.asyncio
async def test_no_progress_guard_stops_at_cycle_three(tmp_path, monkeypatch):
    """Same plan every cycle, tester always fails, max_cycles=3.

    Cycle 1 sets the signature (counter stays 0); cycle 2 bumps it to 1;
    cycle 3 bumps it to 2 and trips the guard, so the run stops at exactly
    3 cycles with ``stopped_reason == "no progress"``.
    """
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=3)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)
    result = await orch.run()
    assert result.stopped_reason == "no progress"
    assert result.cycles == 3


@pytest.mark.asyncio
async def test_skipped_run_trips_no_progress_guard(tmp_path, monkeypatch):
    """A skipped run is a no-signal cycle and must stop instead of looping.

    A skipped run reports ``passed=True`` but gives the loop no verification
    signal, so without this guard an unlimited run could spin forever. The
    skipped branch of the no-progress guard was previously untested.
    """
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=0)  # unlimited
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True, skipped=True)
    result = await orch.run()
    assert result.stopped_reason == "no test runner detected"
    # The first cycle establishes the signature, the second increments the
    # counter, and the third trips the guard: the run terminates quickly.
    assert result.cycles == 3


@pytest.mark.asyncio
async def test_state_persistence(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    assert store.exists()
    st = store.load()
    assert st.original_goal == "g"
    assert st.cycles > 0


@pytest.mark.asyncio
async def test_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    orch2 = Orchestrator(goal="x", settings=settings, state_store=store, resume=True)
    assert orch2.cycles > 0
    assert orch2.original_goal == "g"


@pytest.mark.asyncio
async def test_events(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    await orch.run()
    types = []
    while not q.empty():
        types.append(q.get_nowait().type)
    assert EventType.CYCLE_STARTED in types
    assert EventType.TASK_STARTED in types
    assert EventType.TASK_FINISHED in types


@pytest.mark.asyncio
async def test_planner_valueerror(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(raise_valueerror=True)
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.stopped_reason.startswith("planner failed")


@pytest.mark.asyncio
async def test_console_output_does_not_break_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    monkeypatch.setattr(orch, "_console", lambda: BoomConsole())
    result = await orch.run()
    assert isinstance(result, RunResult)
    assert result.cycles == 1
    assert result.stopped_reason == "max_cycles reached"


@pytest.mark.asyncio
async def test_status_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    status = orch.status()
    assert set(status) >= {"goal", "original_goal", "cycles", "stopped_reason", "tasks"}
    assert status["original_goal"] == "g"
    assert status["cycles"] == 1
    assert status["stopped_reason"] == "max_cycles reached"
    assert isinstance(status["tasks"], list)
    assert status["tasks"]
    assert all(isinstance(task, dict) for task in status["tasks"])


@pytest.mark.asyncio
async def test_status_includes_tests_run_and_error_keys(tmp_path, monkeypatch):
    """A normal successful run exposes the new status keys."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    status = orch.status()
    assert "tests_run" in status
    assert "error" in status
    assert status["tests_run"] == 1
    assert status["error"] is None


@pytest.mark.asyncio
async def test_status_reports_error_and_tests_run_when_planner_raises(
    tmp_path, monkeypatch
):
    """A hard error (planner raises) is surfaced in status() along with tests_run."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(raise_valueerror=True)
    orch.tester = FakeTester(passed=True)
    await orch.run()
    status = orch.status()
    assert "tests_run" in status
    assert "error" in status
    assert status["tests_run"] == 0
    assert status["error"] is not None
    assert status["error"].startswith("planner failed")
    assert status["stopped_reason"] == status["error"]


@pytest.mark.asyncio
async def test_console_reports_progress(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    console = RecordingConsole()
    monkeypatch.setattr(orch, "_console", lambda: console)
    await orch.run()
    printed = "\n".join(console.messages)
    assert "Goal: g" in printed
    assert "═══ Cycle 1 ═══" in printed
    assert "Plan: r (1 task)" in printed
    assert "Task t1 completed" in printed
    assert "Tests passed: s" in printed
    assert "Stopped: max_cycles reached" in printed


@pytest.mark.asyncio
async def test_console_reports_failed_task(tmp_path, monkeypatch):
    class FW(FakeWorker):
        async def run(self):
            return WorkerResult(summary="nope", success=False, files_changed=[], error="boom")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)
    console = RecordingConsole()
    monkeypatch.setattr(orch, "_console", lambda: console)
    await orch.run()
    printed = "\n".join(console.messages)
    assert "Task t1 failed: boom" in printed
    assert "Tests failed: s" in printed


@pytest.mark.asyncio
async def test_quiet_suppresses_console_output(tmp_path, monkeypatch):
    """``quiet=True`` makes _say return early; the default still prints."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)

    # quiet=True: nothing is printed to the console.
    settings = make_settings(tmp_path / "quiet", max_cycles=1)
    store = StateStore(tmp_path / "quiet" / "state.json")
    quiet_orch = Orchestrator(goal="g", settings=settings, state_store=store, quiet=True)
    quiet_orch.planner = FakePlanner()
    quiet_orch.tester = FakeTester(passed=True)
    quiet_console = RecordingConsole()
    monkeypatch.setattr(quiet_orch, "_console", lambda: quiet_console)
    result = await quiet_orch.run()
    assert result.cycles == 1
    assert quiet_console.messages == []

    # default (quiet=False): console output still happens.
    settings2 = make_settings(tmp_path / "default", max_cycles=1)
    store2 = StateStore(tmp_path / "default" / "state.json")
    orch = Orchestrator(goal="g", settings=settings2, state_store=store2)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    console = RecordingConsole()
    monkeypatch.setattr(orch, "_console", lambda: console)
    await orch.run()
    printed = "\n".join(console.messages)
    assert "Goal: g" in printed
    assert "Stopped: max_cycles reached" in printed


def drain(queue):
    """Return every event queued in *queue*."""
    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


@pytest.mark.asyncio
async def test_task_that_raises_is_marked_failed(tmp_path, monkeypatch):
    class FW(FakeWorker):
        async def run(self):
            raise RuntimeError("boom")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    result = await orch.run()
    task = orch.tasks[0]
    assert task.status == "failed"
    assert task.error == "RuntimeError: boom"
    assert task.finished_at
    assert result.tasks_failed == 1
    events = drain(q)
    assert any(e.type == EventType.ERROR for e in events)
    assert any("RuntimeError: boom" in e.message for e in events if e.type == EventType.ERROR)


@pytest.mark.asyncio
async def test_task_that_raises_is_retried_until_budget_is_spent(tmp_path, monkeypatch):
    calls = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            raise RuntimeError("boom")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=2)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    task = orch.tasks[0]
    assert task.status == "failed"
    assert task.attempts == 3  # max_task_retries + 1 attempts
    assert len(calls) == 3
    assert result.tasks_failed == 1


@pytest.mark.asyncio
async def test_task_that_raises_without_retries_fails_immediately(tmp_path, monkeypatch):
    calls = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            raise RuntimeError("boom")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    task = orch.tasks[0]
    assert task.status == "failed"
    assert task.attempts == 1
    assert len(calls) == 1
    assert result.tasks_failed == 1


@pytest.mark.asyncio
async def test_dependency_of_raised_task_is_blocked(tmp_path, monkeypatch):
    class FW(FakeWorker):
        async def run(self):
            if self.task.id == "1":
                raise RuntimeError("boom")
            return WorkerResult(summary="ok", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    t1 = TaskModel(id="1", description="one")
    t2 = TaskModel(id="2", description="two", dependencies=["1"])
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[t1, t2])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    t1o = next(t for t in orch.tasks if t.id == "1")
    t2o = next(t for t in orch.tasks if t.id == "2")
    assert t1o.status == "failed"
    assert t2o.status == "blocked"
    assert result.tasks_failed == 1


@pytest.mark.asyncio
async def test_resume_restores_state_and_loads_it_once(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()

    loads = []
    original_load = store.load

    def counting_load():
        loads.append(1)
        return original_load()

    monkeypatch.setattr(store, "load", counting_load)
    orch2 = Orchestrator(goal="x", settings=settings, state_store=store, resume=True)
    assert len(loads) == 1  # the state file is read exactly once, in __init__
    assert orch2.cycles == 1
    assert orch2.original_goal == "g"
    assert orch2.goal == "g"
    assert [t.id for t in orch2.tasks] == ["t1"]
    assert len(orch2.history) == 1
    orch2.planner = FakePlanner()
    orch2.tester = FakeTester(passed=True)
    await orch2.run()
    assert len(loads) == 1  # run() must not load the state file again


@pytest.mark.asyncio
async def test_resume_without_state_file_logs_starting_fresh(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store, resume=True)
    q = orch.event_bus.subscribe()
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    events = drain(q)
    assert any(e.type == EventType.LOG and "starting fresh" in e.message for e in events)


@pytest.mark.asyncio
async def test_skipped_tests_do_not_amend_goal(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="ORIG", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True, skipped=True)
    result = await orch.run()
    assert orch.goal == orch.original_goal == "ORIG"
    assert orch._feedback == ""
    assert result.skipped is True
    assert result.passed is True


@pytest.mark.asyncio
async def test_worker_files_changed_recorded_on_task_and_result(tmp_path, monkeypatch):
    class FW(FakeWorker):
        async def run(self):
            return WorkerResult(
                summary="ok",
                success=True,
                files_changed=[
                    "furrow/core/orchestrator.py",
                    "furrow/config.py",
                    "furrow/core/orchestrator.py",
                ],
            )

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert orch.tasks[0].files_changed == ["furrow/config.py", "furrow/core/orchestrator.py"]
    assert result.files_changed == ["furrow/config.py", "furrow/core/orchestrator.py"]


@pytest.mark.asyncio
async def test_worker_files_changed_empty_when_none(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert orch.tasks[0].files_changed == []
    assert result.files_changed == []


@pytest.mark.asyncio
async def test_task_retries_union_files_changed(tmp_path, monkeypatch):
    """A task that fails then succeeds should union files from both attempts."""
    class RetryWorker:
        calls = 0

        def __init__(
            self, task, client=None, settings=None, workspace=None, goal="", plugins=()
        ):
            self.task = task

        async def run(self):
            RetryWorker.calls += 1
            if RetryWorker.calls == 1:
                # First attempt: fails but records a.py
                return WorkerResult(
                    summary="fail",
                    success=False,
                    files_changed=["a.py"],
                    error="boom",
                )
            # Second attempt: succeeds and records b.py
            return WorkerResult(
                summary="ok",
                success=True,
                files_changed=["b.py"],
            )

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", RetryWorker)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()

    task = orch.tasks[0]
    assert task.status == "completed"
    assert task.files_changed == ["a.py", "b.py"]
    assert result.files_changed == ["a.py", "b.py"]
    assert RetryWorker.calls == 2


@pytest.mark.asyncio
async def test_blocked_dep_counted_in_tasks_blocked(tmp_path, monkeypatch):
    class FW(FakeWorker):
        async def run(self):
            if self.task.id == "1":
                self.task.status = "failed"
                return WorkerResult(summary="fail", success=False, files_changed=[])
            return WorkerResult(summary="ok", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    t1 = TaskModel(id="1", description="one")
    t2 = TaskModel(id="2", description="two", dependencies=["1"])
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[t1, t2])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    t2o = next(t for t in orch.tasks if t.id == "2")
    assert t2o.status == "blocked"
    assert result.tasks_blocked > 0


@pytest.mark.asyncio
async def test_tests_run_zero_before_tests_and_ge_one_when_run(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    # Return empty plan so no tests are run
    orch.planner = FakePlanner(tasks=[])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.tests_run == 0

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings2 = make_settings(tmp_path / "ws2", max_cycles=1)
    store2 = StateStore(tmp_path / "ws2" / "state.json")
    orch2 = Orchestrator(goal="g", settings=settings2, state_store=store2)
    orch2.planner = FakePlanner()
    orch2.tester = FakeTester(passed=True)
    result2 = await orch2.run()
    assert result2.tests_run >= 1


@pytest.mark.asyncio
async def test_merge_plan_does_not_reset_failed_exhausted_task(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    task = orch.tasks[0]
    task.status = "failed"
    task.attempts = 1  # exhausted budget (max_task_retries == 0)
    plan = Plan(
        tasks=[TaskModel(id=task.id, description=task.description, dependencies=task.dependencies)],
        rationale="r",
    )
    orch._merge_plan(plan)
    assert plan.tasks[0].status == "failed"


@pytest.mark.asyncio
async def test_merge_plan_preserves_blocked_status(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.tasks = [TaskModel(id="t1", description="old", status="blocked")]
    plan = Plan(
        tasks=[TaskModel(id="t1", description="new", files=[], dependencies=[])],
        rationale="r",
    )
    orch._merge_plan(plan)
    assert orch.tasks[0].status == "blocked"


@pytest.mark.asyncio
async def test_merge_plan_retries_failed_with_attempts_left(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    task = orch.tasks[0]
    task.status = "failed"
    task.attempts = 1  # attempts <= max_task_retries -> should be retried
    plan = Plan(
        tasks=[TaskModel(id=task.id, description=task.description, dependencies=task.dependencies)],
        rationale="r",
    )
    orch._merge_plan(plan)
    assert plan.tasks[0].status == "pending"


@pytest.mark.asyncio
async def test_merge_plan_keeps_failed_when_unchanged_and_budget_exhausted(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    task = orch.tasks[0]
    task.status = "failed"
    task.attempts = 3
    task.retry_attempts = 2  # exhausted per-version budget (max_task_retries == 1)
    plan = Plan(
        tasks=[TaskModel(id=task.id, description=task.description, dependencies=task.dependencies)],
        rationale="r",
    )
    orch._merge_plan(plan)
    assert plan.tasks[0].status == "failed"


@pytest.mark.asyncio
async def test_merge_plan_legacy_failed_task_stays_failed_when_unchanged(tmp_path, monkeypatch):
    """Legacy state (retry_attempts == 0, attempts beyond budget) falls back
    to attempts, so an unchanged exhausted failed task stays failed."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    task = orch.tasks[0]
    task.status = "failed"
    task.attempts = 3
    task.retry_attempts = 0  # legacy state: field missing/not persisted
    plan = Plan(
        tasks=[TaskModel(id=task.id, description=task.description, dependencies=task.dependencies)],
        rationale="r",
    )
    orch._merge_plan(plan)
    assert plan.tasks[0].status == "failed"


@pytest.mark.asyncio
async def test_merge_plan_keeps_recorded_result_and_error_when_plan_is_none(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    task = orch.tasks[0]
    task.status = "completed"
    task.result = "did the thing"
    task.error = "old error"
    plan = Plan(
        tasks=[TaskModel(id=task.id, description=task.description, dependencies=task.dependencies)],
        rationale="r",
    )
    orch._merge_plan(plan)
    assert plan.tasks[0].result == "did the thing"
    assert plan.tasks[0].error == "old error"


@pytest.mark.asyncio
async def test_merge_plan_adopts_result_and_error_from_planned_task(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    task = orch.tasks[0]
    task.status = "completed"
    task.result = "old result"
    task.error = "old error"
    plan = Plan(
        tasks=[TaskModel(id=task.id, description=task.description, dependencies=task.dependencies,
                         result="new result", error="new error")],
        rationale="r",
    )
    orch._merge_plan(plan)
    assert plan.tasks[0].result == "new result"
    assert plan.tasks[0].error == "new error"


@pytest.mark.asyncio
async def test_resume_restores_no_progress_and_prev_sig(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    # simulate persisted values
    st = store.load()
    st.no_progress = 3
    st.prev_sig = "sig123"
    store.save(st)
    orch2 = Orchestrator(goal="x", settings=settings, state_store=store, resume=True)
    assert orch2._no_progress == 3
    assert orch2._prev_sig == "sig123"


@pytest.mark.asyncio
async def test_completed_task_is_not_executed_again_when_the_plan_is_unchanged(tmp_path, monkeypatch):  # noqa: E501
    calls = []

    class CW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", CW)
    settings = make_settings(tmp_path, max_cycles=2)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)
    q = orch.event_bus.subscribe()
    await orch.run()
    task = orch.tasks[0]
    assert len(calls) == 1
    assert task.status == "completed"
    assert task.attempts == 1
    events = drain(q)
    assert any(e.type == EventType.LOG and "already completed" in e.message for e in events)


@pytest.mark.asyncio
async def test_completed_task_is_executed_again_when_the_description_changed(tmp_path, monkeypatch):
    calls = []

    class CW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", CW)
    settings = make_settings(tmp_path, max_cycles=5)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner([TaskModel(id="t1", description="do t1")])
    orch.tester = FakeTester(passed=False)
    await orch.run()  # cycle 1

    # Now change the plan description for next cycle
    orch.planner = FakePlanner([TaskModel(id="t1", description="do t1 differently")])
    await orch.run()  # cycle 2
    assert len(calls) == 2
    assert orch.tasks[0].attempts == 2


@pytest.mark.asyncio
async def test_respecified_completed_task_gets_a_fresh_retry_budget(tmp_path, monkeypatch):
    """A re-scoped completed task must keep its full per-version retry budget.

    The cumulative ``attempts`` counter keeps growing across versions, but
    ``retry_attempts`` resets to 0 when the description changes, so a task with
    ``max_task_retries=1`` still gets its first attempt plus one retry on the
    new work instead of failing immediately after its first new attempt.
    """
    calls: list[str] = []

    class SequencePlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan(self, goal, context=""):
            self.calls += 1
            desc = "do t1" if self.calls == 1 else "do t1 again"
            return Plan(tasks=[TaskModel(id="t1", description=desc)], rationale="r")

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.description)
            if self.task.description == "do t1":
                return WorkerResult(summary="did t1", success=True, files_changed=[])
            return WorkerResult(summary="nope", success=False, files_changed=[], error="boom")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=2, max_task_retries=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = SequencePlanner()
    orch.tester = FakeTester(passed=False)
    result = await orch.run()
    assert result.cycles == 2
    task = orch.tasks[0]
    assert calls.count("do t1 again") == 2  # first attempt + one retry in cycle 2
    assert task.status == "failed"
    assert task.attempts == 3  # cumulative: 1 from cycle 1 + 2 from cycle 2


@pytest.mark.asyncio
async def test_respecified_failed_task_gets_a_fresh_retry_budget(tmp_path, monkeypatch):
    """A re-scoped failed task is new work: it runs again with a fresh
    per-version retry budget even though its cumulative attempts are exhausted."""
    calls: list[str] = []

    class SequencePlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan(self, goal, context=""):
            self.calls += 1
            desc = "do t1" if self.calls == 1 else "do t1 again"
            return Plan(tasks=[TaskModel(id="t1", description=desc)], rationale="r")

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.description)
            return WorkerResult(summary="nope", success=False, files_changed=[], error="boom")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=2, max_task_retries=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = SequencePlanner()
    orch.tester = FakeTester(passed=False)
    result = await orch.run()
    assert result.cycles == 2
    task = orch.tasks[0]
    assert calls.count("do t1 again") == 2  # attempt + one retry on the new work
    assert task.status == "failed"
    assert task.attempts == 4  # cumulative: 2 from cycle 1 + 2 from cycle 2
    assert task.retry_attempts == 2  # per-version budget fresh in cycle 2, then spent


@pytest.mark.asyncio
async def test_failed_task_with_an_exhausted_budget_stays_failed(tmp_path, monkeypatch):
    calls = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary="fail", success=False, files_changed=[], error="boom")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=2, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner([TaskModel(id="t1", description="one")])
    orch.tester = FakeTester(passed=False)
    await orch.run()  # first cycle
    # After the next cycle's merge, a task that failed with an exhausted
    # retry budget is still "failed" (not reset to "pending").`
    task = orch.tasks[0]
    assert task.status == "failed"
    # blocked task stays blocked and is not run in next cycle
    class FW2(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            if self.task.id == "1":
                self.task.status = "failed"
                return WorkerResult(summary="fail", success=False, files_changed=[])
            return WorkerResult(summary="ok", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW2)
    settings2 = make_settings(tmp_path / "ws2", max_cycles=2)
    store2 = StateStore(tmp_path / "ws2" / "state.json")
    orch2 = Orchestrator(goal="g", settings=settings2, state_store=store2)
    t1 = TaskModel(id="1", description="one")
    t2 = TaskModel(id="2", description="two", dependencies=["1"])
    orch2.planner = FakePlanner(tasks=[t1, t2])
    orch2.tester = FakeTester(passed=False)
    calls.clear()
    await orch2.run()
    t2o = next(t for t in orch2.tasks if t.id == "2")
    assert t2o.status == "blocked"
    # blocked task's worker is never invoked in next cycle
    assert "2" not in calls or calls.count("2") == 0  # it was never run


@pytest.mark.asyncio
async def test_state_is_saved_once_per_cycle(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=3)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)
    q = orch.event_bus.subscribe()
    saves = []
    orig_save = store.save

    def counting_save(state):
        saves.append(1)
        return orig_save(state)

    monkeypatch.setattr(store, "save", counting_save)
    await orch.run()
    assert len(saves) == orch.cycles
    events = drain(q)
    state_saved = [e for e in events if e.type == EventType.STATE_SAVED]
    assert len(state_saved) == orch.cycles


@pytest.mark.asyncio
async def test_persisted_no_progress_matches_the_live_counter(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=2)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)
    await orch.run()
    st = store.load()
    assert st is not None
    assert orch._no_progress == st.no_progress


@pytest.mark.asyncio
async def test_tests_run_is_restored_on_resume(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    result1 = await orch.run()
    assert result1.tests_run >= 1
    orch2 = Orchestrator(goal="x", settings=settings, state_store=store, resume=True)
    assert orch2._tests_run == 1  # restored
    orch2.planner = FakePlanner()
    orch2.tester = FakeTester(passed=True)
    result2 = await orch2.run()
    assert result2.tests_run >= 1  # accounts for both cycles (restored)


@pytest.mark.asyncio
async def test_planner_runtimeerror_produces_error_event_and_stopped_reason(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(raise_runtimeerror=True)
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    result = await orch.run()
    assert result.stopped_reason.startswith("planner failed")
    events = drain(q)
    assert any(e.type == EventType.ERROR for e in events)


@pytest.mark.asyncio
async def test_state_store_save_oserror_does_not_crash_run(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)

    def boom(state):
        raise OSError("disk full")

    monkeypatch.setattr(store, "save", boom)
    q = orch.event_bus.subscribe()
    result = await orch.run()
    assert isinstance(result, RunResult)
    events = drain(q)
    errors = [e for e in events if e.type == EventType.ERROR]
    assert errors, "a failed state save must emit an ERROR event"
    assert any("disk full" in e.message for e in errors)
    assert any(str(store.path) in e.message for e in errors)
    # The state was NOT written, so no STATE_SAVED may be emitted for that cycle.
    assert not [e for e in events if e.type == EventType.STATE_SAVED]


@pytest.mark.asyncio
async def test_state_saved_is_emitted_only_for_cycles_whose_save_succeeded(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=2)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)

    attempts = []
    original_save = store.save

    def flaky_save(state):
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("disk full")
        return original_save(state)

    monkeypatch.setattr(store, "save", flaky_save)
    q = orch.event_bus.subscribe()
    result = await orch.run()

    assert isinstance(result, RunResult)
    assert result.cycles == 2
    assert len(attempts) == 2
    events = drain(q)
    state_saved = [e for e in events if e.type == EventType.STATE_SAVED]
    errors = [e for e in events if e.type == EventType.ERROR]
    # Only the cycle whose save succeeded reports a saved state.
    assert len(state_saved) == 1
    assert state_saved[0].data["path"] == str(store.path)
    # The failed cycle reports the failure instead.
    assert len(errors) == 1
    assert "disk full" in errors[0].message
    assert str(store.path) in errors[0].message


@pytest.mark.asyncio
async def test_worker_result_attribute_access_failure_marks_task_failed(tmp_path, monkeypatch):
    class BadResult:
        @property
        def success(self):
            raise RuntimeError("attr boom")

    class FW(FakeWorker):
        async def run(self):
            return BadResult()

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    await orch.run()
    task = orch.tasks[0]
    assert task.status in ("failed", "pending")
    assert task.attempts >= 1
    events = drain(q)
    assert any(e.type == EventType.ERROR for e in events)
    assert any(
        e.type == EventType.TASK_FINISHED and not e.data.get("success", True)
        for e in events
    )


@pytest.mark.asyncio
async def test_cancelled_error_propagates_out_of_run(tmp_path, monkeypatch):
    class FW(FakeWorker):
        async def run(self):
            raise asyncio.CancelledError()

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    with pytest.raises(asyncio.CancelledError):
        await orch.run()


@pytest.mark.asyncio
async def test_usage_cost_carried(tmp_path, monkeypatch):
    from furrow.config import Usage

    class FakeClient:
        def __init__(self):
            self.total_usage = Usage(input_tokens=10, output_tokens=20, calls=1, cost_usd=0.123456)

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store, client=FakeClient())
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.usage.cost_usd == 0.123456
    st = store.load()
    assert st.usage.cost_usd == 0.123456

@pytest.mark.asyncio
async def test_dependents_of_a_blocked_task_are_blocked(tmp_path, monkeypatch):
    calls = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            if self.task.id == "1":
                return WorkerResult(summary="fail", success=False, files_changed=[], error="boom")
            return WorkerResult(summary="ok", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    t1 = TaskModel(id="1", description="one")
    t2 = TaskModel(id="2", description="two", dependencies=["1"])
    t3 = TaskModel(id="3", description="three", dependencies=["2"])
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[t1, t2, t3])
    orch.tester = FakeTester(passed=False)
    result = await orch.run()
    by_id = {t.id: t.status for t in orch.tasks}
    assert by_id["1"] == "failed"
    assert by_id["2"] == "blocked"
    assert by_id["3"] == "blocked"
    assert "3" not in calls
    assert result.tasks_blocked == 2


@pytest.mark.asyncio
async def test_dependency_cycle_blocks_tasks_instead_of_hanging(tmp_path, monkeypatch):
    calls = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    t1 = TaskModel(id="t1", description="one", dependencies=["t2"])
    t2 = TaskModel(id="t2", description="two", dependencies=["t1"])
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[t1, t2])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert calls == []
    # A cycle is rejected before it is merged, so no tasks are added or blocked.
    assert orch.tasks == []
    assert result.tasks_blocked == 0
    assert result.passed is False
    assert result.stopped_reason.startswith("plan rejected")
    assert "cycle" in result.stopped_reason


@pytest.mark.asyncio
async def test_rejected_plan_persists_the_error_explicitly(tmp_path, monkeypatch):
    """A hard error is stored in the state's explicit ``error`` field."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[
        TaskModel(id="dup", description="first"),
        TaskModel(id="dup", description="second"),
    ])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.error == result.stopped_reason
    st = store.load()
    assert st is not None
    assert st.error == result.error
    assert st.error is not None
    assert "duplicate task ids" in st.error


@pytest.mark.asyncio
async def test_dependency_cycle_is_rejected_before_execution(tmp_path, monkeypatch):
    calls = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    t1 = TaskModel(id="t1", description="one", dependencies=["t2"])
    t2 = TaskModel(id="t2", description="two", dependencies=["t1"])
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[t1, t2])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert calls == []
    assert result.stopped_reason.startswith("plan rejected")
    assert "cycle" in result.stopped_reason
    assert result.error == result.stopped_reason
    assert result.passed is False
    # The cycle is rejected before merging, so no tasks were added or blocked.
    assert orch.tasks == []
    assert result.tasks_blocked == 0
    # The rejection is persisted: the state file now exists and loads with the
    # same stopped reason so a resume does not replan/reject forever.
    assert store.exists()
    st = store.load()
    assert st is not None
    assert st.stopped_reason == result.stopped_reason
    assert st.cycles == result.cycles


@pytest.mark.asyncio
async def test_duplicate_task_ids_are_rejected_before_execution(tmp_path, monkeypatch):
    calls = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[
        TaskModel(id="dup", description="first"),
        TaskModel(id="dup", description="second"),
    ])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert calls == []
    assert "duplicate task ids" in result.stopped_reason
    assert result.passed is False
    assert result.error is not None


@pytest.mark.asyncio
async def test_rejected_plan_duplicate_ids_does_not_mutate_state(tmp_path, monkeypatch):
    """An invalid plan must not merge into self.tasks or alter persisted tasks."""
    calls = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    original = [
        TaskModel(id="t1", description="original one"),
        TaskModel(id="t2", description="original two"),
    ]
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.tasks = list(original)
    orch.planner = FakePlanner(tasks=[
        TaskModel(id="dup", description="first"),
        TaskModel(id="dup", description="second"),
    ])
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    result = await orch.run()
    assert calls == []
    errors = [e for e in drain(q) if e.type == EventType.ERROR]
    assert any("duplicate task ids" in e.message for e in errors)
    assert result.passed is False
    # The rejected duplicate plan was never merged: no dup tasks were appended
    # and the pre-existing tasks are untouched.
    assert [t.id for t in orch.tasks] == ["t1", "t2"]
    assert [t.description for t in orch.tasks] == ["original one", "original two"]
    assert all(t.status == "pending" for t in orch.tasks)
    assert result.tasks_blocked == 0
    saved = store.load()
    assert saved is not None
    assert [t.description for t in saved.tasks] == ["original one", "original two"]


@pytest.mark.asyncio
async def test_rejected_plan_dependency_cycle_does_not_mutate_state(tmp_path, monkeypatch):
    """A dependency cycle is rejected before self.tasks is mutated."""
    calls = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    original = [
        TaskModel(id="t1", description="original one"),
        TaskModel(id="t2", description="original two"),
    ]
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.tasks = list(original)
    orch.planner = FakePlanner(tasks=[
        TaskModel(id="t1", description="one", dependencies=["t2"]),
        TaskModel(id="t2", description="two", dependencies=["t1"]),
    ])
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    result = await orch.run()
    assert calls == []
    errors = [e for e in drain(q) if e.type == EventType.ERROR]
    assert any("dependency cycle" in e.message for e in errors)
    assert result.passed is False
    # Nothing was merged and no cycle members were marked blocked.
    assert [t.id for t in orch.tasks] == ["t1", "t2"]
    assert [t.description for t in orch.tasks] == ["original one", "original two"]
    assert all(t.status == "pending" for t in orch.tasks)
    assert result.tasks_blocked == 0
    saved = store.load()
    assert saved is not None
    assert [t.description for t in saved.tasks] == ["original one", "original two"]


@pytest.mark.asyncio
async def test_passed_is_false_when_a_later_cycle_hard_errors(tmp_path, monkeypatch):
    """A hard error after a passing cycle must not report passed=True."""

    class SequencePlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan(self, goal, context=""):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("boom")
            return Plan(tasks=[TaskModel(id="t1", description="do t1")], rationale="r")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=2)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = SequencePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.cycles == 1  # cycle 1 completed; cycle 2 aborted before completing
    assert result.error is not None
    assert result.passed is False


@pytest.mark.asyncio
async def test_rejected_plan_save_failure_reports_error_and_does_not_claim_saved(
    tmp_path, monkeypatch
):
    """A failed rejection-state write must not emit STATE_SAVED or crash the run."""
    t1 = TaskModel(id="t1", description="one", dependencies=["t2"])
    t2 = TaskModel(id="t2", description="two", dependencies=["t1"])
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store, "save", boom)
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[t1, t2])
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    result = await orch.run()
    assert result.stopped_reason.startswith("plan rejected")
    assert result.error == result.stopped_reason
    events = drain(q)
    assert not any(e.type == EventType.STATE_SAVED for e in events)
    errors = [e for e in events if e.type == EventType.ERROR]
    assert any(str(store.path) in e.message and "disk full" in e.message for e in errors)
    assert not store.exists()


@pytest.mark.asyncio
async def test_failed_task_is_not_executed_again_in_a_later_cycle(tmp_path, monkeypatch):
    calls = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary="fail", success=False, files_changed=[], error="boom")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=2, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[TaskModel(id="t1", description="do t1")])
    orch.tester = FakeTester(passed=False)
    result = await orch.run()
    assert calls == ["t1"]
    assert orch.tasks[0].status == "failed"
    assert result.cycles == 2


@pytest.mark.asyncio
async def test_dependency_outside_the_plan_is_not_blocked_by_a_stale_failure(tmp_path, monkeypatch):
    calls = []

    class OW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary="ok", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", OW)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.tasks = [TaskModel(id="old", description="old", status="failed", attempts=1)]
    orch.planner = FakePlanner(tasks=[TaskModel(id="new", description="new", dependencies=["old"])])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    by_id = {t.id: t for t in orch.tasks}
    assert by_id["new"].status == "completed"
    assert calls == ["new"]
    assert result.tasks_completed >= 1


@pytest.mark.asyncio
async def test_test_started_is_emitted_before_the_tester_runs(tmp_path, monkeypatch):
    from furrow.core.events import EventBus

    class RecordingBus(EventBus):
        def __init__(self):
            super().__init__()
            self.types = []

        def emit(self, event):
            self.types.append(event.type)
            super().emit(event)

    class AssertTester(FakeTester):
        async def run(self, goal, tasks):
            assert EventType.TEST_STARTED in bus.types
            assert EventType.TEST_FINISHED not in bus.types
            return TestResult(passed=True, summary="ok", failures=[], skipped=False)

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    bus = RecordingBus()
    orch = Orchestrator(goal="g", settings=settings, state_store=store, event_bus=bus)
    orch.planner = FakePlanner()
    orch.tester = AssertTester(passed=True)
    await orch.run()
    assert bus.types.index(EventType.TEST_STARTED) < bus.types.index(EventType.TEST_FINISHED)


@pytest.mark.asyncio
async def test_resume_restores_passed_verdict_when_no_cycle_runs(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()
    st = store.load()
    assert st is not None
    assert st.last_passed is True
    assert st.last_skipped is False

    # The persisted cycle count already reached max_cycles, so the loop body
    # never runs again: the verdict must come from the restored state.
    orch2 = Orchestrator(goal="x", settings=settings, state_store=store, resume=True)
    assert orch2.cycles >= settings.max_cycles
    result = await orch2.run()
    assert result.passed is True
    assert result.skipped is False


@pytest.mark.asyncio
async def test_resume_restores_skipped_verdict_when_no_cycle_runs(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    await orch.run()

    # Simulate a persisted run whose last test was skipped and had no verdict.
    st = store.load()
    assert st is not None
    st.last_passed = None
    st.last_skipped = True
    store.save(st)

    orch2 = Orchestrator(goal="x", settings=settings, state_store=store, resume=True)
    assert orch2.cycles >= settings.max_cycles
    result = await orch2.run()
    assert result.skipped is True


@pytest.mark.asyncio
async def test_skipped_run_does_not_count(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True, skipped=True)
    result = await orch.run()
    assert result.skipped is True
    assert result.tests_run == 0


@pytest.mark.asyncio
async def test_usage_recorded_when_planner_raises(tmp_path, monkeypatch):
    from furrow.config import Usage

    class FakeClient:
        def __init__(self):
            self.total_usage = Usage(input_tokens=10, output_tokens=20, calls=1, cost_usd=0.5)

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", client=FakeClient(), settings=settings, state_store=store)
    orch.planner = FakePlanner(raise_valueerror=True)
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.usage.calls == 1
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 20


@pytest.mark.asyncio
async def test_unexpected_base_exception_is_surfaced(tmp_path, monkeypatch):
    """A non-cancellation BaseException escaping run_one is reported, not dropped."""

    class WeirdError(BaseException):
        pass

    class FW(FakeWorker):
        async def run(self):
            raise WeirdError("weird")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    result = await orch.run()
    events = drain(q)
    assert isinstance(result, RunResult)
    assert orch.tasks[0].status == "failed"
    assert any(e.type == EventType.ERROR and "weird" in e.message for e in events)


@pytest.mark.asyncio
async def test_client_usage_inf_nan_string_does_not_raise(tmp_path, monkeypatch):
    from furrow.config import Usage

    class FakeClient:
        def __init__(self):
            self.total_usage = Usage(
                input_tokens=float("inf"),
                output_tokens=float("nan"),
                calls="not-a-number",
                cost_usd=float("inf"),
            )

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", client=FakeClient(), settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.usage.input_tokens == 0
    assert result.usage.output_tokens == 0
    assert result.usage.calls == 0
    assert result.usage.cost_usd == 0.0


@pytest.mark.asyncio
async def test_rejected_plan_is_persisted_and_stopped(tmp_path, monkeypatch):
    calls: list[str] = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[
        TaskModel(id="dup", description="first"),
        TaskModel(id="dup", description="second"),
    ])
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    result = await orch.run()
    assert calls == []  # the worker was never invoked
    assert result.stopped_reason.startswith("plan rejected")
    assert "duplicate task ids" in result.stopped_reason
    assert result.error == result.stopped_reason
    assert result.passed is False
    # The cycle was bumped up then back down: no new cycle executed.
    assert result.cycles == 0
    assert orch.cycles == 0
    events = drain(q)
    assert any(e.type == EventType.ERROR and "plan rejected" in e.message
               for e in events)
    # The rejection is persisted: the state file now exists and loads with the
    # same stopped reason.
    assert store.exists()
    st = store.load()
    assert st is not None
    assert st.stopped_reason == result.stopped_reason
    assert st.cycles == 0


@pytest.mark.asyncio
async def test_rejected_dependency_cycle_is_persisted_and_stopped(tmp_path, monkeypatch):
    calls: list[str] = []

    class FW(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[
        TaskModel(id="t1", description="one", dependencies=["t2"]),
        TaskModel(id="t2", description="two", dependencies=["t1"]),
    ])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert calls == []
    assert result.stopped_reason.startswith("plan rejected")
    assert "cycle" in result.stopped_reason
    assert result.error == result.stopped_reason
    assert result.passed is False
    assert result.cycles == 0
    assert store.exists()
    st = store.load()
    assert st is not None
    assert st.stopped_reason == result.stopped_reason
    assert st.cycles == 0


@pytest.mark.asyncio
async def test_resume_after_rejected_plan_stops_without_replanning(tmp_path, monkeypatch):
    worker_inits: list[str] = []

    class FW(FakeWorker):
        def __init__(
            self, task, client=None, settings=None, workspace=None, goal="", plugins=()
        ):
            worker_inits.append(task.id)
            super().__init__(task, client, settings, workspace, goal, plugins)

        async def run(self):
            return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")

    # First run: an unexecutable plan is rejected and persisted.
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[
        TaskModel(id="dup", description="first"),
        TaskModel(id="dup", description="second"),
    ])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.stopped_reason.startswith("plan rejected")
    cycles_before = result.cycles

    # Resume with a planner that would succeed: it must not be consulted again.
    planner_calls = 0

    class GoodPlanner:
        async def plan(self, goal, context=""):
            nonlocal planner_calls
            planner_calls += 1
            return Plan(tasks=[TaskModel(id="t1", description="do t1")], rationale="r")

    orch2 = Orchestrator(goal="x", settings=settings, state_store=store, resume=True)
    assert orch2._resume_rejected is True
    assert orch2._resume_stopped_reason == result.stopped_reason
    orch2.planner = GoodPlanner()
    orch2.tester = FakeTester(passed=True)
    result2 = await orch2.run()
    assert result2.stopped_reason == result.stopped_reason
    assert result2.error == result.stopped_reason
    assert result2.cycles == cycles_before  # no new cycle executed
    assert planner_calls == 0  # the planner was not called again
    assert worker_inits == []  # no worker was created on either run


@pytest.mark.asyncio
async def test_resume_with_legacy_state_does_not_stop_on_rejection(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=2)
    store = StateStore(tmp_path / "state.json")
    # Legacy state: no stopped_reason key at all.
    store.save(RunState(goal="g", original_goal="g", cycles=1))
    orch = Orchestrator(goal="x", settings=settings, state_store=store, resume=True)
    assert orch._resume_rejected is False
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    # Normal resume: the loop runs and stops on max_cycles, not on rejection.
    assert not result.stopped_reason.startswith("plan rejected")
    assert result.cycles == settings.max_cycles


@pytest.mark.asyncio
async def test_blocked_dependency_emits_log_event(tmp_path, monkeypatch):
    class FW(FakeWorker):
        async def run(self):
            if self.task.id == "1":
                self.task.status = "failed"
                return WorkerResult(summary="fail", success=False, files_changed=[])
            return WorkerResult(summary="ok", success=True, files_changed=[])

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FW)
    t1 = TaskModel(id="1", description="one")
    t2 = TaskModel(id="2", description="two", dependencies=["1"])
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[t1, t2])
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    await orch.run()
    t2o = next(t for t in orch.tasks if t.id == "2")
    assert t2o.status == "blocked"
    events = drain(q)
    assert any(
        e.type == EventType.LOG and "2" in e.message and "blocked" in e.message
        for e in events
    )


@pytest.mark.asyncio
async def test_status_includes_no_progress_and_prev_sig(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=10)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)
    await orch.run()
    status = orch.status()
    assert "no_progress" in status
    assert "prev_sig" in status
    assert status["no_progress"] == 2
    assert status["prev_sig"] != ""


class SequencePlanner:
    """Planner that returns one fresh task per call."""

    def __init__(self) -> None:
        self.calls = 0

    async def plan(self, goal, context=""):
        self.calls += 1
        return Plan(
            tasks=[TaskModel(id=f"t{self.calls}", description=f"task {self.calls}")],
            rationale="r",
        )


@pytest.mark.asyncio
async def test_stops_before_next_cycle_when_cost_budget_reached(tmp_path, monkeypatch):
    """The run stops before starting another cycle once the budget is spent."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", SpendingWorker)
    SpendingWorker.instances = []
    SpendingWorker.cost_per_task = 0.4
    settings = _budget_settings(tmp_path, 0.3, max_cycles=5, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store,
                        client=FakeClient())
    orch.planner = FakePlanner(tasks=[TaskModel(id="t1", description="one")])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.cycles == 1
    assert result.stopped_reason == "cost budget exceeded"
    assert result.usage.cost_usd == pytest.approx(0.4)
    assert [worker.task.id for worker in SpendingWorker.instances] == ["t1"]
    # The stop is persisted with its reason so status/resume show the same cause.
    saved = store.load()
    assert saved is not None
    assert saved.stopped_reason == "cost budget exceeded"
    assert saved.cycles == 1
    assert saved.usage.cost_usd == pytest.approx(0.4)


@pytest.mark.asyncio
async def test_stops_before_a_later_wave_when_cost_budget_reached(tmp_path, monkeypatch):
    """A budget reached mid-cycle stops before the next dependency wave."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", SpendingWorker)
    SpendingWorker.instances = []
    SpendingWorker.cost_per_task = 0.4
    settings = _budget_settings(tmp_path, 0.3, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store,
                        client=FakeClient())
    orch.planner = FakePlanner(tasks=[
        TaskModel(id="t1", description="one"),
        TaskModel(id="t2", description="two", dependencies=["t1"]),
    ])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.stopped_reason == "cost budget exceeded"
    # Only the first wave ran; the dependent task never started.
    assert [worker.task.id for worker in SpendingWorker.instances] == ["t1"]
    by_id = {t.id: t for t in orch.tasks}
    assert by_id["t1"].status == "completed"
    assert by_id["t2"].status == "pending"
    # The partial cycle is not counted as a completed cycle, matching the other
    # execute-failure paths (cycles == len(history)).
    assert result.cycles == 0
    saved = store.load()
    assert saved is not None
    assert saved.stopped_reason == "cost budget exceeded"
    assert saved.cycles == 0
    assert [t.id for t in saved.tasks] == ["t1", "t2"]
    assert saved.tasks[0].status == "completed"
    assert saved.tasks[1].status == "pending"


@pytest.mark.asyncio
async def test_budget_above_spend_does_not_stop_the_run(tmp_path, monkeypatch):
    """A budget larger than the run spends must not change the stop reason."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", SpendingWorker)
    SpendingWorker.instances = []
    SpendingWorker.cost_per_task = 0.4
    settings = _budget_settings(tmp_path, 100, max_cycles=2, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store,
                        client=FakeClient())
    orch.planner = SequencePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.cycles == 2
    assert result.stopped_reason == "max_cycles reached"
    assert result.usage.cost_usd == pytest.approx(0.8)
    assert len(SpendingWorker.instances) == 2


@pytest.mark.asyncio
async def test_resume_stops_immediately_when_persisted_cost_exceeds_budget(
    tmp_path, monkeypatch
):
    """Resuming a run whose persisted cost already exceeds the budget does no work."""
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", SpendingWorker)
    SpendingWorker.instances = []
    SpendingWorker.cost_per_task = 0.4
    settings = _budget_settings(tmp_path, 0.3, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    store.save(RunState(
        goal="g",
        original_goal="g",
        cycles=2,
        tasks=[TaskModel(id="t1", description="done", status="completed")],
        usage=Usage(cost_usd=0.7, calls=3),
    ))
    orch = Orchestrator(goal="g", settings=settings, state_store=store,
                        resume=True, client=FakeClient())
    planner = FakePlanner(tasks=[TaskModel(id="t2", description="new")])
    orch.planner = planner
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.stopped_reason == "cost budget exceeded"
    assert planner.calls == 0
    assert SpendingWorker.instances == []
    assert result.cycles == 2
    saved = store.load()
    assert saved is not None
    assert saved.stopped_reason == "cost budget exceeded"
    assert saved.usage.cost_usd == pytest.approx(0.7)


class CountingWorker(FakeWorker):
    calls: int = 0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    async def run(self):
        CountingWorker.calls += 1
        return await super().run()


class ScriptedPlanner:
    def __init__(self, plans):
        self.plans = plans
        self.calls = 0

    async def plan(self, goal, context=""):
        plan = self.plans[min(self.calls, len(self.plans) - 1)]
        self.calls += 1
        tasks = [
            TaskModel(
                id=t.id,
                description=t.description,
                dependencies=list(t.dependencies),
            )
            for t in plan
        ]
        return Plan(tasks=tasks, rationale="r")


class SequenceTester:
    def __init__(self, verdicts):
        self.verdicts = list(verdicts)
        self.calls = 0

    async def run(self, goal, tasks):
        passed = self.verdicts[min(self.calls, len(self.verdicts) - 1)]
        self.calls += 1
        failures = [] if passed else ["fail"]
        return TestResult(passed=passed, summary="s", failures=failures, skipped=False)


@pytest.mark.asyncio
async def test_all_completed_plan_with_passing_tests_stops_with_goal_complete(tmp_path, monkeypatch):  # noqa: E501
    CountingWorker.calls = 0
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", CountingWorker)
    settings = make_settings(tmp_path, max_cycles=0, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[TaskModel(id="t1", description="do t1")])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.cycles == 1
    assert result.stopped_reason == "goal complete"
    assert result.passed is True
    assert CountingWorker.calls == 1
    saved = store.load()
    assert saved.stopped_reason == "goal complete"
    assert saved.cycles == 1


@pytest.mark.asyncio
async def test_all_completed_plan_still_runs_when_the_plan_adds_work(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=2, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    plan1 = [TaskModel(id="t1", description="do t1")]
    plan2 = [
        TaskModel(id="t1", description="do t1"),
        TaskModel(id="t2", description="do t2"),
    ]
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = ScriptedPlanner([plan1, plan2])
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.cycles == 2
    assert result.stopped_reason in ("max_cycles reached", "goal complete")
    assert any(t.id == "t2" and t.status == "completed" for t in orch.tasks)


@pytest.mark.asyncio
async def test_all_completed_plan_does_not_stop_when_last_test_failed(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[TaskModel(id="t1", description="do t1")])
    orch.tester = SequenceTester([False, False, False])
    result = await orch.run()
    assert result.cycles == 3
    assert result.stopped_reason == "no progress"


@pytest.mark.asyncio
async def test_permanently_failed_task_with_passing_tests_stops_with_no_progress(
    tmp_path, monkeypatch
):
    """A terminally failed task must not reset the no-progress guard on a pass.

    Without the fix the loop re-planned and re-tested the same failed task
    forever when max_cycles=0 (the default), because the passing test reset the
    guard even though no work was progressing.
    """
    calls: list[str] = []

    class FailingWorker(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary="fail", success=False, files_changed=[], error="boom")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FailingWorker)
    settings = make_settings(tmp_path, max_cycles=0, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[TaskModel(id="t1", description="do t1")])
    orch.tester = FakeTester(passed=True)
    result = await asyncio.wait_for(orch.run(), timeout=5)
    assert result.stopped_reason == "no progress"
    assert result.cycles == 3
    assert orch.tasks[0].status == "failed"
    assert calls == ["t1"]


@pytest.mark.asyncio
async def test_rephrased_failing_task_with_passing_tests_stops_with_no_progress(
    tmp_path, monkeypatch
):
    """A description-only re-scope of a failing task is not new progress.

    The old guard reset whenever the plan signature changed, so a planner that
    re-worded a failing task every cycle kept the loop alive with unlimited
    cycles. Only new task ids or changed files/dependencies count as new work.
    """
    calls: list[str] = []

    class FailingWorker(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary="fail", success=False, files_changed=[], error="boom")

    class RephrasingPlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan(self, goal, context=""):
            self.calls += 1
            return Plan(
                tasks=[TaskModel(id="t1", description=f"do t1 {self.calls}")],
                rationale="r",
            )

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FailingWorker)
    settings = make_settings(tmp_path, max_cycles=0, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = RephrasingPlanner()
    orch.tester = FakeTester(passed=True)
    result = await asyncio.wait_for(orch.run(), timeout=5)
    assert result.stopped_reason == "no progress"
    assert result.cycles == 3
    assert orch.tasks[0].status == "failed"
    assert len(calls) == 3


@pytest.mark.asyncio
async def test_planner_emitted_terminal_status_on_new_task_does_not_skip_it(
    tmp_path, monkeypatch
):
    """A new task's planner-supplied terminal status must not skip its execution."""

    calls: list[str] = []

    class SuccessWorker(FakeWorker):
        async def run(self):
            calls.append(self.task.id)
            return WorkerResult(summary="done", success=True, files_changed=[])

    class StatusPlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan(self, goal, context=""):
            self.calls += 1
            # A malformed plan can carry a terminal status for a task it is
            # introducing; the orchestrator must treat it as new pending work.
            return Plan(
                tasks=[TaskModel(id="t1", description="do t1", status="failed")],
                rationale="r",
            )

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", SuccessWorker)
    settings = make_settings(tmp_path, max_cycles=1, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = StatusPlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert calls == ["t1"]
    assert orch.tasks[0].status == "completed"
    assert result.cycles == 1


@pytest.mark.asyncio
async def test_base_exception_worker_failure_consumes_retry_budget(
    tmp_path, monkeypatch
):
    """A BaseException from a worker consumes a retry attempt like any failure.

    Without the fix the task was marked failed without incrementing attempts,
    so `_merge_plan` reset it to pending every cycle and the loop never ended
    with a passing tester and unlimited cycles.
    """

    class WeirdError(BaseException):
        pass

    class WeirdWorker(FakeWorker):
        async def run(self):
            raise WeirdError("boom")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", WeirdWorker)
    settings = make_settings(tmp_path, max_cycles=0, max_task_retries=1)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner(tasks=[TaskModel(id="t1", description="do t1")])
    orch.tester = FakeTester(passed=True)
    result = await asyncio.wait_for(orch.run(), timeout=5)
    assert result.stopped_reason == "no progress"
    assert orch.tasks[0].status == "failed"
    assert orch.tasks[0].attempts == 2
    assert orch.tasks[0].retry_attempts == 2


@pytest.mark.asyncio
async def test_hard_error_is_persisted_with_stopped_reason(tmp_path, monkeypatch):
    """A planner/execute/tester hard error must be persisted, not memory-only."""

    class SequencePlanner:
        def __init__(self) -> None:
            self.calls = 0

        async def plan(self, goal, context=""):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("boom")
            return Plan(tasks=[TaskModel(id="t1", description="do t1")], rationale="r")

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=2, max_task_retries=0)
    store = StateStore(tmp_path / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = SequencePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.cycles == 1
    assert result.error is not None
    saved = store.load()
    assert saved is not None
    assert saved.stopped_reason == result.error
    assert saved.stopped_reason.startswith("planner failed")
    assert saved.cycles == 1
    assert len(saved.history) == 1
