from __future__ import annotations

import asyncio

import pytest

from furrow.agents.planner import Plan
from furrow.agents.tester import TestResult
from furrow.agents.worker import WorkerResult
from furrow.config import Settings, TaskModel
from furrow.core.events import EventType
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import RunState, StateStore


class FakeWorker:
    def __init__(self, task, client=None, settings=None, workspace=None, goal=""):
        self.task = task
        self._order = None

    async def run(self):
        return WorkerResult(summary=f"did {self.task.id}", success=True, files_changed=[])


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


def make_settings(tmp_path, max_cycles=3, max_parallel_tasks=2, max_task_retries=1):
    return Settings(_env_file=None, workspace=tmp_path, max_cycles=max_cycles,
                    max_parallel_tasks=max_parallel_tasks,
                    max_task_retries=max_task_retries)


def drain(queue: asyncio.Queue):
    """Return every event queued in *queue*."""
    events = []
    while not queue.empty():
        events.append(queue.get_nowait())
    return events


@pytest.mark.asyncio
async def test_full_run_passes_and_persists(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=3)
    state_path = tmp_path / ".furrow" / "state.json"
    store = StateStore(state_path)
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    result = await orch.run()
    assert result.passed is True
    assert result.cycles == 3
    assert state_path.exists()
    loaded = store.load()
    assert isinstance(loaded, RunState)
    assert loaded.original_goal == "g"
    assert loaded.goal == "g"
    assert loaded.cycles == 3
    assert len(loaded.tasks) == 1
    assert loaded.tasks[0].id == "t1"
    assert loaded.tasks[0].status == "completed"


@pytest.mark.asyncio
async def test_full_run_fails_then_resume_with_new_cycle(tmp_path, monkeypatch):
    # First run: tests fail, loop runs until max_cycles
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=2)
    state_path = tmp_path / ".furrow" / "state.json"
    store = StateStore(state_path)
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=False)
    result = await orch.run()
    assert result.passed is False
    assert result.cycles == 2

    # Resume with a HIGHER max_cycles so a new cycle runs, and a passing tester
    settings2 = make_settings(tmp_path, max_cycles=3)
    orch2 = Orchestrator(goal="x", settings=settings2, state_store=store, resume=True)
    assert orch2.original_goal == "g"
    assert orch2.cycles == 2
    orch2.planner = FakePlanner()
    orch2.tester = FakeTester(passed=True)
    result2 = await orch2.run()
    # The resumed run executes cycle 3 (since max_cycles=3) and passes
    assert result2.passed is True
    assert result2.cycles == 3
    assert orch2.original_goal == "g"


@pytest.mark.asyncio
async def test_events_emitted_during_run(tmp_path, monkeypatch):
    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / ".furrow" / "state.json")
    orch = Orchestrator(goal="g", settings=settings, state_store=store)
    orch.planner = FakePlanner()
    orch.tester = FakeTester(passed=True)
    q = orch.event_bus.subscribe()
    await orch.run()
    events = drain(q)
    types = {e.type for e in events}
    assert EventType.CYCLE_STARTED in types
    assert EventType.PLAN_CREATED in types
    assert EventType.TASK_STARTED in types
    assert EventType.TASK_FINISHED in types
    assert EventType.TEST_STARTED in types
    assert EventType.TEST_FINISHED in types
    assert EventType.CYCLE_FINISHED in types
    assert EventType.STATE_SAVED in types
