"""Tests for the Furrow command line interface.

Nothing here may touch the network or start a real run: the orchestrator is
always replaced by :class:`FakeOrchestrator`.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import pytest
from click.testing import CliRunner

from furrow.cli.main import main
from furrow.config import Plan, RunResult, TaskModel, Usage
from furrow.core.state import RunState, StateStore


class FakeOrchestrator:
    """Stand-in for the real orchestrator: records its kwargs, never runs."""

    init_kwargs: ClassVar[dict[str, Any]] = {}
    error: ClassVar[BaseException | None] = None
    result: ClassVar[RunResult | None] = None

    def __init__(
        self,
        goal: str,
        client: Any = None,
        settings: Any = None,
        state_store: Any = None,
        event_bus: Any = None,
        resume: bool = False,
    ) -> None:
        FakeOrchestrator.init_kwargs = {
            "goal": goal,
            "client": client,
            "settings": settings,
            "state_store": state_store,
            "event_bus": event_bus,
            "resume": resume,
        }
        self.goal = goal

    async def run(self) -> RunResult:
        if FakeOrchestrator.error is not None:
            raise FakeOrchestrator.error
        if FakeOrchestrator.result is not None:
            return FakeOrchestrator.result
        return RunResult(
            passed=True,
            cycles=1,
            tasks_completed=1,
            summary="done",
            stopped_reason="goal complete",
        )


@pytest.fixture
def fake_orchestrator(monkeypatch: pytest.MonkeyPatch) -> type[FakeOrchestrator]:
    """Replace the orchestrator in the CLI with the fake one."""
    FakeOrchestrator.init_kwargs = {}
    FakeOrchestrator.error = None
    FakeOrchestrator.result = None
    monkeypatch.setattr("furrow.cli.main.Orchestrator", FakeOrchestrator)
    return FakeOrchestrator


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _write_state(workspace: Path) -> RunState:
    """Persist a run state with a single task inside *workspace*."""
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=2,
        tasks=[TaskModel(id="t1", description="do the thing", status="completed")],
    )
    StateStore(workspace / ".furrow" / "state.json").save(state)
    return state


def _make_result(**kwargs: Any) -> RunResult:
    """Build a :class:`RunResult` for the summary tests.

    The newer fields (``tasks_blocked``, ``tests_run``) are set on the
    instance instead of being handed to the constructor: they may not be
    declared on the model yet and the CLI reads them defensively anyway.
    """
    result = RunResult(
        passed=kwargs.pop("passed", False),
        cycles=kwargs.pop("cycles", 1),
        tasks_completed=kwargs.pop("tasks_completed", 0),
        tasks_failed=kwargs.pop("tasks_failed", 0),
        summary=kwargs.pop("summary", ""),
        stopped_reason=kwargs.pop("stopped_reason", ""),
        skipped=kwargs.pop("skipped", False),
    )
    for name, value in kwargs.items():
        object.__setattr__(result, name, value)
    return result


def test_start_requires_goal_prompt(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    result = runner.invoke(main, ["start"], input="")

    assert "Enter your goal for Furrow" in result.output
    assert fake_orchestrator.init_kwargs == {}


def test_start_prompts_and_uses_the_typed_goal(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    result = runner.invoke(main, ["start"], input="build a thing\n")

    assert result.exit_code == 0
    assert "Enter your goal for Furrow" in result.output
    assert fake_orchestrator.init_kwargs["goal"] == "build a thing"


def test_start_blank_goal_exits_with_error(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    result = runner.invoke(main, ["start", "   "])

    assert result.exit_code == 1
    assert "Goal cannot be empty." in result.output
    assert fake_orchestrator.init_kwargs == {}


def test_status_without_state(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "No furrow run state found" in result.output


def test_status_with_state(runner: CliRunner, tmp_path: Path) -> None:
    _write_state(tmp_path)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "ship it" in result.output
    assert "t1" in result.output
    assert "completed" in result.output
    assert "do the thing" in result.output


def test_reset_without_state(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(main, ["reset", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "No furrow run state found" in result.output


def test_reset_with_state_removes_the_file(runner: CliRunner, tmp_path: Path) -> None:
    _write_state(tmp_path)

    state_path = tmp_path / ".furrow" / "state.json"
    assert state_path.is_file()

    result = runner.invoke(main, ["reset", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert not state_path.is_file()
    assert "Cleared" in result.output


def test_resume_without_state(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(main, ["resume", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "No furrow run state found to resume." in result.output


def test_resume_runs_orchestrator(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    _write_state(tmp_path)

    result = runner.invoke(main, ["resume", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["resume"] is True
    assert fake_orchestrator.init_kwargs["goal"] == "ship it"
    assert "PASSED" in result.output
    assert "goal complete" in result.output


def test_start_max_cycles_negative_rejected(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    result = runner.invoke(main, ["start", "build a thing", "--max-cycles", "-1"])

    assert result.exit_code != 0


def test_resume_max_cycles_negative_rejected(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    _write_state(tmp_path)

    result = runner.invoke(
        main, ["resume", "--workspace", str(tmp_path), "--max-cycles", "-1"]
    )

    assert result.exit_code != 0


def test_web_reports_friendly_error_on_bind_failure(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    def raise_error(*args: Any, **kwargs: Any) -> None:
        raise OSError("address already in use")

    monkeypatch.setattr("furrow.web.server.run", raise_error)

    result = runner.invoke(main, ["web"])

    assert result.exit_code == 1
    assert "Furrow failed:" in result.output


def test_web_reports_friendly_error_on_system_exit(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    def raise_exit(*args: Any, **kwargs: Any) -> None:
        raise SystemExit("address already in use")

    monkeypatch.setattr("furrow.web.server.run", raise_exit)

    result = runner.invoke(main, ["web"])

    assert result.exit_code == 1
    assert "Furrow failed:" in result.output


def test_start_exits_1_on_failed_run(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    fake_orchestrator.result = _make_result(passed=False, tests_run=5)

    result = runner.invoke(main, ["start", "build a thing"])

    assert result.exit_code == 1
    assert "FAILED" in result.output


def test_start_exits_0_on_passed_run(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    fake_orchestrator.result = _make_result(passed=True, tests_run=3)

    result = runner.invoke(main, ["start", "build a thing"])

    assert result.exit_code == 0
    assert "PASSED" in result.output


def test_start_exits_0_on_skipped_run(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    fake_orchestrator.result = _make_result(passed=False, skipped=True, tests_run=0)

    result = runner.invoke(main, ["start", "build a thing"])

    assert result.exit_code == 0
    assert "SKIPPED" in result.output


def test_start_uses_max_cycles_and_workspace(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    from furrow.config import settings as global_settings

    max_cycles_before = global_settings.max_cycles
    workspace_before = global_settings.workspace

    result = runner.invoke(
        main,
        ["start", "build a thing", "--max-cycles", "4", "--workspace", str(tmp_path)],
    )

    assert result.exit_code == 0
    kwargs = fake_orchestrator.init_kwargs
    assert kwargs["goal"] == "build a thing"
    assert kwargs["resume"] is False
    run_settings = kwargs["settings"]
    assert run_settings.max_cycles == 4
    assert run_settings.workspace == Path(tmp_path)
    assert kwargs["state_store"].path == tmp_path / ".furrow" / "state.json"
    # The global settings must not be mutated by a single run.
    assert global_settings.max_cycles == max_cycles_before
    assert global_settings.workspace == workspace_before


def test_start_stops_gracefully_on_keyboard_interrupt(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    fake_orchestrator.error = KeyboardInterrupt()

    result = runner.invoke(main, ["start", "build a thing"])

    assert result.exit_code == 0
    assert "Furrow stopped by user." in result.output


def test_start_reports_failures(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    fake_orchestrator.error = RuntimeError("boom")

    result = runner.invoke(main, ["start", "build a thing"])

    assert result.exit_code == 1
    assert "boom" in result.output


def test_main_passes_configured_log_level_to_configure_logging(
    runner: CliRunner, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FURROW_LOG_LEVEL (read from settings at call time) reaches configure_logging.

    main() used to call configure_logging() with no level, silently dropping
    settings.log_level.
    """
    monkeypatch.setattr("furrow.cli.main.settings.log_level", "DEBUG")

    captured: list[str] = []

    def fake_configure_logging(level: str) -> None:
        captured.append(level)

    monkeypatch.setattr("furrow.cli.main.configure_logging", fake_configure_logging)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert captured == ["DEBUG"]


def test_summary_prints_skipped_when_no_test_runner(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A skipped run prints a distinct SKIPPED line instead of PASSED."""
    FakeOrchestrator.result = RunResult(
        passed=True,
        cycles=1,
        summary="stopped: goal complete",
        skipped=True,
    )

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "SKIPPED" in output
    assert "PASSED" not in output


def test_summary_prints_passed_by_default(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """Without the skipped flag the usual PASSED line is printed."""
    result = RunResult(
        passed=True,
        cycles=1,
        tasks_completed=1,
        summary="done",
        stopped_reason="goal complete",
    )
    assert result.skipped is False
    FakeOrchestrator.result = result

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "PASSED" in output
    assert "SKIPPED" not in output


def test_summary_prints_usage_when_result_carries_usage(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """The summary prints the LLM usage line when the result carries usage."""
    FakeOrchestrator.result = RunResult(
        passed=True,
        cycles=1,
        tasks_completed=1,
        summary="done",
        stopped_reason="goal complete",
        usage=Usage(input_tokens=3900, output_tokens=421, calls=12),
    )

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "LLM usage:" in output
    assert "12 calls" in output
    assert "4321 tokens" in output
    assert "in 3900" in output
    assert "out 421" in output


def test_summary_prints_cost_when_usage_has_positive_cost_usd(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """The summary prints the LLM cost line when usage has a positive cost_usd."""
    FakeOrchestrator.result = RunResult(
        passed=True,
        cycles=1,
        tasks_completed=1,
        summary="done",
        stopped_reason="goal complete",
        usage=Usage(input_tokens=1_000_000, output_tokens=500_000, calls=5, cost_usd=0.001234),
    )

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "LLM cost:" in output
    assert "$0.001234" in output


def test_summary_omits_cost_when_cost_usd_is_zero(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """The summary omits the LLM cost line when cost_usd is 0."""
    FakeOrchestrator.result = RunResult(
        passed=True,
        cycles=1,
        tasks_completed=1,
        summary="done",
        stopped_reason="goal complete",
        usage=Usage(input_tokens=3900, output_tokens=421, calls=12, cost_usd=0.0),
    )

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "LLM cost:" not in output


def test_summary_omits_cost_when_usage_lacks_cost_usd(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """The summary omits the LLM cost line when usage has no cost_usd attribute (legacy)."""
    legacy = RunResult(
        passed=True,
        cycles=1,
        tasks_completed=1,
        summary="done",
        stopped_reason="goal complete",
        usage=Usage(input_tokens=3900, output_tokens=421, calls=12),
    )
    # Explicitly remove cost_usd to simulate legacy object
    object.__delattr__(legacy.usage, "cost_usd")

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "LLM cost:" not in output


def test_summary_skips_usage_line_when_zero_calls(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A run with no LLM calls does not print a misleading zero usage line."""
    FakeOrchestrator.result = RunResult(
        passed=True,
        cycles=1,
        tasks_completed=1,
        summary="done",
        stopped_reason="goal complete",
        usage=Usage(),
    )
    assert FakeOrchestrator.result.usage.calls == 0

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "LLM usage" not in output


def test_summary_prints_files_changed_when_present(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    FakeOrchestrator.result = RunResult(
        passed=True,
        cycles=1,
        tasks_completed=1,
        summary="done",
        stopped_reason="goal complete",
        files_changed=["furrow/core/orchestrator.py", "furrow/config.py"],
    )

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "Files changed:" in output
    assert "furrow/core/orchestrator.py, furrow/config.py" in output


def test_summary_omits_files_changed_when_empty(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    FakeOrchestrator.result = RunResult(
        passed=True,
        cycles=1,
        tasks_completed=1,
        summary="done",
        stopped_reason="goal complete",
        files_changed=[],
    )

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "Files changed:" not in output


def test_summary_prints_tasks_blocked(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """The summary prints the number of blocked tasks."""
    FakeOrchestrator.result = _make_result(passed=True, tasks_blocked=3)

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert re.search(r"Tasks blocked:\s+3\b", output)


def test_summary_prints_not_run_when_no_test_ever_ran(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A failed run that never executed a test is reported as NOT RUN."""
    FakeOrchestrator.result = _make_result(passed=False, skipped=False, tests_run=0)

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "NOT RUN" in output
    assert "no tests were executed" in output
    assert "FAILED - tests did not pass." not in output


def test_summary_prints_failed_when_a_test_ran_and_failed(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A failed run that executed a test is reported as FAILED."""
    FakeOrchestrator.result = _make_result(passed=False, skipped=False, tests_run=1)

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert "FAILED - tests did not pass." in output
    assert "NOT RUN" not in output


def test_summary_handles_a_result_without_the_new_fields(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A legacy result lacking the new fields still prints a sane summary."""
    legacy = SimpleNamespace(
        passed=True,
        cycles=1,
        tasks_completed=1,
        tasks_failed=0,
        summary="",
        stopped_reason="goal complete",
        skipped=False,
    )
    assert not hasattr(legacy, "tasks_blocked")
    assert not hasattr(legacy, "tests_run")
    FakeOrchestrator.result = cast(RunResult, legacy)

    output = runner.invoke(main, ["start", "build a thing"]).output

    assert re.search(r"Tasks blocked:\s+0\b", output)
    assert "PASSED" in output


def test_status_shows_per_task_files_changed(
    runner: CliRunner, tmp_path: Path
) -> None:
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=2,
        tasks=[
            TaskModel(
                id="t1",
                description="do the thing",
                status="completed",
                files_changed=["furrow/core/orchestrator.py", "furrow/config.py"],
            )
        ],
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "[furrow/core/orchestrator.py, furrow/config.py]" in result.output


def test_status_prints_persisted_usage(runner: CliRunner, tmp_path: Path) -> None:
    """The status command prints the usage persisted in the run state."""
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=2,
        usage=Usage(input_tokens=3900, output_tokens=421, calls=12),
        tasks=[TaskModel(id="t1", description="do the thing", status="completed")],
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "ship it" in result.output
    assert "LLM usage:" in result.output
    assert "12 calls" in result.output
    assert "4321 tokens" in result.output


def test_status_prints_persisted_cost_when_usage_has_positive_cost_usd(
    runner: CliRunner, tmp_path: Path
) -> None:
    """The status command prints the LLM cost line when persisted usage has a positive cost_usd."""
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=2,
        usage=Usage(input_tokens=1_000_000, output_tokens=500_000, calls=5, cost_usd=0.005678),
        tasks=[TaskModel(id="t1", description="do the thing", status="completed")],
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "ship it" in result.output
    assert "LLM cost:" in result.output
    assert "$0.005678" in result.output


def test_status_omits_cost_when_persisted_cost_usd_is_zero(
    runner: CliRunner, tmp_path: Path
) -> None:
    """The status command omits the LLM cost line when persisted cost_usd is 0."""
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=2,
        usage=Usage(input_tokens=3900, output_tokens=421, calls=12, cost_usd=0.0),
        tasks=[TaskModel(id="t1", description="do the thing", status="completed")],
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "LLM cost:" not in result.output


class RecordingClient:
    """Fake LLM client that records whether it was closed."""

    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class FakePlannerAgent:
    """Stand-in for the real planner agent: records its calls, returns a fixed plan or error."""

    stub_plan: ClassVar[Plan | None] = None
    error: ClassVar[BaseException | None] = None
    calls: ClassVar[list[dict[str, Any]]] = []
    instances: ClassVar[list[FakePlannerAgent]] = []

    def __init__(
        self,
        client: Any = None,
        settings: Any = None,
    ) -> None:
        FakePlannerAgent.instances.append(self)
        self.settings = settings
        self.client = RecordingClient()

    async def plan(self, goal: str, context: str = "") -> Plan:
        FakePlannerAgent.calls.append({"goal": goal, "context": context})
        if FakePlannerAgent.error is not None:
            raise FakePlannerAgent.error
        if FakePlannerAgent.stub_plan is not None:
            return FakePlannerAgent.stub_plan
        # Default plan with 2 tasks
        return Plan(
            tasks=[
                TaskModel(
                    id="1",
                    description="do thing",
                    files=["furrow/cli/main.py"],
                    dependencies=[],
                ),
                TaskModel(id="2", description="test it", files=[], dependencies=["1"]),
            ],
            rationale="Test rationale",
        )


@pytest.fixture
def fake_planner_agent(monkeypatch: pytest.MonkeyPatch) -> type[FakePlannerAgent]:
    """Replace the planner agent in the CLI with the fake one."""
    FakePlannerAgent.stub_plan = None
    FakePlannerAgent.error = None
    FakePlannerAgent.calls = []
    FakePlannerAgent.instances = []
    monkeypatch.setattr("furrow.cli.main.PlannerAgent", FakePlannerAgent)
    return FakePlannerAgent


class ClientReleasingOrchestrator:
    """Fake orchestrator that owns a client recording its own closing."""

    error: ClassVar[BaseException | None] = None
    instances: ClassVar[list[ClientReleasingOrchestrator]] = []

    def __init__(
        self,
        goal: str,
        client: Any = None,
        settings: Any = None,
        state_store: Any = None,
        event_bus: Any = None,
        resume: bool = False,
    ) -> None:
        ClientReleasingOrchestrator.instances.append(self)
        self.goal = goal
        self.client = RecordingClient()

    async def run(self) -> RunResult:
        if ClientReleasingOrchestrator.error is not None:
            raise ClientReleasingOrchestrator.error
        return RunResult(
            passed=True,
            cycles=1,
            tasks_completed=1,
            summary="done",
            stopped_reason="goal complete",
        )


@pytest.fixture
def releasing_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
) -> type[ClientReleasingOrchestrator]:
    """Replace the orchestrator with a fake that owns a closable client."""
    ClientReleasingOrchestrator.error = None
    ClientReleasingOrchestrator.instances.clear()
    monkeypatch.setattr("furrow.cli.main.Orchestrator", ClientReleasingOrchestrator)
    return ClientReleasingOrchestrator


def test_start_releases_the_llm_client_after_a_run(
    runner: CliRunner,
    releasing_orchestrator: type[ClientReleasingOrchestrator],
    tmp_path: Path,
) -> None:
    """The CLI closes the LLM client once the run is over.

    The client holds HTTP connections: they must be released when the run
    ends, otherwise every run leaks a connection pool.
    """
    result = runner.invoke(main, ["start", "build a thing", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert len(releasing_orchestrator.instances) == 1
    assert releasing_orchestrator.instances[0].client.closed is True


def test_start_releases_the_llm_client_when_the_run_raises(
    runner: CliRunner,
    releasing_orchestrator: type[ClientReleasingOrchestrator],
    tmp_path: Path,
) -> None:
    """A failing run still releases the client: the release lives in a finally."""
    releasing_orchestrator.error = RuntimeError("boom")

    result = runner.invoke(main, ["start", "build a thing", "--workspace", str(tmp_path)])

    assert result.exit_code == 1
    assert "boom" in result.output
    assert len(releasing_orchestrator.instances) == 1
    assert releasing_orchestrator.instances[0].client.closed is True


def test_status_prints_last_test_summary(runner: CliRunner, tmp_path: Path) -> None:
    """The status command surfaces the last test summary persisted in the state."""
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=2,
        last_passed=False,
        last_summary="3 tests failed: test_a, test_b, test_c",
        tasks=[TaskModel(id="t1", description="do the thing", status="failed")],
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "Last test:" in result.output
    assert "3 tests failed: test_a, test_b, test_c" in result.output


def test_start_plan_only_prints_plan_and_exits_zero(
    runner: CliRunner,
    fake_planner_agent: type[FakePlannerAgent],
    fake_orchestrator: type[FakeOrchestrator],
    tmp_path: Path,
) -> None:
    """--plan-only prints the plan and exits 0, no orchestrator, no state file."""
    result = runner.invoke(
        main, ["start", "build a thing", "--plan-only", "--workspace", str(tmp_path)]
    )

    assert result.exit_code == 0
    assert (
        "Plan only (dry run) - no tasks will be executed and no state will be written."
        in result.output
    )
    assert "Goal: build a thing" in result.output
    assert "Rationale: Test rationale" in result.output
    assert "Tasks (2):" in result.output
    assert "1  do thing" in result.output
    assert "files: furrow/cli/main.py" in result.output
    assert "depends on: (none)" in result.output
    assert "2  test it" in result.output
    assert "files: (none)" in result.output
    assert "depends on: 1" in result.output
    assert "Run summary" not in result.output
    # Orchestrator never instantiated
    assert fake_orchestrator.init_kwargs == {}
    # Planner called once with goal and empty context
    assert len(fake_planner_agent.calls) == 1
    assert fake_planner_agent.calls[0]["goal"] == "build a thing"
    assert fake_planner_agent.calls[0]["context"] == ""
    # Settings honoured and client released
    assert len(fake_planner_agent.instances) == 1
    assert fake_planner_agent.instances[0].settings is not None
    assert fake_planner_agent.instances[0].client.closed is True
    assert not (tmp_path / ".furrow" / "state.json").exists()


def test_start_dry_run_alias_same_as_plan_only(
    runner: CliRunner,
    fake_planner_agent: type[FakePlannerAgent],
    fake_orchestrator: type[FakeOrchestrator],
    tmp_path: Path,
) -> None:
    """--dry-run is an alias for --plan-only with identical behaviour."""
    result = runner.invoke(
        main, ["start", "build a thing", "--dry-run", "--workspace", str(tmp_path)]
    )

    assert result.exit_code == 0
    assert (
        "Plan only (dry run) - no tasks will be executed and no state will be written."
        in result.output
    )
    assert "Goal: build a thing" in result.output
    assert fake_orchestrator.init_kwargs == {}


def test_start_plan_only_planner_error_exits_one_releases_client(
    runner: CliRunner,
    fake_planner_agent: type[FakePlannerAgent],
    fake_orchestrator: type[FakeOrchestrator],
    tmp_path: Path,
) -> None:
    """Planner RuntimeError -> exit 1, 'Furrow failed: boom', client closed."""
    fake_planner_agent.error = RuntimeError("boom")

    result = runner.invoke(
        main, ["start", "build a thing", "--plan-only", "--workspace", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "Furrow failed: boom" in result.output
    assert fake_orchestrator.init_kwargs == {}
    assert len(fake_planner_agent.instances) == 1
    assert fake_planner_agent.instances[0].client.closed is True
    assert not (tmp_path / ".furrow" / "state.json").exists()


def test_start_plan_only_with_resume_rejected_before_planner(
    runner: CliRunner,
    fake_planner_agent: type[FakePlannerAgent],
    fake_orchestrator: type[FakeOrchestrator],
    tmp_path: Path,
) -> None:
    """--resume + --plan-only -> exit 1 'cannot be combined', planner unused."""
    # Write a state file so resume would otherwise work
    _write_state(tmp_path)

    result = runner.invoke(
        main, ["start", "build a thing", "--plan-only", "--resume", "--workspace", str(tmp_path)]
    )

    assert result.exit_code == 1
    assert "cannot be combined with --resume" in result.output
    # Planner never instantiated (no calls recorded)
    assert fake_planner_agent.calls == []
    assert fake_planner_agent.instances == []
    assert fake_orchestrator.init_kwargs == {}
    # Pre-existing state (written above via _write_state) is untouched
    assert (tmp_path / ".furrow" / "state.json").exists()


def test_start_plan_only_empty_tasks_prints_none_exits_zero(
    runner: CliRunner,
    fake_planner_agent: type[FakePlannerAgent],
    fake_orchestrator: type[FakeOrchestrator],
    tmp_path: Path,
) -> None:
    """Empty tasks Plan -> exit 0, 'Tasks (0)' and '(none)', no state."""
    fake_planner_agent.stub_plan = Plan(tasks=[], rationale="")

    result = runner.invoke(
        main, ["start", "build a thing", "--plan-only", "--workspace", str(tmp_path)]
    )

    assert result.exit_code == 0
    assert "Tasks (0):" in result.output
    assert "  (none)" in result.output
    assert (
        "Plan only (dry run) - no tasks will be executed and no state will be written."
        in result.output
    )
    assert fake_orchestrator.init_kwargs == {}
    assert not (tmp_path / ".furrow" / "state.json").exists()


def test_start_plan_only_prompts_for_goal_when_omitted(
    runner: CliRunner,
    fake_planner_agent: type[FakePlannerAgent],
    fake_orchestrator: type[FakeOrchestrator],
) -> None:
    """Omitted goal prompts; blank goal exits 1 'Goal cannot be empty.' planner not called."""
    # Test with input provided
    result = runner.invoke(main, ["start", "--plan-only"], input="build a thing\n")

    assert result.exit_code == 0
    assert "Enter your goal for Furrow" in result.output
    assert len(fake_planner_agent.calls) == 1
    assert fake_planner_agent.calls[0]["goal"] == "build a thing"
    assert fake_orchestrator.init_kwargs == {}


def test_start_plan_only_blank_goal_exits_one(
    runner: CliRunner,
    fake_planner_agent: type[FakePlannerAgent],
    fake_orchestrator: type[FakeOrchestrator],
) -> None:
    """Blank goal exits 1 'Goal cannot be empty.' planner not called."""
    result = runner.invoke(main, ["start", "   ", "--plan-only"])

    assert result.exit_code == 1
    assert "Goal cannot be empty." in result.output
    assert fake_planner_agent.calls == []
    assert fake_orchestrator.init_kwargs == {}


def test_start_plan_only_keyboard_interrupt_exits_zero(
    runner: CliRunner,
    fake_planner_agent: type[FakePlannerAgent],
    fake_orchestrator: type[FakeOrchestrator],
    tmp_path: Path,
) -> None:
    """KeyboardInterrupt -> exit 0 'Furrow stopped by user.' client closed."""
    fake_planner_agent.error = KeyboardInterrupt()

    result = runner.invoke(
        main, ["start", "build a thing", "--plan-only", "--workspace", str(tmp_path)]
    )

    assert result.exit_code == 0
    assert "Furrow stopped by user." in result.output
    assert fake_orchestrator.init_kwargs == {}
    assert len(fake_planner_agent.instances) == 1
    assert fake_planner_agent.instances[0].client.closed is True
    assert not (tmp_path / ".furrow" / "state.json").exists()


def test_help_lists_plan_only_and_dry_run(runner: CliRunner) -> None:
    """--help lists --plan-only and --dry-run flags."""
    result = runner.invoke(main, ["start", "--help"])

    assert result.exit_code == 0
    assert "--plan-only" in result.output
    assert "--dry-run" in result.output
    assert "Preview the planner task breakdown" in result.output
