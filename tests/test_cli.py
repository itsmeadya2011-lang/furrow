"""Tests for the Furrow command line interface.

Nothing here may touch the network or start a real run: the orchestrator is
always replaced by :class:`FakeOrchestrator`.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import pytest
from click.testing import CliRunner

from furrow.cli.main import _execute, _run_settings, main
from furrow.config import RunResult, TaskModel, Usage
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
        quiet: bool = False,
    ) -> None:
        FakeOrchestrator.init_kwargs = {
            "goal": goal,
            "client": client,
            "settings": settings,
            "state_store": state_store,
            "event_bus": event_bus,
            "resume": resume,
            "quiet": quiet,
        }
        self.goal = goal
        self.quiet = quiet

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


def test_status_json_output_is_valid_json(runner: CliRunner, tmp_path: Path) -> None:
    """``status --json`` prints a single JSON object with the persisted state."""
    _write_state(tmp_path)

    result = runner.invoke(main, ["status", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert set(payload) == {"state"}
    assert payload["state"] is not None
    assert payload["state"]["original_goal"] == "ship it"
    assert payload["state"]["cycles"] == 2
    assert payload["state"]["tasks"][0]["id"] == "t1"


def test_status_json_without_state(runner: CliRunner, tmp_path: Path) -> None:
    """``status --json`` with no run still prints valid JSON with a null state."""
    result = runner.invoke(main, ["status", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert json.loads(result.output) == {"state": None}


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


def test_resume_accepts_model_and_applies_it(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    """`furrow resume --model` overrides the planner/worker/tester models."""
    _write_state(tmp_path)

    result = runner.invoke(
        main, ["resume", "--workspace", str(tmp_path), "--model", "test-model"]
    )

    assert result.exit_code == 0
    settings = fake_orchestrator.init_kwargs["settings"]
    assert settings.planner_model == "test-model"
    assert settings.worker_model == "test-model"
    assert settings.tester_model == "test-model"


def test_start_json_emits_json_for_passing_run(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """``start --json`` prints pure JSON (no summary) and exits 0 for a passing run."""
    fake_orchestrator.result = _make_result(
        passed=True,
        cycles=2,
        tasks_completed=2,
        tests_run=3,
        stopped_reason="goal complete",
    )

    result = runner.invoke(main, ["start", "build a thing", "--json"])

    assert result.exit_code == 0
    assert "Run summary" not in result.output
    payload = json.loads(result.output)
    assert payload["passed"] is True
    assert payload["cycles"] == 2
    assert payload["tasks_completed"] == 2
    assert payload["stopped_reason"] == "goal complete"


def test_start_json_emits_json_for_failing_run(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """``start --json`` prints valid JSON with passed=false and exits 1 for a failing run."""
    fake_orchestrator.result = _make_result(
        passed=False, cycles=1, tasks_completed=0, tests_run=5
    )

    result = runner.invoke(main, ["start", "build a thing", "--json"])

    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["passed"] is False


def test_start_json_emits_json_containing_error(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """``start --json`` prints valid JSON containing the error and exits 1."""
    fake_orchestrator.result = RunResult(
        passed=False,
        cycles=1,
        tasks_completed=0,
        summary="stopped: planner failed: boom",
        stopped_reason="planner failed: boom",
        error="planner failed: boom",
    )

    result = runner.invoke(main, ["start", "build a thing", "--json"])

    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["error"] == "planner failed: boom"


def test_resume_json_emits_valid_json(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    """``resume --json`` prints valid JSON for a persisted run and propagates quiet."""
    _write_state(tmp_path)
    fake_orchestrator.result = _make_result(
        passed=True, cycles=2, tasks_completed=2, tests_run=3
    )

    result = runner.invoke(main, ["resume", "--workspace", str(tmp_path), "--json"])

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["resume"] is True
    assert fake_orchestrator.init_kwargs["quiet"] is True
    payload = json.loads(result.output)
    assert payload["passed"] is True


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


def test_start_exits_nonzero_when_the_run_reported_an_error(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A hard run error (e.g. a rejected plan) exits 1 even when no tests ran."""
    fake_orchestrator.result = RunResult(
        passed=False,
        cycles=1,
        tasks_completed=0,
        summary="stopped: plan rejected: dependency cycle",
        stopped_reason="plan rejected: dependency cycle",
        error="plan rejected: dependency cycle",
    )

    result = runner.invoke(main, ["start", "build a thing"])

    assert result.exit_code == 1
    assert "Error: plan rejected: dependency cycle" in result.output


def test_summary_reports_error_not_passed_when_a_later_cycle_fails(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A hard error after a passing cycle must not leave the verdict as PASSED."""
    fake_orchestrator.result = RunResult(
        passed=True,  # an earlier cycle passed, but the run then errored out
        cycles=2,
        tasks_completed=1,
        summary="stopped: planner failed: boom",
        stopped_reason="planner failed: boom",
        error="planner failed: boom",
    )

    result = runner.invoke(main, ["start", "build a thing"])

    assert result.exit_code == 1
    assert "PASSED" not in result.output
    assert "ERROR" in result.output
    assert "Error: planner failed: boom" in result.output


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


def test_start_model_propagates_to_all_agent_models(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    from furrow.config import settings as global_settings

    model_before = global_settings.model
    planner_before = global_settings.planner_model
    worker_before = global_settings.worker_model
    tester_before = global_settings.tester_model

    result = runner.invoke(main, ["start", "build a thing", "--model", "claude-opus-4-0"])

    assert result.exit_code == 0
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.model == "claude-opus-4-0"
    assert run_settings.planner_model == "claude-opus-4-0"
    assert run_settings.worker_model == "claude-opus-4-0"
    assert run_settings.tester_model == "claude-opus-4-0"
    # The global settings object must not be mutated.
    assert global_settings.model == model_before
    assert global_settings.planner_model == planner_before
    assert global_settings.worker_model == worker_before
    assert global_settings.tester_model == tester_before


def test_start_without_model_keeps_agent_defaults(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    from furrow.config import settings as global_settings

    result = runner.invoke(main, ["start", "build a thing"])

    assert result.exit_code == 0
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.model == global_settings.model
    assert run_settings.planner_model == global_settings.planner_model
    assert run_settings.worker_model == global_settings.worker_model
    assert run_settings.tester_model == global_settings.tester_model


@pytest.mark.parametrize(
    ("flag", "help_fragment"),
    [
        ("--max-retries", "transient LLM errors"),
        ("--max-task-retries", "before it is marked failed"),
        ("--model", "also the planner, worker and tester models"),
    ],
)
def test_help_text_describes_retry_and_model_semantics(
    runner: CliRunner, flag: str, help_fragment: str
) -> None:
    """The help text states what each option actually controls."""
    result = runner.invoke(main, ["start", "--help"])

    assert result.exit_code == 0
    output = " ".join(result.output.split())
    assert flag in output
    assert help_fragment in output


_START_TUNING_FLAGS = [
    ("--max-parallel-tasks", "7", "max_parallel_tasks", 7),
    ("--max-worker-iterations", "3", "max_worker_iterations", 3),
    ("--max-retries", "5", "max_retries", 5),
    ("--max-task-retries", "2", "max_task_retries", 2),
    ("--request-timeout", "90.5", "request_timeout", 90.5),
    ("--command-timeout", "60.0", "command_timeout", 60.0),
    ("--test-timeout", "120.0", "test_timeout", 120.0),
    ("--max-tokens", "8192", "max_tokens", 8192),
]


@pytest.mark.parametrize(("flag", "value", "field", "expected"), _START_TUNING_FLAGS)
def test_start_tuning_flags_reach_settings(
    runner: CliRunner,
    fake_orchestrator: type[FakeOrchestrator],
    tmp_path: Path,
    flag: str,
    value: str,
    field: str,
    expected: Any,
) -> None:
    from furrow.config import settings as global_settings

    before = getattr(global_settings, field)

    result = runner.invoke(
        main, ["start", "build a thing", "--workspace", str(tmp_path), flag, value]
    )

    assert result.exit_code == 0
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert getattr(run_settings, field) == expected
    # The global settings must not be mutated by a single run.
    assert getattr(global_settings, field) == before


@pytest.mark.parametrize(("flag", "value", "field", "expected"), _START_TUNING_FLAGS)
def test_resume_tuning_flags_reach_settings(
    runner: CliRunner,
    fake_orchestrator: type[FakeOrchestrator],
    tmp_path: Path,
    flag: str,
    value: str,
    field: str,
    expected: Any,
) -> None:
    from furrow.config import settings as global_settings

    _write_state(tmp_path)
    before = getattr(global_settings, field)

    result = runner.invoke(main, ["resume", "--workspace", str(tmp_path), flag, value])

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["resume"] is True
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert getattr(run_settings, field) == expected
    # The global settings must not be mutated by a single run.
    assert getattr(global_settings, field) == before


_START_OUT_OF_RANGE_FLAGS = [
    ("--max-parallel-tasks", "0"),
    ("--max-parallel-tasks", "-3"),
    ("--max-worker-iterations", "0"),
    ("--max-worker-iterations", "-1"),
    ("--max-retries", "-1"),
    ("--max-task-retries", "-1"),
    ("--request-timeout", "0"),
    ("--request-timeout", "-5.0"),
    ("--command-timeout", "0"),
    ("--test-timeout", "-0.5"),
    ("--max-tokens", "0"),
    ("--max-tokens", "-16"),
]


@pytest.mark.parametrize(("flag", "value"), _START_OUT_OF_RANGE_FLAGS)
def test_start_rejects_out_of_range_tuning_flags(
    runner: CliRunner,
    fake_orchestrator: type[FakeOrchestrator],
    flag: str,
    value: str,
) -> None:
    result = runner.invoke(main, ["start", "build a thing", flag, value])

    assert result.exit_code != 0
    # No run was started.
    assert fake_orchestrator.init_kwargs == {}


@pytest.mark.parametrize(("flag", "value"), _START_OUT_OF_RANGE_FLAGS)
def test_resume_rejects_out_of_range_tuning_flags(
    runner: CliRunner,
    fake_orchestrator: type[FakeOrchestrator],
    tmp_path: Path,
    flag: str,
    value: str,
) -> None:
    _write_state(tmp_path)

    result = runner.invoke(main, ["resume", "--workspace", str(tmp_path), flag, value])

    assert result.exit_code != 0
    # No run was started.
    assert fake_orchestrator.init_kwargs == {}


def test_run_settings_rejects_out_of_range_value_directly() -> None:
    """_run_settings validates via pydantic and never mutates the global settings."""
    from pydantic import ValidationError

    from furrow.cli.main import _run_settings
    from furrow.config import settings as global_settings

    before = global_settings.max_parallel_tasks

    with pytest.raises(ValidationError):
        _run_settings(max_parallel_tasks=0)

    assert global_settings.max_parallel_tasks == before


def test_start_stops_gracefully_on_keyboard_interrupt(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    fake_orchestrator.error = KeyboardInterrupt()

    result = runner.invoke(main, ["start", "build a thing"])

    assert result.exit_code == 0
    assert "Furrow stopped by user." in result.output


def test_execute_handles_cancelled_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """A cancelled run prints a friendly message and exits 1, not a traceback."""

    async def cancel(_orchestrator: Any) -> RunResult:
        raise asyncio.CancelledError()

    monkeypatch.setattr("furrow.cli.main._run_and_release", cancel)

    with pytest.raises(SystemExit) as exc_info:
        _execute("build a thing", _run_settings(workspace=tmp_path), False)

    assert exc_info.value.code == 1
    output = capsys.readouterr().out
    assert "Furrow stopped: run cancelled." in output
    assert "Traceback" not in output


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
        quiet: bool = False,
    ) -> None:
        ClientReleasingOrchestrator.instances.append(self)
        self.goal = goal
        self.quiet = quiet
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


def test_status_reports_a_persisted_hard_error(runner: CliRunner, tmp_path: Path) -> None:
    """A rejected plan / planner failure persisted in the state must be shown
    as an error, not as "NOT RUN - no tests were executed."."""
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=0,
        stopped_reason="plan rejected: dependency cycle",
        last_passed=None,
        last_skipped=False,
        last_summary="",
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "ERROR - run stopped with an error." in result.output
    assert "plan rejected: dependency cycle" in result.output
    assert "NOT RUN" not in result.output


def test_status_does_not_treat_a_benign_stop_reason_as_an_error(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Benign stop reasons are printed but must not turn the result into ERROR."""
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=2,
        stopped_reason="max_cycles reached",
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert "ERROR" not in result.output
    assert "Stopped reason: max_cycles reached" in result.output


def test_history_without_state(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(main, ["history", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "No furrow run state found" in result.output


def test_history_without_state_json(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(main, ["history", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload == {"history": None}


def test_history_with_state(runner: CliRunner, tmp_path: Path) -> None:
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=2,
        history=[
            HistoryEntry(
                cycle=1,
                goal="ship it",
                plan_rationale="add auth module",
                task_summaries=["t1: implement auth (completed)"],
                tests_passed=True,
                test_summary="5 passed",
                timestamp="2026-01-01T00:00:00+00:00",
                usage=Usage(input_tokens=1000, output_tokens=500, calls=2),
            ),
            HistoryEntry(
                cycle=2,
                goal="ship it",
                plan_rationale="add tests",
                task_summaries=["t2: write tests (completed)"],
                tests_passed=True,
                test_summary="8 passed",
                timestamp="2026-01-01T00:05:00+00:00",
                usage=Usage(input_tokens=800, output_tokens=400, calls=1),
            ),
        ],
        usage=Usage(input_tokens=1800, output_tokens=900, calls=3),
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["history", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "Furrow cycle history" in result.output
    assert "Goal: ship it" in result.output
    assert "Cycles: 2" in result.output
    assert "Cycle 1: add auth module" in result.output
    assert "Cycle 2: add tests" in result.output
    assert "Tests: passed" in result.output
    assert "5 passed" in result.output
    assert "8 passed" in result.output
    assert "LLM usage:" in result.output
    assert "2 calls" in result.output
    assert "1 calls" in result.output


def test_history_with_empty_history(runner: CliRunner, tmp_path: Path) -> None:
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=1,
        history=[],
        usage=Usage(),
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["history", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "No cycle history recorded yet" in result.output


def test_history_json_output(runner: CliRunner, tmp_path: Path) -> None:
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=2,
        history=[
            HistoryEntry(
                cycle=1,
                goal="ship it",
                plan_rationale="add auth module",
                task_summaries=["t1: implement auth (completed)"],
                tests_passed=True,
                test_summary="5 passed",
                timestamp="2026-01-01T00:00:00+00:00",
                usage=Usage(input_tokens=1000, output_tokens=500, calls=2),
            ),
        ],
        usage=Usage(input_tokens=1800, output_tokens=900, calls=3),
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["history", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert "history" in payload
    assert len(payload["history"]) == 1
    assert payload["history"][0]["cycle"] == 1
    assert payload["history"][0]["plan_rationale"] == "add auth module"
    assert payload["history"][0]["tests_passed"] is True
    assert payload["history"][0]["test_summary"] == "5 passed"
