"""Tests for the Furrow command line interface.

Nothing here may touch the network or start a real run: the orchestrator is
always replaced by :class:`FakeOrchestrator`.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, cast

import pytest
from click.testing import CliRunner

from furrow.cli.main import (
    _execute,
    _run_settings,
    _suppress_logging,
    history,
    main,
    status,
)
from furrow.config import RunResult, TaskModel, Usage
from furrow.core.state import HistoryEntry, RunState, StateStore
from furrow.logging import configure_logging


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
        plugins: Any = (),
    ) -> None:
        FakeOrchestrator.init_kwargs = {
            "goal": goal,
            "client": client,
            "settings": settings,
            "state_store": state_store,
            "event_bus": event_bus,
            "resume": resume,
            "quiet": quiet,
            "plugins": plugins,
        }
        self.goal = goal
        self.quiet = quiet
        self.plugins = plugins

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


class LoggingNoiseOrchestrator(FakeOrchestrator):
    """Fake orchestrator that emits a log line while a JSON run is active."""

    async def run(self) -> RunResult:
        logging.getLogger("furrow.test").warning("noisy log line")
        return await super().run()


class CorruptStateStore:
    """StateStore double whose load emits a warning and reports no state."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def exists(self) -> bool:
        return True

    def load(self) -> RunState | None:
        logging.getLogger("furrow.test").warning(
            "Ignoring corrupt state file %s", self.path
        )
        return None


@contextlib.contextmanager
def _captured_logging():
    """Route root logging to the current stdout and restore it afterwards."""
    root = logging.getLogger()
    saved_handlers = list(root.handlers)
    saved_level = root.level
    saved_disable = logging.root.manager.disable
    root.handlers.clear()
    root.setLevel(logging.NOTSET)
    logging.disable(logging.NOTSET)
    configure_logging("INFO")
    try:
        yield
    finally:
        root.handlers[:] = saved_handlers
        root.setLevel(saved_level)
        logging.disable(saved_disable)


def test_suppress_logging_drops_records(caplog: pytest.LogCaptureFixture) -> None:
    """The JSON helper prevents log records from reaching handlers."""
    with _suppress_logging():
        logging.getLogger("furrow.test").warning("dropped warning")
    assert "dropped warning" not in caplog.text


def test_start_json_suppresses_logging_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``start --json`` keeps stdout limited to the JSON object.

    Logging writes to stdout; a warning emitted during the run must not be
    prepended to the JSON payload.
    """
    monkeypatch.setattr("furrow.cli.main.Orchestrator", LoggingNoiseOrchestrator)
    with _captured_logging():
        with pytest.raises(SystemExit) as exc_info:
            _execute(
                "build a thing",
                _run_settings(workspace=tmp_path),
                False,
                as_json=True,
            )
        assert exc_info.value.code == 0
        output = capsys.readouterr().out
    assert "noisy log line" not in output
    payload = json.loads(output)
    assert payload["passed"] is True


def test_status_json_suppresses_corrupt_state_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``status --json`` stays pure JSON even when the state file is corrupt."""
    monkeypatch.setattr("furrow.cli.main.StateStore", CorruptStateStore)
    with _captured_logging():
        status.callback(workspace=tmp_path, as_json=True)
        output = capsys.readouterr().out
    assert "Ignoring corrupt state file" not in output
    assert json.loads(output) == {"state": None}


def test_history_json_suppresses_corrupt_state_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``history --json`` stays pure JSON even when the state file is corrupt."""
    monkeypatch.setattr("furrow.cli.main.StateStore", CorruptStateStore)
    with _captured_logging():
        history.callback(workspace=tmp_path, limit=10, as_json=True)
        output = capsys.readouterr().out
    assert "Ignoring corrupt state file" not in output
    assert json.loads(output) == {"state": None}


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


def test_status_json_includes_the_persisted_error(runner: CliRunner, tmp_path: Path) -> None:
    """``status --json`` exposes the explicitly persisted hard error."""
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=1,
        stopped_reason="planner failed: boom",
        error="planner failed: boom",
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["state"]["error"] == "planner failed: boom"
    assert payload["state"]["stopped_reason"] == "planner failed: boom"


def test_status_human_legacy_error_is_inferred_from_stopped_reason(
    runner: CliRunner, tmp_path: Path
) -> None:
    """Older state files without an ``error`` field still report a hard error."""
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=1,
        stopped_reason="tester failed: boom",
    )
    state_path = tmp_path / ".furrow" / "state.json"
    StateStore(state_path).save(state)
    # Simulate a state file written before the explicit ``error`` field existed.
    raw = json.loads(state_path.read_text(encoding="utf-8"))
    raw.pop("error", None)
    state_path.write_text(json.dumps(raw), encoding="utf-8")

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "Error: tester failed: boom" in result.output


def test_status_prefers_the_explicit_error_over_a_benign_stopped_reason(
    runner: CliRunner, tmp_path: Path
) -> None:
    """An explicit hard error outranks a benign stopped reason."""
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=1,
        stopped_reason="goal complete",
        error="planner failed: boom",
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "Error: planner failed: boom" in result.output
    assert "ERROR - run stopped with an error." in result.output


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


def test_status_corrupt_state_warns_instead_of_missing(
    runner: CliRunner, tmp_path: Path
) -> None:
    """A present but unreadable state file reports corruption, not absence.

    Exit stays 0 and the output must not claim "no state found".
    """
    state_path = tmp_path / ".furrow" / "state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text("{ this is not valid json", encoding="utf-8")

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "could not be read" in result.output
    assert "corrupt" in result.output.lower()
    assert "No furrow run state found" not in result.output


def test_status_json_corrupt_state_stays_null(
    runner: CliRunner, tmp_path: Path
) -> None:
    """``status --json`` keeps the ``{"state": null}`` shape for a corrupt file."""
    state_path = tmp_path / ".furrow" / "state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text("{ not valid json", encoding="utf-8")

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


def test_reset_is_idempotent(runner: CliRunner, tmp_path: Path) -> None:
    """Resetting twice succeeds: the second call simply reports no state."""
    _write_state(tmp_path)

    first = runner.invoke(main, ["reset", "--workspace", str(tmp_path)])
    assert first.exit_code == 0
    assert "Cleared" in first.output

    second = runner.invoke(main, ["reset", "--workspace", str(tmp_path)])
    assert second.exit_code == 0
    assert "No furrow run state found." in second.output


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


def test_start_resume_ignores_typed_goal_uses_persisted_goal(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    """``start --resume "typed goal"`` runs with the persisted goal, matching
    `furrow resume`, instead of silently using the typed goal."""
    _write_state(tmp_path)  # goal/original_goal = "ship it"

    result = runner.invoke(
        main, ["start", "--resume", "typed goal", "--workspace", str(tmp_path)]
    )

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["resume"] is True
    assert fake_orchestrator.init_kwargs["goal"] == "ship it"
    assert fake_orchestrator.init_kwargs["goal"] != "typed goal"


def test_start_resume_without_goal_uses_persisted_goal(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    """``start --resume`` with no goal still runs via the persisted goal."""
    _write_state(tmp_path)

    result = runner.invoke(main, ["start", "--resume", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["resume"] is True
    assert fake_orchestrator.init_kwargs["goal"] == "ship it"


def test_start_resume_without_state_errors(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    """``start --resume`` with no saved state errors instead of starting fresh."""
    result = runner.invoke(
        main, ["start", "--resume", "some goal", "--workspace", str(tmp_path)]
    )

    assert result.exit_code != 0
    assert "No furrow run state found to resume." in result.output
    # No run was started.
    assert fake_orchestrator.init_kwargs == {}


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


def test_start_max_cost_reaches_the_run_settings(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    result = runner.invoke(
        main,
        ["start", "build a thing", "--max-cost", "1.25", "--workspace", str(tmp_path)],
    )

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["settings"].max_cost_usd == 1.25


def test_start_max_cost_zero_rejected(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    result = runner.invoke(main, ["start", "build a thing", "--max-cost", "0"])

    assert result.exit_code != 0
    assert fake_orchestrator.init_kwargs == {}, "no run may start"


def test_start_max_cost_usd_alias_reaches_the_run_settings(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    """``--max-cost-usd`` is accepted as an alias for ``--max-cost``."""
    result = runner.invoke(
        main,
        ["start", "build a thing", "--max-cost-usd", "2.5", "--workspace", str(tmp_path)],
    )

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["settings"].max_cost_usd == 2.5


def test_resume_max_cost_reaches_the_run_settings(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    _write_state(tmp_path)

    result = runner.invoke(
        main, ["resume", "--workspace", str(tmp_path), "--max-cost", "3"]
    )

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["settings"].max_cost_usd == 3


def test_web_passes_host_and_port_to_the_server(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, int]] = []

    def fake_run(host: str, port: int) -> None:
        calls.append((host, port))

    monkeypatch.setattr("furrow.web.server.run", fake_run)

    result = runner.invoke(main, ["web", "--host", "0.0.0.0", "--port", "9090"])

    assert result.exit_code == 0
    assert calls == [("0.0.0.0", 9090)]


def test_web_defaults_host_and_port(
    runner: CliRunner, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, int]] = []

    def fake_run(host: str, port: int) -> None:
        calls.append((host, port))

    monkeypatch.setattr("furrow.web.server.run", fake_run)

    result = runner.invoke(main, ["web"])

    assert result.exit_code == 0
    assert calls == [("127.0.0.1", 8000)]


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


def test_start_worker_model_overrides_only_the_worker(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    from furrow.config import settings as global_settings

    model_before = global_settings.model
    planner_before = global_settings.planner_model
    worker_before = global_settings.worker_model
    tester_before = global_settings.tester_model

    result = runner.invoke(
        main, ["start", "build a thing", "--worker-model", "worker-x"]
    )

    assert result.exit_code == 0
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.model == global_settings.model
    assert run_settings.planner_model == global_settings.planner_model
    assert run_settings.worker_model == "worker-x"
    assert run_settings.tester_model == global_settings.tester_model
    # The global settings object must not be mutated by a single run.
    assert global_settings.model == model_before
    assert global_settings.planner_model == planner_before
    assert global_settings.worker_model == worker_before
    assert global_settings.tester_model == tester_before


def test_start_planner_model_overrides_only_the_planner(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    from furrow.config import settings as global_settings

    model_before = global_settings.model
    planner_before = global_settings.planner_model
    worker_before = global_settings.worker_model
    tester_before = global_settings.tester_model

    result = runner.invoke(
        main, ["start", "build a thing", "--planner-model", "planner-x"]
    )

    assert result.exit_code == 0
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.model == global_settings.model
    assert run_settings.planner_model == "planner-x"
    assert run_settings.worker_model == global_settings.worker_model
    assert run_settings.tester_model == global_settings.tester_model
    # The global settings object must not be mutated by a single run.
    assert global_settings.model == model_before
    assert global_settings.planner_model == planner_before
    assert global_settings.worker_model == worker_before
    assert global_settings.tester_model == tester_before


def test_start_tester_model_overrides_only_the_tester(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    from furrow.config import settings as global_settings

    model_before = global_settings.model
    planner_before = global_settings.planner_model
    worker_before = global_settings.worker_model
    tester_before = global_settings.tester_model

    result = runner.invoke(
        main, ["start", "build a thing", "--tester-model", "tester-x"]
    )

    assert result.exit_code == 0
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.model == global_settings.model
    assert run_settings.planner_model == global_settings.planner_model
    assert run_settings.worker_model == global_settings.worker_model
    assert run_settings.tester_model == "tester-x"
    # The global settings object must not be mutated by a single run.
    assert global_settings.model == model_before
    assert global_settings.planner_model == planner_before
    assert global_settings.worker_model == worker_before
    assert global_settings.tester_model == tester_before


def test_start_per_role_model_wins_over_global_model(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """``--model A --worker-model B`` yields planner=A, worker=B, tester=A."""
    from furrow.config import settings as global_settings

    result = runner.invoke(
        main, ["start", "build a thing", "--model", "all-x", "--worker-model", "worker-x"]
    )

    assert result.exit_code == 0
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.model == "all-x"
    assert run_settings.planner_model == "all-x"
    assert run_settings.worker_model == "worker-x"
    assert run_settings.tester_model == "all-x"
    # The global settings object must not be mutated by a single run.
    assert global_settings.model != "all-x"
    assert global_settings.planner_model != "all-x"
    assert global_settings.worker_model != "worker-x"
    assert global_settings.tester_model != "all-x"


def test_start_test_command_flag_sets_the_test_command(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """``--test-command`` reaches the run settings and leaves global settings alone."""
    from furrow.config import settings as global_settings

    before = global_settings.test_command

    result = runner.invoke(main, ["start", "build a thing", "--test-command", "pytest -x -q"])

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["settings"].test_command == "pytest -x -q"
    # The global settings object must not be mutated by a single run.
    assert global_settings.test_command == before


def test_resume_test_command_flag_sets_the_test_command(
    runner: CliRunner,
    fake_orchestrator: type[FakeOrchestrator],
    tmp_path: Path,
) -> None:
    """``furrow resume --test-command`` applies the override to the resumed run."""
    from furrow.config import settings as global_settings

    _write_state(tmp_path)
    before = global_settings.test_command

    result = runner.invoke(
        main, ["resume", "--workspace", str(tmp_path), "--test-command", "npm test"]
    )

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["resume"] is True
    assert fake_orchestrator.init_kwargs["settings"].test_command == "npm test"
    # The global settings object must not be mutated by a single run.
    assert global_settings.test_command == before


def test_start_empty_test_command_means_auto_detect(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An empty ``--test-command`` is treated as "no explicit command" (None)."""
    monkeypatch.delenv("FURROW_TEST_COMMAND", raising=False)

    result = runner.invoke(main, ["start", "build a thing", "--test-command", ""])

    assert result.exit_code == 0
    assert not fake_orchestrator.init_kwargs["settings"].test_command


def test_start_help_documents_test_command(runner: CliRunner) -> None:
    result = runner.invoke(main, ["start", "--help"])

    assert result.exit_code == 0
    assert "--test-command" in result.output
    assert "test command" in result.output.lower()


def test_resume_help_documents_test_command(runner: CliRunner) -> None:
    result = runner.invoke(main, ["resume", "--help"])

    assert result.exit_code == 0
    assert "--test-command" in result.output


def test_version_flag_prints_version_and_exits_zero(runner: CliRunner) -> None:
    """``furrow --version`` prints the package version and exits with status 0."""
    result = runner.invoke(main, ["--version"])

    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_version_flag_listed_in_help_output(runner: CliRunner) -> None:
    """``--version`` shows up in ``furrow --help`` output."""
    result = runner.invoke(main, ["--help"])

    assert result.exit_code == 0
    assert "--version" in result.output


def test_resume_accepts_per_role_model_flags(
    runner: CliRunner, fake_orchestrator: type[FakeOrchestrator], tmp_path: Path
) -> None:
    """`furrow resume --worker-model` applies the override to the run settings."""
    from furrow.config import settings as global_settings

    _write_state(tmp_path)

    planner_before = global_settings.planner_model
    worker_before = global_settings.worker_model
    tester_before = global_settings.tester_model

    result = runner.invoke(
        main,
        ["resume", "--workspace", str(tmp_path), "--worker-model", "worker-x"],
    )

    assert result.exit_code == 0
    assert fake_orchestrator.init_kwargs["resume"] is True
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.model == global_settings.model
    assert run_settings.planner_model == planner_before
    assert run_settings.worker_model == "worker-x"
    assert run_settings.tester_model == tester_before
    # The global settings object must not be mutated by a single run.
    assert global_settings.planner_model == planner_before
    assert global_settings.worker_model == worker_before
    assert global_settings.tester_model == tester_before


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


def test_start_blank_goal_json(runner, fake_orchestrator):
    result = runner.invoke(main, ["start", "   ", "--json"])
    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["error"] == "Goal cannot be empty."
    assert fake_orchestrator.init_kwargs == {}


def test_start_invalid_plugin_json(runner, fake_orchestrator):
    result = runner.invoke(
        main, ["start", "build a thing", "--json", "--plugin", "does_not_exist_module_xyz"]
    )
    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["error"].startswith("Invalid plugin:")
    assert fake_orchestrator.init_kwargs == {}


def test_resume_no_state_json(runner, tmp_path):
    result = runner.invoke(main, ["resume", "--json", "--workspace", str(tmp_path)])
    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["error"] == "No furrow run state found to resume."


def test_start_invalid_settings_json(runner, fake_orchestrator, monkeypatch):
    # 1e999 passes click FloatRange but Settings rejects non-finite.
    result = runner.invoke(main, ["start", "build a thing", "--json", "--max-cost", "1e999"])
    if result.exit_code == 0:
        # fallback: monkeypatch _run_settings to raise ValidationError
        from pydantic import ValidationError

        import furrow.cli.main as m
        def raise_ve(*a, **k):
            raise ValidationError.from_exception_data("Settings", [])
        monkeypatch.setattr(m, "_run_settings", raise_ve)
        result = runner.invoke(main, ["start", "build a thing", "--json"])
    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["error"].startswith("Invalid settings:")
    assert fake_orchestrator.init_kwargs == {}


def test_execute_unexpected_exception_json(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(
        "furrow.cli.main.Orchestrator",
        FakeOrchestrator
        if False
        else __import__("furrow.cli.main", fromlist=["Orchestrator"]).Orchestrator,
    )
    # Use FakeOrchestrator via import
    from tests.test_cli import FakeOrchestrator as FO
    monkeypatch.setattr("furrow.cli.main.Orchestrator", FO)
    FO.init_kwargs = {}
    FO.error = RuntimeError("boom")
    FO.result = None
    with pytest.raises(SystemExit) as exc_info:
        _execute("build a thing", _run_settings(workspace=tmp_path), False, as_json=True)
    assert exc_info.value.code == 1
    output = capsys.readouterr().out
    payload = json.loads(output)
    assert payload["error"] == "Furrow failed: boom"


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
        plugins: Any = (),
    ) -> None:
        ClientReleasingOrchestrator.instances.append(self)
        self.goal = goal
        self.quiet = quiet
        self.plugins = plugins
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
    assert "  Error: " not in result.output


def test_status_prints_explicit_error_line_for_hard_error(
    runner: CliRunner, tmp_path: Path
) -> None:
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=1,
        stopped_reason="tester failed: boom",
        last_passed=None,
        last_skipped=False,
        last_summary="",
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "  Error: tester failed: boom" in result.output
    assert "ERROR - run stopped with an error." in result.output
    assert "Stopped reason: tester failed: boom" in result.output


@pytest.mark.parametrize(
    "prefix",
    ["plan rejected: ", "planner failed: ", "execute failed: ", "tester failed: "],
    ids=["plan_rejected", "planner_failed", "execute_failed", "tester_failed"],
)
def test_status_prints_error_line_for_each_hard_error_prefix(
    runner: CliRunner, tmp_path: Path, prefix: str
) -> None:
    reason = prefix + "boom"
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=1,
        stopped_reason=reason,
        last_passed=None,
        last_skipped=False,
        last_summary="",
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert "  Error: " + reason in result.output


def _make_history_state(n: int, *, tests_passed_pattern: bool = True) -> RunState:
    history = []
    for i in range(1, n + 1):
        history.append(
            HistoryEntry(
                cycle=i,
                goal=f"goal {i}",
                test_summary=f"summary {i}",
                tests_passed=(i % 2 == 0) if tests_passed_pattern else None,
                task_summaries=[f"task summary {i}"],
                usage=Usage(
                    calls=i,
                    total_tokens=i * 10,
                    input_tokens=i * 5,
                    output_tokens=i * 5,
                    cost_usd=0.001,
                ),
            )
        )
    return RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=n,
        history=history,
    )


def test_history_without_state(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(main, ["history", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "No furrow run state found" in result.output


def test_history_json_without_state(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(main, ["history", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert set(payload) == {"state"}
    assert payload["state"] is None


def test_history_prints_recent_cycles_newest_first_and_respects_limit(
    runner: CliRunner, tmp_path: Path
) -> None:
    state = _make_history_state(5)
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["history", "--workspace", str(tmp_path), "--limit", "3"])

    assert result.exit_code == 0
    assert "Cycle 5" in result.output
    assert "Cycle 4" in result.output
    assert "Cycle 3" in result.output
    assert "Cycle 2" not in result.output
    assert "Cycle 1 " not in result.output
    assert "PASSED" in result.output
    assert "FAILED" in result.output


def test_history_defaults_to_ten_cycles(runner: CliRunner, tmp_path: Path) -> None:
    state = _make_history_state(12)
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["history", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "Cycle 11" in result.output
    assert "  Cycle 1 (" not in result.output


def test_history_json_output_is_valid_json(runner: CliRunner, tmp_path: Path) -> None:
    state = _make_history_state(5)
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["history", "--json", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert set(payload) == {"state"}
    assert payload["state"]["cycles"] == state.cycles
    hist = payload["state"]["history"]
    assert isinstance(hist, list) and len(hist) > 0
    assert {e["cycle"] for e in hist} == {1, 2, 3, 4, 5}


def test_history_corrupt_state_warns_instead_of_missing(
    runner: CliRunner, tmp_path: Path
) -> None:
    state_path = tmp_path / ".furrow" / "state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text("{ this is not valid json", encoding="utf-8")

    result = runner.invoke(main, ["history", "--workspace", str(tmp_path)])
    assert "could not be read" in result.output
    assert "No furrow run state found" not in result.output

    result2 = runner.invoke(main, ["history", "--json", "--workspace", str(tmp_path)])
    payload = json.loads(result2.output)
    assert payload == {"state": None}


def test_history_reports_empty_history(runner: CliRunner, tmp_path: Path) -> None:
    state = RunState(goal="ship it", original_goal="ship it", cycles=0, history=[])
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["history", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "No cycle history recorded yet." in result.output


def test_status_shows_task_attempts_and_error(runner: CliRunner, tmp_path: Path) -> None:
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=2,
        tasks=[
            TaskModel(
                id="t1",
                description="do the thing",
                status="completed",
                attempts=3,
                error="boom",
                files_changed=["furrow/core/orchestrator.py"],
            )
        ],
    )
    StateStore(tmp_path / ".furrow" / "state.json").save(state)

    result = runner.invoke(main, ["status", "--workspace", str(tmp_path)])

    assert result.exit_code == 0
    assert "[attempts: 3]" in result.output
    assert "error: boom" in result.output
    assert "[furrow/core/orchestrator.py]" in result.output
