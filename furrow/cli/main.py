"""Command line interface for Furrow.

Commands:
    furrow start "<goal>"  start (or resume) an agent run against a goal
    furrow status          show the persisted state of the last run
    furrow resume          continue the persisted run
    furrow web             serve the web UI
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import click
from pydantic import ValidationError

from furrow.config import RunResult, Settings, settings
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import RunState, StateStore
from furrow.llm import release_client
from furrow.logging import configure_logging

WORKSPACE_HELP = "Project directory the agent works in."
MAX_CYCLES_HELP = "Maximum number of cycles (0 = unlimited)."

MAX_PARALLEL_TASKS_HELP = "Maximum number of tasks executed in parallel (>= 1)."
MAX_WORKER_ITERATIONS_HELP = "Maximum worker iterations per task (>= 1)."
MAX_RETRIES_HELP = "Maximum retries for transient LLM errors (>= 0)."
MAX_TASK_RETRIES_HELP = "Maximum times a failed task is retried before it is marked failed (>= 0)."
REQUEST_TIMEOUT_HELP = "LLM request timeout in seconds (> 0)."
COMMAND_TIMEOUT_HELP = "Worker command timeout in seconds (> 0)."
TEST_TIMEOUT_HELP = "Test command timeout in seconds (> 0)."
MAX_TOKENS_HELP = "Maximum tokens per LLM response (>= 1)."


def _run_settings(
    model: str | None = None,
    max_cycles: int | None = None,
    workspace: Path | None = None,
    *,
    max_parallel_tasks: int | None = None,
    max_worker_iterations: int | None = None,
    max_retries: int | None = None,
    max_task_retries: int | None = None,
    request_timeout: float | None = None,
    command_timeout: float | None = None,
    test_timeout: float | None = None,
    max_tokens: int | None = None,
) -> Settings:
    """Return a validated copy of the global settings with the given overrides applied.

    The module level ``settings`` object is never mutated: a fresh validated
    instance is constructed for this run only. A provided ``model`` overrides
    ``planner_model``, ``worker_model`` and ``tester_model`` as well as
    ``model`` itself, so the `--model` flag actually reaches the agents.
    """
    updates: dict[str, Any] = {}
    if model is not None:
        updates["model"] = model
        updates["planner_model"] = model
        updates["worker_model"] = model
        updates["tester_model"] = model
    if max_cycles is not None:
        updates["max_cycles"] = max_cycles
    if workspace is not None:
        updates["workspace"] = Path(workspace)
    if max_parallel_tasks is not None:
        updates["max_parallel_tasks"] = max_parallel_tasks
    if max_worker_iterations is not None:
        updates["max_worker_iterations"] = max_worker_iterations
    if max_retries is not None:
        updates["max_retries"] = max_retries
    if max_task_retries is not None:
        updates["max_task_retries"] = max_task_retries
    if request_timeout is not None:
        updates["request_timeout"] = request_timeout
    if command_timeout is not None:
        updates["command_timeout"] = command_timeout
    if test_timeout is not None:
        updates["test_timeout"] = test_timeout
    if max_tokens is not None:
        updates["max_tokens"] = max_tokens
    merged = {**settings.model_dump(), **updates}
    return Settings.model_validate(merged)


def _result_line(
    passed: bool | None,
    skipped: bool,
    tests_run: int,
    error: str | None = None,
) -> tuple[str, str]:
    """Return the (verdict, colour) of the one-line result of a run.

    A hard error outranks the test verdict: a run that stopped with an error
    must never be reported as PASSED, even when an earlier cycle passed.
    """
    if error:
        return ("ERROR - run stopped with an error.", "red")
    if skipped:
        return ("SKIPPED - no test runner detected.", "yellow")
    if passed:
        return ("PASSED - all tests passed.", "green")
    if tests_run == 0:
        return ("NOT RUN - no tests were executed.", "yellow")
    return ("FAILED - tests did not pass.", "red")


def _print_summary(result: RunResult) -> None:
    """Print the summary of a finished run."""
    click.echo("Run summary")
    click.echo(f"  Cycles:          {result.cycles}")
    click.echo(f"  Tasks completed: {result.tasks_completed}")
    click.echo(f"  Tasks failed:    {result.tasks_failed}")
    blocked = getattr(result, "tasks_blocked", 0) or 0
    click.echo(f"  Tasks blocked:  {blocked}")
    click.echo(f"  Stopped reason:  {result.stopped_reason}")
    error = getattr(result, "error", None)
    if error:
        click.secho(f"  Error: {error}", fg="red")
    skipped = bool(getattr(result, "skipped", False))
    tests_run = getattr(result, "tests_run", 0) or 0
    text, colour = _result_line(
        result.passed,
        skipped,
        tests_run,
        error=getattr(result, "error", None),
    )
    click.secho(f"  Result: {text}", fg=colour)
    usage = getattr(result, "usage", None)
    if usage is not None and usage.calls > 0:
        click.echo(
            f"  LLM usage:       {usage.calls} calls, {usage.total_tokens} tokens "
            f"(in {usage.input_tokens} / out {usage.output_tokens})"
        )
        cost = float(getattr(usage, "cost_usd", 0.0) or 0.0)
        if cost > 0:
            click.echo(f"  LLM cost:        ${cost:.6f}")
    files_changed = getattr(result, "files_changed", None) or []
    if files_changed:
        click.echo(f"  Files changed:    {', '.join(files_changed)}")
    if result.summary:
        click.echo(f"  Summary: {result.summary}")


def _print_state(state: RunState) -> None:
    """Print the persisted run state."""
    click.echo("Furrow run status")
    click.echo(f"  Original goal: {state.original_goal}")
    click.echo(f"  Current goal:  {state.goal}")
    click.echo(f"  Cycles:        {state.cycles}")
    click.echo(f"  Updated:       {state.updated_at}")
    tests_run = getattr(state, "tests_run", 0) or 0
    skipped = bool(getattr(state, "last_skipped", False))
    passed = getattr(state, "last_passed", None)
    text, colour = _result_line(passed=passed, skipped=skipped, tests_run=tests_run)
    click.echo(f"  Tests run:     {tests_run}")
    click.secho(f"  Result:        {text}", fg=colour)
    last_summary = " ".join((getattr(state, "last_summary", "") or "").split())
    if last_summary:
        click.echo(f"  Last test:     {last_summary}")
    usage = getattr(state, "usage", None)
    if usage is not None and usage.calls > 0:
        click.echo(f"  LLM usage:       {usage.calls} calls, {usage.total_tokens} tokens")
        cost = float(getattr(usage, "cost_usd", 0.0) or 0.0)
        if cost > 0:
            click.echo(f"  LLM cost:        ${cost:.6f}")
    if state.tasks:
        click.echo("Tasks:")
        for task in state.tasks:
            files_changed = getattr(task, "files_changed", None) or []
            line = f"  {task.id}  {task.status}  {task.description}"
            if files_changed:
                line += f"  [{', '.join(files_changed)}]"
            click.echo(line)
    else:
        click.echo("Tasks:  (none)")


def _history_payload(state: RunState | None) -> dict[str, Any]:
    """Build the machine-readable payload for ``furrow history --json``.

    A ``None`` state (no saved run) yields the empty history object so
    machine-readable consumers get valid JSON instead of human text.
    """
    if state is None:
        return {
            "original_goal": "",
            "cycles": 0,
            "stopped_reason": "",
            "tests_run": 0,
            "history": [],
        }
    return {
        "original_goal": state.original_goal,
        "cycles": state.cycles,
        "stopped_reason": state.stopped_reason,
        "tests_run": state.tests_run,
        "history": [entry.model_dump(mode="json") for entry in state.history],
    }


def _print_history(state: RunState) -> None:
    """Print the per-cycle history of a saved run."""
    click.echo(f"History for: {state.original_goal or state.goal}")
    click.echo(f"  Cycles: {state.cycles}  Tests run: {state.tests_run}")
    if state.stopped_reason:
        click.echo(f"  Stopped: {state.stopped_reason}")
    if not state.history:
        click.echo("  (no completed cycles)")
        return
    for entry in state.history:
        click.echo("")
        click.echo(f"Cycle {entry.cycle} - {entry.timestamp}")
        click.echo(f"  Goal: {entry.goal}")
        if entry.plan_rationale:
            click.echo(f"  Plan: {entry.plan_rationale}")
        if entry.test_summary:
            if entry.tests_passed is True:
                verdict = "PASSED"
            elif entry.tests_passed is False:
                verdict = "FAILED"
            else:
                verdict = "UNKNOWN"
            click.echo(f"  Tests: {verdict} - {entry.test_summary}")
        if entry.task_summaries:
            click.echo("  Tasks:")
            for summary in entry.task_summaries:
                click.echo(f"    {summary}")
        if entry.usage.calls:
            click.echo(
                f"  Usage: {entry.usage.calls} calls, "
                f"{entry.usage.total_tokens} tokens"
            )


async def _run_and_release(orchestrator: Orchestrator) -> RunResult:
    """Run an orchestrator and release its LLM client afterwards.

    The client is closed in a ``finally`` block, so its HTTP connections are
    released even when the run raises.
    """
    try:
        return await orchestrator.run()
    finally:
        await release_client(getattr(orchestrator, "client", None))


def _execute(goal: str, run_settings: Settings, resume: bool, as_json: bool = False) -> None:
    """Run the orchestrator and print the summary of the result."""
    store = StateStore(run_settings.state_path())
    orchestrator = Orchestrator(
        goal=goal,
        settings=run_settings,
        state_store=store,
        resume=resume,
        quiet=as_json,
    )
    try:
        result = asyncio.run(_run_and_release(orchestrator))
    except KeyboardInterrupt:
        click.echo("Furrow stopped by user.")
        sys.exit(0)
    except asyncio.CancelledError:
        click.echo("Furrow stopped: run cancelled.")
        sys.exit(1)
    except Exception as exc:
        click.secho(f"Furrow failed: {exc}", fg="red")
        sys.exit(1)
    if as_json:
        # Machine-readable output: pure JSON on stdout, no human-readable summary.
        click.echo(json.dumps(result.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        _print_summary(result)
    if getattr(result, "error", None):
        sys.exit(1)
    skipped = bool(getattr(result, "skipped", False))
    tests_run = getattr(result, "tests_run", 0) or 0
    if skipped or result.passed or tests_run == 0:
        sys.exit(0)
    else:
        sys.exit(1)


@click.group()
def main() -> None:
    """Furrow - an autonomous coding agent."""
    configure_logging(settings.log_level)


@main.command()
@click.argument("goal", required=False)
@click.option(
    "--model",
    default=None,
    help="Override the LLM model (also the planner, worker and tester models).",
)
@click.option("--max-cycles", type=click.IntRange(min=0), default=None, help=MAX_CYCLES_HELP)
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
@click.option("--resume", is_flag=True, help="Resume the persisted run instead of starting fresh.")
@click.option(
    "--max-parallel-tasks",
    type=click.IntRange(min=1),
    default=None,
    help=MAX_PARALLEL_TASKS_HELP,
)
@click.option(
    "--max-worker-iterations",
    type=click.IntRange(min=1),
    default=None,
    help=MAX_WORKER_ITERATIONS_HELP,
)
@click.option(
    "--max-retries",
    type=click.IntRange(min=0),
    default=None,
    help=MAX_RETRIES_HELP,
)
@click.option(
    "--max-task-retries",
    type=click.IntRange(min=0),
    default=None,
    help=MAX_TASK_RETRIES_HELP,
)
@click.option(
    "--request-timeout",
    type=click.FloatRange(0, None, min_open=True),
    default=None,
    help=REQUEST_TIMEOUT_HELP,
)
@click.option(
    "--command-timeout",
    type=click.FloatRange(0, None, min_open=True),
    default=None,
    help=COMMAND_TIMEOUT_HELP,
)
@click.option(
    "--test-timeout",
    type=click.FloatRange(0, None, min_open=True),
    default=None,
    help=TEST_TIMEOUT_HELP,
)
@click.option(
    "--max-tokens",
    type=click.IntRange(min=1),
    default=None,
    help=MAX_TOKENS_HELP,
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print the run result as JSON instead of a human-readable summary.",
)
def start(
    goal: str | None,
    model: str | None,
    max_cycles: int | None,
    workspace: Path | None,
    resume: bool,
    max_parallel_tasks: int | None,
    max_worker_iterations: int | None,
    max_retries: int | None,
    max_task_retries: int | None,
    request_timeout: float | None,
    command_timeout: float | None,
    test_timeout: float | None,
    max_tokens: int | None,
    as_json: bool,
) -> None:
    """Start a Furrow run for GOAL (prompted for when omitted)."""
    if goal is None:
        goal = click.prompt("Enter your goal for Furrow")
    elif goal.strip() == "":
        click.secho("Goal cannot be empty.", fg="red")
        raise SystemExit(1)
    try:
        run_settings = _run_settings(
            model=model,
            max_cycles=max_cycles,
            workspace=workspace,
            max_parallel_tasks=max_parallel_tasks,
            max_worker_iterations=max_worker_iterations,
            max_retries=max_retries,
            max_task_retries=max_task_retries,
            request_timeout=request_timeout,
            command_timeout=command_timeout,
            test_timeout=test_timeout,
            max_tokens=max_tokens,
        )
    except ValidationError as exc:
        click.secho(f"Invalid settings: {exc}", fg="red")
        sys.exit(1)
    _execute(goal=goal, run_settings=run_settings, resume=resume, as_json=as_json)


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print the persisted run state as JSON instead of a human-readable summary.",
)
def status(workspace: Path | None, as_json: bool) -> None:
    """Show the state of the persisted Furrow run."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if as_json:
        # Machine-readable output for scripts and CI: always a single JSON
        # object with a ``state`` key (null when there is no run).
        click.echo(
            json.dumps(
                {"state": state.model_dump(mode="json") if state is not None else None},
                indent=2,
                sort_keys=True,
            )
        )
        return
    if state is None:
        click.echo("No furrow run state found.")
        return
    _print_state(state)


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print the run history as a JSON object instead of a human-readable summary.",
)
def history(workspace: Path | None, as_json: bool) -> None:
    """Show the per-cycle history of the last saved run."""
    run_settings = _run_settings(workspace=workspace)
    state = StateStore(run_settings.state_path()).load()
    if state is None:
        if as_json:
            # Machine-readable output: the empty history object instead of human text.
            click.echo(json.dumps(_history_payload(None), indent=2, sort_keys=True))
            return
        click.echo("No furrow run state found.")
        return
    if as_json:
        click.echo(json.dumps(_history_payload(state), indent=2, sort_keys=True))
        return
    _print_history(state)


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
def reset(workspace: Path | None) -> None:
    """Delete the persisted Furrow run state."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    if store.exists():
        store.clear()
        click.echo(f"Cleared saved furrow run state: {store.path}")
    else:
        click.echo("No furrow run state found.")


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
@click.option(
    "--model",
    default=None,
    help="Override the LLM model (also the planner, worker and tester models).",
)
@click.option("--max-cycles", type=click.IntRange(min=0), default=None, help=MAX_CYCLES_HELP)
@click.option(
    "--max-parallel-tasks",
    type=click.IntRange(min=1),
    default=None,
    help=MAX_PARALLEL_TASKS_HELP,
)
@click.option(
    "--max-worker-iterations",
    type=click.IntRange(min=1),
    default=None,
    help=MAX_WORKER_ITERATIONS_HELP,
)
@click.option(
    "--max-retries",
    type=click.IntRange(min=0),
    default=None,
    help=MAX_RETRIES_HELP,
)
@click.option(
    "--max-task-retries",
    type=click.IntRange(min=0),
    default=None,
    help=MAX_TASK_RETRIES_HELP,
)
@click.option(
    "--request-timeout",
    type=click.FloatRange(0, None, min_open=True),
    default=None,
    help=REQUEST_TIMEOUT_HELP,
)
@click.option(
    "--command-timeout",
    type=click.FloatRange(0, None, min_open=True),
    default=None,
    help=COMMAND_TIMEOUT_HELP,
)
@click.option(
    "--test-timeout",
    type=click.FloatRange(0, None, min_open=True),
    default=None,
    help=TEST_TIMEOUT_HELP,
)
@click.option(
    "--max-tokens",
    type=click.IntRange(min=1),
    default=None,
    help=MAX_TOKENS_HELP,
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print the run result as JSON instead of a human-readable summary.",
)
def resume(
    workspace: Path | None,
    model: str | None,
    max_cycles: int | None,
    max_parallel_tasks: int | None,
    max_worker_iterations: int | None,
    max_retries: int | None,
    max_task_retries: int | None,
    request_timeout: float | None,
    command_timeout: float | None,
    test_timeout: float | None,
    max_tokens: int | None,
    as_json: bool,
) -> None:
    """Resume the persisted Furrow run."""
    try:
        run_settings = _run_settings(
            model=model,
            max_cycles=max_cycles,
            workspace=workspace,
            max_parallel_tasks=max_parallel_tasks,
            max_worker_iterations=max_worker_iterations,
            max_retries=max_retries,
            max_task_retries=max_task_retries,
            request_timeout=request_timeout,
            command_timeout=command_timeout,
            test_timeout=test_timeout,
            max_tokens=max_tokens,
        )
    except ValidationError as exc:
        click.secho(f"Invalid settings: {exc}", fg="red")
        sys.exit(1)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.secho("No furrow run state found to resume.", fg="red")
        sys.exit(1)
    goal = state.original_goal or state.goal
    _execute(goal=goal, run_settings=run_settings, resume=True, as_json=as_json)


@main.command()
@click.option("--host", default="127.0.0.1", help="Host to bind the web server to.")
@click.option("--port", type=int, default=8000, help="Port to bind the web server to.")
def web(host: str, port: int) -> None:
    """Run the Furrow web server."""
    from furrow.web.server import run

    try:
        run(host=host, port=port)
    except KeyboardInterrupt:
        raise
    except SystemExit as exc:
        message = str(exc.code) if exc.code is not None else "the server could not start"
        click.secho(f"Furrow failed: {message}", fg="red")
        sys.exit(1)
    except Exception as exc:
        click.secho(f"Furrow failed: {exc}", fg="red")
        sys.exit(1)


if __name__ == "__main__":
    main()
