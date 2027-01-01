"""Command line interface for Furrow.

Commands:
    furrow start "<goal>"  start (or resume) an agent run against a goal
    furrow status          show the persisted state of the last run
    furrow resume          continue the persisted run
    furrow web             serve the web UI
    furrow history         show cycle history
    furrow reset           reset persisted state
    furrow doctor          run diagnostics
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import click
from pydantic import ValidationError

from furrow import __version__
from furrow.config import Provider, RunResult, Settings, settings
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import RunState, StateStore
from furrow.llm import release_client
from furrow.logging import configure_logging
from furrow.plugins import ToolPlugin, load_plugins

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
MAX_COST_HELP = "Maximum total USD the run may spend before stopping (> 0; unset = unlimited)."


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
    max_cost: float | None = None,
    planner_model: str | None = None,
    worker_model: str | None = None,
    tester_model: str | None = None,
    planner_provider: Provider | str | None = None,
    worker_provider: Provider | str | None = None,
    tester_provider: Provider | str | None = None,
    test_command: str | None = None,
) -> Settings:
    """Return a validated copy of the global settings with the given overrides applied.

    The module level ``settings`` object is never mutated: a fresh validated
    instance is constructed for this run only.

    Precedence: a provided ``model`` sets all three roles; a non-None
    per-role parameter (``planner_model``, ``worker_model``,
    ``tester_model``) then wins over ``model`` for that role alone.
    Unspecified roles keep ``model``/default behavior.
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
    if max_cost is not None:
        updates["max_cost_usd"] = max_cost
    if planner_model is not None:
        updates["planner_model"] = planner_model
    if worker_model is not None:
        updates["worker_model"] = worker_model
    if tester_model is not None:
        updates["tester_model"] = tester_model
    if planner_provider is not None:
        updates["planner_provider"] = planner_provider
    if worker_provider is not None:
        updates["worker_provider"] = worker_provider
    if tester_provider is not None:
        updates["tester_provider"] = tester_provider
    if test_command is not None:
        updates["test_command"] = test_command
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


def _persisted_error(state: RunState) -> str | None:
    """Return the persisted hard error, if the run ended in one.

    Newer state files store the error explicitly; older ones only carry the
    prefixed stopped reason, which is still inspected as a fallback. A run
    that ended with a planner/execution/tester failure or a rejected plan is
    an error even when no test ran, so the status output must not fall back to
    "NOT RUN". Benign stop reasons (max cycles, goal complete, cancellation)
    are not errors.
    """
    reason = str(getattr(state, "stopped_reason", "") or "")
    explicit = getattr(state, "error", None)
    if explicit:
        return str(explicit)
    for prefix in ("plan rejected:", "planner failed:", "execute failed:", "tester failed:"):
        if reason.startswith(prefix):
            return reason
    return None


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
    error = _persisted_error(state)
    text, colour = _result_line(
        passed=passed, skipped=skipped, tests_run=tests_run, error=error
    )
    click.echo(f"  Tests run:     {tests_run}")
    click.secho(f"  Result:        {text}", fg=colour)
    stopped_reason = str(getattr(state, "stopped_reason", "") or "")
    if stopped_reason:
        click.echo(f"  Stopped reason: {stopped_reason}")
    if error:
        click.secho(f"  Error: {error}", fg="red")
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
            attempts = getattr(task, "attempts", 0) or 0
            if attempts > 0:
                line += f"  [attempts: {attempts}]"
            error = getattr(task, "error", None)
            if error:
                line += f"  error: {' '.join(str(error).split())}"
            if files_changed:
                line += f"  [{', '.join(files_changed)}]"
            click.echo(line)
    else:
        click.echo("Tasks:  (none)")


async def _run_and_release(orchestrator: Orchestrator) -> RunResult:
    """Run an orchestrator and release its LLM client afterwards.

    The client is closed in a ``finally`` block, so its HTTP connections are
    released even when the run raises.
    """
    try:
        return await orchestrator.run()
    finally:
        await release_client(getattr(orchestrator, "client", None))


def _execute(
    goal: str,
    run_settings: Settings,
    resume: bool,
    as_json: bool = False,
    plugins: Sequence[ToolPlugin] = (),
) -> None:
    """Run the orchestrator and print the summary of the result."""
    store = StateStore(run_settings.state_path())
    orchestrator = Orchestrator(
        goal=goal,
        settings=run_settings,
        state_store=store,
        resume=resume,
        quiet=as_json,
        plugins=plugins,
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
@click.version_option(__version__, prog_name="furrow")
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
@click.option(
    "--planner-model",
    default=None,
    type=str,
    help="Override the planner model only; takes precedence over `--model`.",
)
@click.option(
    "--worker-model",
    default=None,
    type=str,
    help="Override the worker model only; takes precedence over `--model`.",
)
@click.option(
    "--tester-model",
    default=None,
    type=str,
    help="Override the tester model only; takes precedence over `--model`.",
)
@click.option(
    "--planner-provider",
    type=click.Choice([provider.value for provider in Provider]),
    default=None,
    help="Provider for the planner role (default: FURROW_PROVIDER).",
)
@click.option(
    "--worker-provider",
    type=click.Choice([provider.value for provider in Provider]),
    default=None,
    help="Provider for the worker role (default: FURROW_PROVIDER).",
)
@click.option(
    "--tester-provider",
    type=click.Choice([provider.value for provider in Provider]),
    default=None,
    help="Provider for the tester role (default: FURROW_PROVIDER).",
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
    "--max-cost",
    "--max-cost-usd",
    type=click.FloatRange(0, None, min_open=True),
    default=None,
    help=MAX_COST_HELP,
)
@click.option(
    "--test-command",
    type=str,
    default=None,
    help=(
        "Explicit test command to run instead of auto-detection "
        "(blank/empty means auto-detect); overrides FURROW_TEST_COMMAND."
    ),
)
@click.option(
    "--plugin",
    "plugin_specs",
    multiple=True,
    default=(),
    help="Load a worker tool plugin (module:attribute or a .py file); repeatable.",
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
    max_cost: float | None,
    test_command: str | None,
    planner_model: str | None,
    worker_model: str | None,
    tester_model: str | None,
    planner_provider: str | None,
    worker_provider: str | None,
    tester_provider: str | None,
    plugin_specs: tuple[str, ...],
    as_json: bool,
) -> None:
    """Start a Furrow run for GOAL (prompted for when omitted)."""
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
            max_cost=max_cost,
            test_command=test_command,
            planner_model=planner_model,
            worker_model=worker_model,
            tester_model=tester_model,
            planner_provider=planner_provider,
            worker_provider=worker_provider,
            tester_provider=tester_provider,
        )
    except ValidationError as exc:
        click.secho(f"Invalid settings: {exc}", fg="red")
        sys.exit(1)
    try:
        plugins = load_plugins(plugin_specs)
    except ValueError as exc:
        click.secho(f"Invalid plugin: {exc}", fg="red")
        sys.exit(1)

    if resume:
        # --resume takes no goal: the persisted goal is authoritative, matching
        # `furrow resume`. A goal typed on the command line is ignored so a
        # resume never silently starts a different run. Fail fast when there is
        # nothing to resume instead of silently starting fresh.
        store = StateStore(run_settings.state_path())
        state = store.load()
        if state is None:
            click.secho("No furrow run state found to resume.", fg="red")
            sys.exit(1)
        goal = state.original_goal or state.goal
    elif goal is None:
        goal = click.prompt("Enter your goal for Furrow")
    elif goal.strip() == "":
        click.secho("Goal cannot be empty.", fg="red")
        raise SystemExit(1)

    _execute(
        goal=goal,
        run_settings=run_settings,
        resume=resume,
        as_json=as_json,
        plugins=plugins,
    )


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
        # object with a ``state`` key. ``state`` is null both when there is no
        # saved file and when the saved file exists but could not be read (the
        # schema is intentionally unchanged so existing consumers keep working).
        click.echo(
            json.dumps(
                {"state": state.model_dump(mode="json") if state is not None else None},
                indent=2,
                sort_keys=True,
            )
        )
        return
    if state is None:
        if store.exists():
            # The file is on disk but StateStore.load() returned None: it is
            # unreadable or corrupt (the underlying reason is logged by
            # StateStore). Report that instead of claiming there is no state at
            # all. Exit stays 0.
            click.echo("Saved state file exists but could not be read; it may be corrupt.")
        else:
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
    "--limit",
    type=click.IntRange(min=1),
    default=10,
    help="Number of most recent cycles to show.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    help="Print the run state as JSON instead of a human-readable summary.",
)
def history(workspace: Path | None, limit: int, as_json: bool) -> None:
    """Show the cycle history of the persisted Furrow run."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if as_json:
        click.echo(
            json.dumps(
                {"state": state.model_dump(mode="json") if state is not None else None},
                indent=2,
                sort_keys=True,
            )
        )
        return
    if state is None:
        if store.exists():
            click.echo("Saved state file exists but could not be read; it may be corrupt.")
        else:
            click.echo("No furrow run state found.")
        return
    if not state.history:
        click.echo("No cycle history recorded yet.")
        return
    click.echo("Furrow run history")
    click.echo(f"  Original goal: {state.original_goal}")
    click.echo(f"  Current goal:  {state.goal}")
    click.echo(f"  Cycles:        {state.cycles}")
    for entry in list(state.history)[-limit:][::-1]:
        click.echo(f"  Cycle {entry.cycle} ({entry.timestamp})")
        click.echo(f"    {' '.join(entry.goal.split())}")
        if entry.tests_passed is True:
            verdict = "PASSED"
        elif entry.tests_passed is False:
            verdict = "FAILED"
        else:
            verdict = "NOT RUN"
        summary = " ".join(entry.test_summary.split())
        if len(summary) > 160:
            summary = summary[:159] + "\u2026"
        click.echo(f"    {verdict}  {summary}")
        usage = entry.usage
        click.echo(
            f"    LLM usage: {usage.calls} calls, {usage.total_tokens} tokens "
            f"(in {usage.input_tokens} / out {usage.output_tokens})"
        )
        cost = float(getattr(usage, "cost_usd", 0.0) or 0.0)
        if cost > 0:
            click.echo(f"    ${cost:.6f}")
        for task_summary in entry.task_summaries:
            click.echo(f"      - {' '.join(str(task_summary).split())}")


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
@click.option(
    "--planner-model",
    default=None,
    type=str,
    help="Override the planner model only; takes precedence over `--model`.",
)
@click.option(
    "--worker-model",
    default=None,
    type=str,
    help="Override the worker model only; takes precedence over `--model`.",
)
@click.option(
    "--tester-model",
    default=None,
    type=str,
    help="Override the tester model only; takes precedence over `--model`.",
)
@click.option(
    "--planner-provider",
    type=click.Choice([provider.value for provider in Provider]),
    default=None,
    help="Provider for the planner role (default: FURROW_PROVIDER).",
)
@click.option(
    "--worker-provider",
    type=click.Choice([provider.value for provider in Provider]),
    default=None,
    help="Provider for the worker role (default: FURROW_PROVIDER).",
)
@click.option(
    "--tester-provider",
    type=click.Choice([provider.value for provider in Provider]),
    default=None,
    help="Provider for the tester role (default: FURROW_PROVIDER).",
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
    "--max-cost",
    "--max-cost-usd",
    type=click.FloatRange(0, None, min_open=True),
    default=None,
    help=MAX_COST_HELP,
)
@click.option(
    "--test-command",
    type=str,
    default=None,
    help=(
        "Explicit test command to run instead of auto-detection "
        "(blank/empty means auto-detect); overrides FURROW_TEST_COMMAND."
    ),
)
@click.option(
    "--plugin",
    "plugin_specs",
    multiple=True,
    default=(),
    help="Load a worker tool plugin (module:attribute or a .py file); repeatable.",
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
    max_cost: float | None,
    test_command: str | None,
    planner_model: str | None,
    worker_model: str | None,
    tester_model: str | None,
    planner_provider: str | None,
    worker_provider: str | None,
    tester_provider: str | None,
    plugin_specs: tuple[str, ...],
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
            max_cost=max_cost,
            test_command=test_command,
            planner_model=planner_model,
            worker_model=worker_model,
            tester_model=tester_model,
            planner_provider=planner_provider,
            worker_provider=worker_provider,
            tester_provider=tester_provider,
        )
    except ValidationError as exc:
        click.secho(f"Invalid settings: {exc}", fg="red")
        sys.exit(1)
    try:
        plugins = load_plugins(plugin_specs)
    except ValueError as exc:
        click.secho(f"Invalid plugin: {exc}", fg="red")
        sys.exit(1)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.secho("No furrow run state found to resume.", fg="red")
        sys.exit(1)
    goal = state.original_goal or state.goal
    _execute(
        goal=goal,
        run_settings=run_settings,
        resume=True,
        as_json=as_json,
        plugins=plugins,
    )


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


@main.command(name="doctor")
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
def doctor_cmd(workspace: Path | None) -> None:
    """Run offline diagnostics on the Furrow installation and workspace.

    Exits 0 when the installation and workspace are healthy, 1 when a
    configuration or environment error is found. API key values are never
    printed, only whether they are present.
    """
    import importlib.util
    import os

    errors = 0
    click.echo("Furrow doctor")
    click.echo(f"  Package version: {__version__}")
    click.echo(f"  Python version:  {sys.version.split()[0]}")

    click.echo("Dependencies:")
    # Import module names, not distribution names: pydantic-settings and
    # python-dotenv expose different import names.
    dependencies = [
        "fastapi",
        "uvicorn",
        "pydantic",
        "pydantic_settings",
        "anthropic",
        "openai",
        "httpx",
        "click",
        "rich",
        "dotenv",
        "aiofiles",
        "tenacity",
        "structlog",
    ]
    for dependency in dependencies:
        if importlib.util.find_spec(dependency) is None:
            click.secho(f"  {dependency}: MISSING", fg="red")
            errors += 1
        else:
            click.echo(f"  {dependency}: ok")

    ws = workspace
    try:
        run_settings = _run_settings(workspace=ws)
    except ValidationError as exc:
        click.secho(f"Invalid settings: {exc}", fg="red")
        errors += 1
        run_settings = None
    except Exception as exc:
        click.secho(f"Invalid settings: {exc}", fg="red")
        errors += 1
        run_settings = None

    if run_settings is not None:
        # The global settings object is created at import time, so env vars
        # set after that point are not reflected in it. Re-validate the
        # environment (without .env) so late-set invalid values are reported
        # instead of silently ignored.
        try:
            Settings(_env_file=None, workspace=(ws if ws is not None else Path.cwd()))  # type: ignore[call-arg]
        except ValidationError as exc:
            click.secho(f"Invalid settings: {exc}", fg="red")
            errors += 1
            run_settings = None
        except Exception as exc:
            click.secho(f"Invalid settings: {exc}", fg="red")
            errors += 1
            run_settings = None

    if run_settings is not None:
        click.echo("Configuration:")
        for key in (
            "provider",
            "max_cycles",
            "max_parallel_tasks",
            "max_worker_iterations",
            "max_task_retries",
            "request_timeout",
            "command_timeout",
            "test_timeout",
            "max_tokens",
            "max_cost_usd",
            "test_command",
        ):
            click.echo(f"  {key}: {getattr(run_settings, key, None)}")
        for role in ("planner", "worker", "tester"):
            click.echo(
                f"  {role}: "
                f"provider={getattr(run_settings, f'{role}_provider', None)} "
                f"model={getattr(run_settings, f'{role}_model', None)}"
            )

    if ws is None and run_settings is not None:
        ws = Path(run_settings.workspace)

    click.echo("Workspace:")
    if ws is None or not ws.exists():
        click.secho(f"  {ws}: MISSING", fg="red")
        errors += 1
    elif not ws.is_dir():
        click.secho(f"  {ws}: not a directory", fg="red")
        errors += 1
    else:
        writable = os.access(ws, os.W_OK)
        try:
            probe = ws / ".furrow_write_probe"
            probe.write_text("x")
            probe.unlink()
            writable = True
        except OSError:
            writable = False
        if not writable:
            click.secho(f"  {ws}: not writable", fg="red")
            errors += 1
        else:
            click.echo(f"  {ws}: ok")

    click.echo("State:")
    if ws is not None and ws.is_dir():
        if run_settings is None:
            state_file = ws / ".furrow" / "state.json"
        else:
            state_file = run_settings.state_path(ws)
        store = StateStore(state_file)
        if store.exists():
            state = store.load()
            if state is None:
                click.secho(
                    "  state file present but could not be read (warning: corrupt or unreadable)",
                    fg="yellow",
                )
            else:
                click.echo(f"  cycles: {state.cycles}")
                click.echo(f"  original goal: {str(state.original_goal)[:80]}")
                click.echo(f"  current goal: {str(state.goal)[:80]}")
                click.echo(f"  tests_run: {state.tests_run}")
                click.echo(f"  last_passed: {state.last_passed}")
                click.echo(f"  last_skipped: {state.last_skipped}")
                click.echo(f"  stopped_reason: {state.stopped_reason}")
        else:
            click.echo("  no state file (informational)")
    elif ws is not None:
        click.echo("  no state directory (workspace is not a directory)")

    click.echo("Test runner:")
    if run_settings is not None and ws is not None and ws.is_dir():
        try:
            from furrow.agents.tester import TesterAgent

            tester = TesterAgent(settings=run_settings, workspace=ws)
            command = asyncio.run(tester.detect_command())
            if command:
                click.echo(f"  detected: {' '.join(command)}")
            else:
                click.echo("  no test runner detected")
        except Exception as exc:
            click.secho(f"  detection failed: {exc}", fg="red")
            errors += 1

    click.echo("API keys:")
    anthropic_key = None
    openai_key = None
    if run_settings is not None:
        anthropic_key = run_settings.anthropic_api_key
        openai_key = run_settings.openai_api_key
    anthropic_key = anthropic_key or os.getenv("FURROW_ANTHROPIC_API_KEY")
    openai_key = openai_key or os.getenv("FURROW_OPENAI_API_KEY")
    click.echo(f"  FURROW_ANTHROPIC_API_KEY: {'set' if anthropic_key else 'unset'}")
    click.echo(f"  FURROW_OPENAI_API_KEY: {'set' if openai_key else 'unset'}")

    if errors == 0:
        click.secho("Furrow is healthy.", fg="green")
    else:
        click.secho(f"{errors} error(s) found.", fg="red")
    raise SystemExit(0 if errors == 0 else 1)


if __name__ == "__main__":
    main()
