"""Command line interface for Furrow.

Commands:
    furrow start "<goal>"  start (or resume) an agent run against a goal
    furrow status          show the persisted state of the last run
    furrow resume          continue the persisted run
    furrow web             serve the web UI
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import sys
from pathlib import Path
from typing import Any

import click

from furrow.config import RunResult, Settings, settings
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import RunState, StateStore
from furrow.logging import configure_logging

logger = logging.getLogger(__name__)

WORKSPACE_HELP = "Project directory the agent works in."
MAX_CYCLES_HELP = "Maximum number of cycles (0 = unlimited)."


def _run_settings(
    model: str | None = None,
    max_cycles: int | None = None,
    workspace: Path | None = None,
) -> Settings:
    """Return a validated copy of the global settings with the given overrides applied.

    The module level ``settings`` object is never mutated: a fresh validated
    instance is constructed for this run only.
    """
    updates: dict[str, Any] = {}
    if model is not None:
        updates["model"] = model
    if max_cycles is not None:
        updates["max_cycles"] = max_cycles
    if workspace is not None:
        updates["workspace"] = Path(workspace)
    merged = {**settings.model_dump(), **updates}
    return Settings.model_validate(merged)


def _result_line(passed: bool | None, skipped: bool, tests_run: int) -> tuple[str, str]:
    """Return the (verdict, colour) of the one-line result of a run."""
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
    skipped = bool(getattr(result, "skipped", False))
    tests_run = getattr(result, "tests_run", 0) or 0
    text, colour = _result_line(result.passed, skipped, tests_run)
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


async def _release_client(client: Any) -> None:
    """Release the HTTP resources of an LLM client, when it supports closing.

    ``LLMClient.aclose()`` may not exist yet and may be a plain or an async
    method, so it is looked up defensively and only awaited when the result
    is awaitable.  A failing close is logged and ignored: closing must never
    turn a successful run into a failed one.
    """
    closer = getattr(client, "aclose", None)
    if closer is None:
        return
    try:
        outcome = closer()
        if inspect.isawaitable(outcome):
            await outcome
    except Exception as exc:
        logger.warning("Could not close the LLM client: %s", exc)


async def _run_and_release(orchestrator: Orchestrator) -> RunResult:
    """Run an orchestrator and release its LLM client afterwards.

    The client is closed in a ``finally`` block, so its HTTP connections are
    released even when the run raises.
    """
    try:
        return await orchestrator.run()
    finally:
        await _release_client(getattr(orchestrator, "client", None))


def _execute(goal: str, run_settings: Settings, resume: bool) -> None:
    """Run the orchestrator and print the summary of the result."""
    store = StateStore(run_settings.state_path())
    orchestrator = Orchestrator(
        goal=goal,
        settings=run_settings,
        state_store=store,
        resume=resume,
    )

    # Subscribe to events for progress display
    event_bus = orchestrator.event_bus
    queue = event_bus.subscribe()

    async def _run_with_progress() -> RunResult:
        # Start the orchestrator
        run_task = asyncio.create_task(_run_and_release(orchestrator))

        # Track progress
        cycle = 0
        last_event_type = None

        while not run_task.done():
            try:
                event = await asyncio.wait_for(queue.get(), timeout=0.5)
            except asyncio.TimeoutError:
                continue

            if event.type.value == "cycle_started":
                cycle = event.data.get("cycle", 0)
                click.secho(f"\n{'='*10} Cycle {cycle} {'='*10}", fg="blue")
            elif event.type.value == "plan_created":
                tasks = event.data.get("tasks", 0)
                rationale = event.data.get("rationale", "")
                click.secho(f"Plan ({tasks} tasks): {rationale[:100]}", fg="cyan")
            elif event.type.value == "wave_started":
                wave = event.data.get("wave", 0)
                task_count = len(event.data.get("tasks", []))
                click.secho(f"  Wave {wave}: {task_count} tasks starting...", fg="yellow")
            elif event.type.value == "wave_finished":
                wave = event.data.get("wave", 0)
                completed = event.data.get("completed", 0)
                failed = event.data.get("failed", 0)
                blocked = event.data.get("blocked", 0)
                click.secho(f"  Wave {wave} done: {completed} completed, {failed} failed, {blocked} blocked", fg="green" if failed == 0 else "red")
            elif event.type.value == "task_finished":
                task_id = event.data.get("task", "")
                success = event.data.get("success", False)
                summary = event.data.get("summary", "")
                if success:
                    click.secho(f"  ✓ Task {task_id}: {summary[:80]}", fg="green")
                else:
                    click.secho(f"  ✗ Task {task_id}: {summary[:80]}", fg="red")
            elif event.type.value == "test_finished":
                passed = event.data.get("passed", False)
                summary = event.data.get("summary", "")
                if passed:
                    click.secho(f"  Tests: PASSED - {summary[:100]}", fg="green")
                else:
                    click.secho(f"  Tests: FAILED - {summary[:100]}", fg="red")
            elif event.type.value == "cost_update":
                cycle_cost = event.data.get("cycle_cost_usd", 0)
                total_cost = event.data.get("total_cost_usd", 0)
                total_tokens = event.data.get("total_tokens", 0)
                click.secho(f"  Cost: cycle ${cycle_cost:.6f}, total ${total_cost:.6f} ({total_tokens} tokens)", fg="magenta")
            elif event.type.value == "progress_update":
                completed = event.data.get("completed", 0)
                total = event.data.get("total", 0)
                percent = event.data.get("percent", 0)
                if total > 0:
                    bar_width = 30
                    filled = int(bar_width * percent / 100)
                    bar = "█" * filled + "░" * (bar_width - filled)
                    click.secho(f"  Progress: [{bar}] {percent:.0f}% ({completed}/{total})", fg="blue")
            elif event.type.value == "error":
                click.secho(f"  ERROR: {event.message}", fg="red")
            elif event.type.value == "log":
                if event.message and not event.message.startswith("task ") and "skipping" not in event.message:
                    click.secho(f"  {event.message}", fg="bright_black")

            last_event_type = event.type.value

        return await run_task

    try:
        result = asyncio.run(_run_with_progress())
    except KeyboardInterrupt:
        click.echo("\nFurrow stopped by user.")
        sys.exit(0)
    except Exception as exc:
        click.secho(f"\nFurrow failed: {exc}", fg="red")
        sys.exit(1)
    finally:
        event_bus.unsubscribe(queue)

    _print_summary(result)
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
@click.option("--model", default=None, help="Override the LLM model.")
@click.option("--max-cycles", type=click.IntRange(min=0), default=None, help=MAX_CYCLES_HELP)
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
@click.option("--resume", is_flag=True, help="Resume the persisted run instead of starting fresh.")
def start(
    goal: str | None,
    model: str | None,
    max_cycles: int | None,
    workspace: Path | None,
    resume: bool,
) -> None:
    """Start a Furrow run for GOAL (prompted for when omitted)."""
    if goal is None:
        goal = click.prompt("Enter your goal for Furrow")
    elif goal.strip() == "":
        click.secho("Goal cannot be empty.", fg="red")
        raise SystemExit(1)
    run_settings = _run_settings(model=model, max_cycles=max_cycles, workspace=workspace)
    _execute(goal=goal, run_settings=run_settings, resume=resume)


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
def status(workspace: Path | None) -> None:
    """Show the state of the persisted Furrow run."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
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
@click.option("--max-cycles", type=click.IntRange(min=0), default=None, help=MAX_CYCLES_HELP)
def resume(workspace: Path | None, max_cycles: int | None) -> None:
    """Resume the persisted Furrow run."""
    run_settings = _run_settings(max_cycles=max_cycles, workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.secho("No furrow run state found to resume.", fg="red")
        sys.exit(1)
    goal = state.original_goal or state.goal
    _execute(goal=goal, run_settings=run_settings, resume=True)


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


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
def config(workspace: Path | None) -> None:
    """Validate and display the current Furrow configuration."""
    run_settings = _run_settings(workspace=workspace)

    # Validate API keys
    errors = run_settings.validate_api_keys()

    click.echo("Furrow Configuration")
    click.echo("=" * 40)
    click.echo(f"Provider:          {run_settings.provider.value}")
    click.echo(f"Model:             {run_settings.model}")
    click.echo(f"Planner Model:     {run_settings.planner_model}")
    click.echo(f"Worker Model:      {run_settings.worker_model}")
    click.echo(f"Tester Model:      {run_settings.tester_model}")
    click.echo(f"Workspace:         {run_settings.workspace}")
    click.echo(f"Max Parallel:      {run_settings.max_parallel_tasks}")
    click.echo(f"Max Cycles:        {run_settings.max_cycles or 'unlimited'}")
    click.echo(f"Worker Iterations: {run_settings.max_worker_iterations}")
    click.echo(f"Max Retries:       {run_settings.max_retries}")
    click.echo(f"Task Retries:      {run_settings.max_task_retries}")
    click.echo(f"Request Timeout:   {run_settings.request_timeout}s")
    click.echo(f"Command Timeout:   {run_settings.command_timeout}s")
    click.echo(f"Test Timeout:      {run_settings.test_timeout}s")
    click.echo(f"Max Tokens:        {run_settings.max_tokens}")
    click.echo(f"State File:        {run_settings.state_file}")
    click.echo(f"Test Command:      {run_settings.test_command or 'auto-detect'}")
    click.echo(f"Max Cost:          ${run_settings.max_cost_usd or 'unlimited'}")
    click.echo(f"Max Tokens Total:  {run_settings.max_tokens_total or 'unlimited'}")
    click.echo(f"Web Host:          {run_settings.web_host}")
    click.echo(f"Web Port:          {run_settings.web_port}")
    click.echo(f"Log Level:         {run_settings.log_level}")

    if errors:
        click.echo()
        click.secho("Configuration Errors:", fg="red")
        for err in errors:
            click.secho(f"  ✗ {err}", fg="red")
        sys.exit(1)
    else:
        click.echo()
        click.secho("✓ Configuration valid", fg="green")


if __name__ == "__main__":
    main()
