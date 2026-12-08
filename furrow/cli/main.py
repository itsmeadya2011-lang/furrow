"""Command line interface for Furrow.

Commands:
    furrow start "<goal>"   start (or resume) an agent run against a goal
    furrow status           show the persisted state of the last run
    furrow resume           continue the persisted run
    furrow web              serve the web UI
    furrow logs             show event logs from the last run
    furrow history          show cycle history from the last run
    furrow inspect          inspect a specific task from the last run
    furrow config           show current configuration
    furrow cancel           cancel a running web server run
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import click

from furrow.config import RunResult, Settings, settings
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import RunState, StateStore
from furrow.llm import release_client
from furrow.logging import configure_logging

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


async def _run_and_release(orchestrator: Orchestrator) -> RunResult:
    """Run an orchestrator and release its LLM client afterwards.

    The client is closed in a ``finally`` block, so its HTTP connections are
    released even when the run raises.
    """
    try:
        return await orchestrator.run()
    finally:
        await release_client(getattr(orchestrator, "client", None))


def _execute(goal: str, run_settings: Settings, resume: bool) -> None:
    """Run the orchestrator and print the summary of the result."""
    store = StateStore(run_settings.state_path())
    orchestrator = Orchestrator(
        goal=goal,
        settings=run_settings,
        state_store=store,
        resume=resume,
    )
    try:
        result = asyncio.run(_run_and_release(orchestrator))
    except KeyboardInterrupt:
        click.echo("Furrow stopped by user.")
        sys.exit(0)
    except Exception as exc:
        click.secho(f"Furrow failed: {exc}", fg="red")
        sys.exit(1)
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
    configure_logging(settings.log_level, settings.log_json)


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
@click.option("--json-log", is_flag=True, help="Output logs in JSON format.")
def web(host: str, port: int, json_log: bool) -> None:
    """Run the Furrow web server."""
    from furrow.web.server import run
    from furrow.logging import configure_logging
    configure_logging(settings.log_level, json_log)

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
@click.option("--follow", "-f", is_flag=True, help="Follow new log entries (for web server runs).")
def logs(workspace: Path | None, follow: bool) -> None:
    """Show event logs from the last run."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.echo("No furrow run state found.")
        return
    
    if state.history:
        click.echo("Cycle history:")
        for entry in state.history:
            click.echo(f"  Cycle {entry.cycle} ({entry.timestamp}): {entry.plan_rationale}")
            if entry.task_summaries:
                for task_summary in entry.task_summaries:
                    click.echo(f"    {task_summary}")
            click.echo(f"    Tests: {'passed' if entry.tests_passed else 'failed'} - {entry.test_summary}")
            usage = entry.usage
            if usage and usage.calls > 0:
                click.echo(f"    Usage: {usage.calls} calls, {usage.total_tokens} tokens")
            click.echo()
    else:
        click.echo("No history available.")


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
def history(workspace: Path | None) -> None:
    """Show cycle history from the last run."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.echo("No furrow run state found.")
        return
    
    if state.history:
        click.echo(f"History ({len(state.history)} cycles):")
        for entry in state.history:
            click.echo(f"  Cycle {entry.cycle}: {entry.plan_rationale}")
            click.echo(f"    Time: {entry.timestamp}")
            click.echo(f"    Tests: {'passed' if entry.tests_passed else 'failed'}")
            click.echo(f"    Summary: {entry.test_summary}")
    else:
        click.echo("No history available.")


@main.command()
@click.argument("task_id", required=True)
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
def inspect(task_id: str, workspace: Path | None) -> None:
    """Inspect a specific task from the last run."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.echo("No furrow run state found.")
        return
    
    task = next((t for t in state.tasks if t.id == task_id), None)
    if task is None:
        click.secho(f"Task '{task_id}' not found.", fg="red")
        return
    
    click.echo(f"Task: {task.id}")
    click.echo(f"  Description: {task.description}")
    click.echo(f"  Status: {task.status}")
    click.echo(f"  Files: {', '.join(task.files) if task.files else 'any'}")
    click.echo(f"  Dependencies: {', '.join(task.dependencies) if task.dependencies else 'none'}")
    click.echo(f"  Attempts: {task.attempts}")
    if task.started_at:
        click.echo(f"  Started: {task.started_at}")
    if task.finished_at:
        click.echo(f"  Finished: {task.finished_at}")
    if task.result:
        click.echo(f"  Result: {task.result}")
    if task.error:
        click.echo(f"  Error: {task.error}")
    files_changed = getattr(task, "files_changed", None) or []
    if files_changed:
        click.echo(f"  Files changed: {', '.join(files_changed)}")


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
def config(workspace: Path | None) -> None:
    """Show current configuration."""
    run_settings = _run_settings(workspace=workspace)
    click.echo("Furrow Configuration")
    click.echo(f"  Provider: {run_settings.provider}")
    click.echo(f"  Model: {run_settings.model}")
    click.echo(f"  Planner model: {run_settings.planner_model}")
    click.echo(f"  Worker model: {run_settings.worker_model}")
    click.echo(f"  Tester model: {run_settings.tester_model}")
    click.echo(f"  Max parallel tasks: {run_settings.max_parallel_tasks}")
    click.echo(f"  Max cycles: {run_settings.max_cycles}")
    click.echo(f"  Workspace: {run_settings.workspace}")
    click.echo(f"  Max worker iterations: {run_settings.max_worker_iterations}")
    click.echo(f"  Max retries: {run_settings.max_retries}")
    click.echo(f"  Max task retries: {run_settings.max_task_retries}")
    click.echo(f"  Request timeout: {run_settings.request_timeout}s")
    click.echo(f"  Command timeout: {run_settings.command_timeout}s")
    click.echo(f"  Test timeout: {run_settings.test_timeout}s")
    click.echo(f"  Max tokens: {run_settings.max_tokens}")
    click.echo(f"  State file: {run_settings.state_file}")
    click.echo(f"  Test command: {run_settings.test_command or 'auto-detect'}")
    click.echo(f"  No-progress cycles: {run_settings.no_progress_cycles}")
    click.echo(f"  No-progress task cycles: {run_settings.no_progress_task_cycles}")
    click.echo(f"  No-progress file cycles: {run_settings.no_progress_file_cycles}")
    if run_settings.anthropic_api_key:
        click.echo(f"  Anthropic API key: {'*' * 8}...{run_settings.anthropic_api_key[-4:]}")
    if run_settings.openai_api_key:
        click.echo(f"  OpenAI API key: {'*' * 8}...{run_settings.openai_api_key[-4:]}")
    if run_settings.model_pricing:
        click.echo(f"  Custom pricing: {len(run_settings.model_pricing)} models")


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
def cancel(workspace: Path | None) -> None:
    """Cancel a running web server run (if any)."""
    # This would require the web server to be running and accessible
    # For now, we just inform the user
    click.echo("Use the web UI (Stop button) or Ctrl+C to cancel a running web server run.")
    click.echo("For CLI runs, use Ctrl+C to cancel.")


if __name__ == "__main__":
    main()
