"""Command line interface for Furrow.

Commands:
    furrow start "<goal>"  start (or resume) an agent run against a goal
    furrow status          show the persisted state of the last run
    furrow resume          continue the persisted run
    furrow web             serve the web UI
    furrow log             show cycle history with details
    furrow diff            show file changes per cycle
    furrow cost            show LLM cost breakdown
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
    verbose: bool = False,
    quiet: bool = False,
    dry_run: bool = False,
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
    if verbose:
        updates["log_level"] = "DEBUG"
    elif quiet:
        updates["log_level"] = "WARNING"
    if dry_run:
        updates["max_cycles"] = 1  # Only plan, don't execute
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


def _execute(goal: str, run_settings: Settings, resume: bool, dry_run: bool = False) -> None:
    """Run the orchestrator and print the summary of the result."""
    store = StateStore(run_settings.state_path())
    orchestrator = Orchestrator(
        goal=goal,
        settings=run_settings,
        state_store=store,
        resume=resume,
    )
    try:
        if dry_run:
            # Just run the planner to show the plan
            click.echo("DRY RUN - showing plan only:")
            # We need to manually run the planner
            plan = asyncio.run(orchestrator.planner.plan(goal, context=""))
            click.echo(f"Rationale: {plan.rationale}")
            click.echo(f"Tasks ({len(plan.tasks)}):")
            for task in plan.tasks:
                deps = f" (depends on: {', '.join(task.dependencies)})" if task.dependencies else ""
                click.echo(f"  {task.id}: {task.description}{deps}")
            sys.exit(0)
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
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose output.")
@click.option("--quiet", "-q", is_flag=True, help="Suppress non-essential output.")
@click.option("--dry-run", is_flag=True, help="Show plan only, don't execute tasks.")
def start(
    goal: str | None,
    model: str | None,
    max_cycles: int | None,
    workspace: Path | None,
    resume: bool,
    verbose: bool,
    quiet: bool,
    dry_run: bool,
) -> None:
    """Start a Furrow run for GOAL (prompted for when omitted)."""
    if goal is None:
        goal = click.prompt("Enter your goal for Furrow")
    elif goal.strip() == "":
        click.secho("Goal cannot be empty.", fg="red")
        raise SystemExit(1)
    if verbose and quiet:
        click.secho("Cannot use --verbose and --quiet together.", fg="red")
        raise SystemExit(1)
    run_settings = _run_settings(
        model=model,
        max_cycles=max_cycles,
        workspace=workspace,
        verbose=verbose,
        quiet=quiet,
        dry_run=dry_run,
    )
    _execute(goal=goal, run_settings=run_settings, resume=resume, dry_run=dry_run)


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
def log(workspace: Path | None) -> None:
    """Show the cycle history of the last run."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.echo("No furrow run state found.")
        return
    if not state.history:
        click.echo("No cycle history available.")
        return
    click.echo(f"Furrow run log ({len(state.history)} cycles)")
    click.echo(f"  Original goal: {state.original_goal}")
    click.echo()
    for entry in state.history:
        click.echo(f"--- Cycle {entry.cycle} ---")
        click.echo(f"  Goal: {entry.goal}")
        click.echo(f"  Rationale: {entry.plan_rationale}")
        click.echo(f"  Tests passed: {entry.tests_passed}")
        click.echo(f"  Test summary: {entry.test_summary}")
        click.echo(f"  Timestamp: {entry.timestamp}")
        if entry.usage and entry.usage.calls > 0:
            click.echo(f"  Usage: {entry.usage.calls} calls, {entry.usage.total_tokens} tokens")
        if entry.task_summaries:
            click.echo("  Tasks:")
            for summary in entry.task_summaries:
                click.echo(f"    {summary}")
        click.echo()


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
def cost(workspace: Path | None) -> None:
    """Show LLM cost breakdown for the last run."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.echo("No furrow run state found.")
        return
    usage = getattr(state, "usage", None)
    if usage is None or usage.calls == 0:
        click.echo("No LLM usage recorded.")
        return
    click.echo("LLM Cost Breakdown")
    click.echo(f"  Total calls:     {usage.calls}")
    click.echo(f"  Input tokens:    {usage.input_tokens:,}")
    click.echo(f"  Output tokens:   {usage.output_tokens:,}")
    click.echo(f"  Total tokens:    {usage.total_tokens:,}")
    cost = float(getattr(usage, "cost_usd", 0.0) or 0.0)
    click.echo(f"  Estimated cost:  ${cost:.6f}")
    if state.history:
        click.echo()
        click.echo("Per-cycle breakdown:")
        for entry in state.history:
            u = entry.usage
            if u and u.calls > 0:
                c = float(getattr(u, "cost_usd", 0.0) or 0.0)
                click.echo(f"  Cycle {entry.cycle}: {u.calls} calls, {u.total_tokens} tokens, ${c:.6f}")


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
@click.option("--cycle", type=int, default=None, help="Show diff for specific cycle (default: all).")
def diff(workspace: Path | None, cycle: int | None) -> None:
    """Show file changes per cycle."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.echo("No furrow run state found.")
        return
    if not state.tasks:
        click.echo("No tasks recorded.")
        return
    click.echo("File Changes")
    if cycle is not None:
        # Show files changed in specific cycle
        found = False
        for entry in state.history:
            if entry.cycle == cycle:
                click.echo(f"Cycle {cycle}:")
                for summary in entry.task_summaries:
                    click.echo(f"  {summary}")
                found = True
                break
        if not found:
            click.echo(f"Cycle {cycle} not found.")
    else:
        # Show all files changed across all tasks
        all_files = set()
        for task in state.tasks:
            files_changed = getattr(task, "files_changed", None) or []
            all_files.update(files_changed)
        if all_files:
            click.echo("Files changed across all cycles:")
            for f in sorted(all_files):
                click.echo(f"  {f}")
        else:
            click.echo("No file changes recorded.")


if __name__ == "__main__":
    main()
