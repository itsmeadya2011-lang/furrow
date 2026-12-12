"""Command line interface for Furrow.

Commands:
    furrow start "<goal>"  start (or resume) an agent run against a goal
    furrow status          show the persisted state of the last run
    furrow resume          continue the persisted run
    furrow web             serve the web UI
    furrow diff            show changes between cycles
    furrow history         show run history
"""

from __future__ import annotations

import asyncio
import difflib
import sys
from pathlib import Path
from typing import Any

import click

from furrow.config import RunResult, Settings, settings
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import HistoryEntry, RunState, StateStore
from furrow.llm import release_client
from furrow.logging import configure_logging

WORKSPACE_HELP = "Project directory the agent works in."
MAX_CYCLES_HELP = "Maximum number of cycles (0 = unlimited)."


def _validate_settings(settings: Settings) -> list[str]:
    """Validate settings and return a list of warnings."""
    warnings = []
    if settings.provider.value == "anthropic" and not (settings.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")):
        warnings.append("ANTHROPIC_API_KEY not set (required for anthropic provider)")
    if settings.provider.value == "openai" and not (settings.openai_api_key or os.getenv("OPENAI_API_KEY")):
        warnings.append("OPENAI_API_KEY not set (required for openai provider)")
    if settings.provider.value == "ollama":
        # Check if ollama is reachable
        import urllib.request
        try:
            urllib.request.urlopen(settings.ollama_base_url, timeout=2)
        except Exception:
            warnings.append(f"Ollama not reachable at {settings.ollama_base_url}")
    return warnings


import os

def _run_settings(
    model: str | None = None,
    max_cycles: int | None = None,
    workspace: Path | None = None,
    auto_commit: bool | None = None,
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
    if auto_commit is not None:
        updates["auto_commit"] = auto_commit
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
    # Validate settings at startup
    warnings = _validate_settings(run_settings)
    for w in warnings:
        click.secho(f"Warning: {w}", fg="yellow")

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
@click.option("--auto-commit", is_flag=True, help="Auto-commit changes on successful test runs.")
def start(
    goal: str | None,
    model: str | None,
    max_cycles: int | None,
    workspace: Path | None,
    resume: bool,
    auto_commit: bool,
) -> None:
    """Start a Furrow run for GOAL (prompted for when omitted)."""
    if goal is None:
        goal = click.prompt("Enter your goal for Furrow")
    elif goal.strip() == "":
        click.secho("Goal cannot be empty.", fg="red")
        raise SystemExit(1)
    run_settings = _run_settings(model=model, max_cycles=max_cycles, workspace=workspace, auto_commit=auto_commit)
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
@click.option("--auto-commit", is_flag=True, help="Auto-commit changes on successful test runs.")
def resume(workspace: Path | None, max_cycles: int | None, auto_commit: bool) -> None:
    """Resume the persisted Furrow run."""
    run_settings = _run_settings(max_cycles=max_cycles, workspace=workspace, auto_commit=auto_commit)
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
@click.option("--cycle", type=int, default=None, help="Cycle to show diff for (default: last cycle).")
@click.option("--previous", type=int, default=None, help="Previous cycle to diff against (default: cycle-1).")
def diff(workspace: Path | None, cycle: int | None, previous: int | None) -> None:
    """Show file changes between cycles."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.secho("No furrow run state found.", fg="red")
        sys.exit(1)

    if not state.history:
        click.echo("No history available.")
        return

    max_cycle = max(e.cycle for e in state.history)
    if cycle is None:
        cycle = max_cycle
    if previous is None:
        previous = cycle - 1

    if cycle > max_cycle or cycle < 1:
        click.secho(f"Cycle {cycle} not found (max: {max_cycle}).", fg="red")
        sys.exit(1)
    if previous < 0 or previous >= cycle:
        click.secho(f"Previous cycle {previous} not valid for cycle {cycle}.", fg="red")
        sys.exit(1)

    curr_entry = next((e for e in state.history if e.cycle == cycle), None)
    prev_entry = next((e for e in state.history if e.cycle == previous), None)

    if curr_entry is None:
        click.secho(f"No history entry for cycle {cycle}.", fg="red")
        sys.exit(1)

    click.echo(f"Diff: cycle {previous} -> cycle {cycle}")
    click.echo(f"Goal: {curr_entry.goal}")
    click.echo(f"Rationale: {curr_entry.plan_rationale}")
    click.echo()

    # Show task status changes
    click.echo("Task changes:")
    curr_tasks = {t.split(":")[0]: t for t in curr_entry.task_summaries}
    prev_tasks = {t.split(":")[0]: t for t in prev_entry.task_summaries} if prev_entry else {}

    all_task_ids = set(curr_tasks.keys()) | set(prev_tasks.keys())
    for tid in sorted(all_task_ids):
        curr = curr_tasks.get(tid, "(new)")
        prev = prev_tasks.get(tid, "(not present)")
        if curr != prev:
            click.secho(f"  {prev} -> {curr}", fg="yellow" if "(new)" in curr else "cyan")
        else:
            click.echo(f"  {curr}")

    if prev_entry is None:
        click.echo("(no previous cycle to compare)")
        return

    # Show usage diff
    curr_usage = curr_entry.usage
    prev_usage = prev_entry.usage
    click.echo()
    click.echo("Usage delta:")
    click.echo(f"  Calls: {prev_usage.calls} -> {curr_usage.calls} ({curr_usage.calls - prev_usage.calls:+d})")
    click.echo(f"  Tokens: {prev_usage.total_tokens} -> {curr_usage.total_tokens} ({curr_usage.total_tokens - prev_usage.total_tokens:+d})")
    click.echo(f"  Cost: ${prev_usage.cost_usd:.6f} -> ${curr_usage.cost_usd:.6f} (${curr_usage.cost_usd - prev_usage.cost_usd:+.6f})")


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
@click.option("--limit", type=int, default=20, help="Maximum number of history entries to show.")
def history(workspace: Path | None, limit: int) -> None:
    """Show the run history from the persisted state."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.secho("No furrow run state found.", fg="red")
        sys.exit(1)

    if not state.history:
        click.echo("No history available.")
        return

    click.echo(f"Furrow run history (last {min(limit, len(state.history))} of {len(state.history)} cycles):")
    click.echo()

    for entry in state.history[-limit:]:
        click.echo(f"Cycle {entry.cycle}  ({entry.timestamp})")
        click.echo(f"  Goal: {entry.goal}")
        click.echo(f"  Plan: {entry.plan_rationale}")
        click.echo(f"  Tests: {'PASSED' if entry.tests_passed else 'FAILED' if entry.tests_passed is False else 'SKIPPED'} - {entry.test_summary}")
        click.echo(f"  Usage: {entry.usage.calls} calls, {entry.usage.total_tokens} tokens, ${entry.usage.cost_usd:.6f}")
        if entry.task_summaries:
            click.echo("  Tasks:")
            for task_summary in entry.task_summaries:
                click.echo(f"    {task_summary}")
        click.echo()


if __name__ == "__main__":
    main()
