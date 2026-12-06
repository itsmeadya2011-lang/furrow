"""Command line interface for Furrow.

Commands:
    furrow start "<goal>"  start (or resume) an agent run against a goal
    furrow status          show the persisted state of the last run
    furrow resume          continue the persisted run
    furrow web             serve the web UI
"""

from __future__ import annotations

import asyncio
import sys
import time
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

# Unicode symbols for better visual feedback
SYMBOLS = {
    "cycle": "🔄",
    "task": "📋",
    "completed": "✅",
    "failed": "❌",
    "blocked": "⏸️",
    "running": "▶️",
    "pending": "⏳",
    "test_passed": "✅",
    "test_failed": "❌",
    "test_skipped": "⏭️",
    "summary": "📊",
    "usage": "💰",
    "files": "📁",
    "goal": "🎯",
    "stop": "🛑",
    "time": "⏱️",
}

# Color mapping for task statuses
STATUS_COLORS = {
    "completed": "green",
    "failed": "red",
    "blocked": "yellow",
    "running": "blue",
    "pending": "bright_black",
    "skipped": "bright_black",
}

# Color mapping for test results
TEST_COLORS = {
    "passed": "green",
    "failed": "red",
    "skipped": "yellow",
}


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


def _format_duration(seconds: float) -> str:
    """Format a duration in seconds to a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        mins = int(seconds // 60)
        secs = seconds % 60
        return f"{mins}m {secs:.0f}s"
    else:
        hours = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        return f"{hours}h {mins}m"


def _print_summary(result: RunResult, start_time: float | None = None) -> None:
    """Print the summary of a finished run with enhanced formatting."""
    click.echo()
    click.secho(f"{SYMBOLS['summary']}  Run Summary", fg="bright_cyan", bold=True)
    click.secho("─" * 50, fg="bright_black")
    
    click.echo(f"  {SYMBOLS['cycle']} Cycles:          {result.cycles}")
    click.echo(f"  {SYMBOLS['completed']} Tasks completed:  {result.tasks_completed}")
    click.echo(f"  {SYMBOLS['failed']} Tasks failed:     {result.tasks_failed}")
    blocked = getattr(result, "tasks_blocked", 0) or 0
    click.echo(f"  {SYMBOLS['blocked']} Tasks blocked:    {blocked}")
    click.echo(f"  {SYMBOLS['stop']} Stopped reason:   {result.stopped_reason}")
    
    skipped = bool(getattr(result, "skipped", False))
    tests_run = getattr(result, "tests_run", 0) or 0
    text, colour = _result_line(result.passed, skipped, tests_run)
    test_icon = SYMBOLS["test_passed"] if (result.passed and not skipped) else (SYMBOLS["test_skipped"] if skipped else SYMBOLS["test_failed"])
    click.secho(f"  {test_icon} Result: {text}", fg=colour)
    
    if start_time:
        elapsed = time.time() - start_time
        click.echo(f"  {SYMBOLS['time']} Duration:         {_format_duration(elapsed)}")
    
    usage = getattr(result, "usage", None)
    if usage is not None and usage.calls > 0:
        click.echo(f"  {SYMBOLS['usage']} LLM usage:        {usage.calls} calls, {usage.total_tokens} tokens "
            f"(in {usage.input_tokens} / out {usage.output_tokens})")
        cost = float(getattr(usage, "cost_usd", 0.0) or 0.0)
        if cost > 0:
            click.echo(f"  {SYMBOLS['usage']} LLM cost:         ${cost:.6f}")
    
    files_changed = getattr(result, "files_changed", None) or []
    if files_changed:
        click.echo(f"  {SYMBOLS['files']} Files changed:    {len(files_changed)} file(s)")
        for f in files_changed:
            click.echo(f"    └─ {f}")
    
    if result.summary:
        click.echo(f"  Summary: {result.summary}")
    click.secho("─" * 50, fg="bright_black")


def _print_state(state: RunState) -> None:
    """Print the persisted run state with enhanced formatting."""
    click.echo()
    click.secho(f"{SYMBOLS['summary']}  Furrow Run Status", fg="bright_cyan", bold=True)
    click.secho("─" * 50, fg="bright_black")
    
    click.echo(f"  {SYMBOLS['goal']} Original goal: {state.original_goal}")
    click.echo(f"  Current goal:  {state.goal}")
    click.echo(f"  {SYMBOLS['cycle']} Cycles:        {state.cycles}")
    click.echo(f"  {SYMBOLS['time']} Updated:       {state.updated_at}")
    
    tests_run = getattr(state, "tests_run", 0) or 0
    skipped = bool(getattr(state, "last_skipped", False))
    passed = getattr(state, "last_passed", None)
    text, colour = _result_line(passed=passed, skipped=skipped, tests_run=tests_run)
    test_icon = SYMBOLS["test_passed"] if (passed and not skipped) else (SYMBOLS["test_skipped"] if skipped else SYMBOLS["test_failed"])
    click.echo(f"  Tests run:     {tests_run}")
    click.secho(f"  {test_icon} Result:        {text}", fg=colour)
    
    last_summary = " ".join((getattr(state, "last_summary", "") or "").split())
    if last_summary:
        click.echo(f"  Last test:     {last_summary}")
    
    usage = getattr(state, "usage", None)
    if usage is not None and usage.calls > 0:
        click.echo(f"  {SYMBOLS['usage']} LLM usage:       {usage.calls} calls, {usage.total_tokens} tokens")
        cost = float(getattr(usage, "cost_usd", 0.0) or 0.0)
        if cost > 0:
            click.echo(f"  {SYMBOLS['usage']} LLM cost:        ${cost:.6f}")
    
    if state.tasks:
        click.echo(f"  {SYMBOLS['task']} Tasks:")
        for task in state.tasks:
            files_changed = getattr(task, "files_changed", None) or []
            status_color = STATUS_COLORS.get(task.status, "white")
            status_icon = {
                "completed": SYMBOLS["completed"],
                "failed": SYMBOLS["failed"],
                "blocked": SYMBOLS["blocked"],
                "running": SYMBOLS["running"],
                "pending": SYMBOLS["pending"],
                "skipped": SYMBOLS["pending"],
            }.get(task.status, "•")
            
            line = f"    {status_icon} {task.id}  "
            click.secho(line, nl=False, fg=status_color)
            click.echo(f"{task.description}", nl=False)
            
            if task.attempts > 1:
                click.secho(f" (attempts: {task.attempts})", fg="yellow", nl=False)
            
            if files_changed:
                click.echo(f"  [{', '.join(files_changed)}]")
            else:
                click.echo()
    else:
        click.echo("  Tasks:  (none)")
    
    click.secho("─" * 50, fg="bright_black")


class ProgressTracker:
    """Track and display progress during a run."""
    
    def __init__(self, total_cycles: int | None = None) -> None:
        self.total_cycles = total_cycles
        self.current_cycle = 0
        self.cycle_start_time: float | None = None
        self.task_start_times: dict[str, float] = {}
        self.start_time = time.time()
    
    def cycle_started(self, cycle: int, total_tasks: int) -> None:
        self.current_cycle = cycle
        self.cycle_start_time = time.time()
        click.echo()
        if self.total_cycles:
            click.secho(f"{SYMBOLS['cycle']}  Cycle {cycle}/{self.total_cycles}  ({total_tasks} tasks)", 
                       fg="bright_cyan", bold=True)
        else:
            click.secho(f"{SYMBOLS['cycle']}  Cycle {cycle}  ({total_tasks} tasks)", 
                       fg="bright_cyan", bold=True)
        click.secho("─" * 40, fg="bright_black")
    
    def task_started(self, task_id: str, description: str) -> None:
        self.task_start_times[task_id] = time.time()
        click.echo(f"  {SYMBOLS['running']} {task_id}: {description}", nl=False)
    
    def task_finished(self, task_id: str, status: str, summary: str = "") -> None:
        elapsed = time.time() - self.task_start_times.get(task_id, time.time())
        status_color = STATUS_COLORS.get(status, "white")
        status_icon = {
            "completed": SYMBOLS["completed"],
            "failed": SYMBOLS["failed"],
            "blocked": SYMBOLS["blocked"],
            "pending": SYMBOLS["pending"],
        }.get(status, "•")
        
        # Clear the running line and show result
        click.echo(f"\r  {status_icon} {task_id}: ", nl=False)
        click.secho(f"{status.upper()}", fg=status_color, nl=False)
        click.echo(f" ({elapsed:.1f}s)")
        if summary and status == "completed":
            click.echo(f"    └─ {summary[:80]}")
        elif summary and status == "failed":
            click.secho(f"    └─ Error: {summary[:80]}", fg="red")
    
    def test_started(self) -> None:
        click.echo()
        click.echo(f"  {SYMBOLS['test_passed']} Running tests...", nl=False)
    
    def test_finished(self, passed: bool | None, skipped: bool, summary: str) -> None:
        if skipped:
            icon = SYMBOLS["test_skipped"]
            color = "yellow"
            text = "SKIPPED"
        elif passed:
            icon = SYMBOLS["test_passed"]
            color = "green"
            text = "PASSED"
        else:
            icon = SYMBOLS["test_failed"]
            color = "red"
            text = "FAILED"
        
        click.echo(f"\r  {icon} Tests: ", nl=False)
        click.secho(text, fg=color, nl=False)
        click.echo(f" - {summary[:100]}")
    
    def state_saved(self, path: str) -> None:
        click.secho(f"  💾 State saved: {path}", fg="bright_black")
    
    def log(self, message: str) -> None:
        click.secho(f"  📝 {message}", fg="bright_black")
    
    def error(self, message: str) -> None:
        click.secho(f"  ⚠️  {message}", fg="red")
    
    def final_elapsed(self) -> float:
        return time.time() - self.start_time


async def _run_and_release(orchestrator: Orchestrator, progress: ProgressTracker | None = None) -> RunResult:
    """Run an orchestrator and release its LLM client afterwards.

    The client is closed in a ``finally`` block, so its HTTP connections are
    released even when the run raises.
    """
    try:
        # Monkey-patch the orchestrator's event bus to use our progress tracker
        if progress and hasattr(orchestrator, "event_bus") and orchestrator.event_bus is not None:
            original_emit = orchestrator.event_bus.emit
            
            def progress_emit(event):
                from furrow.core.events import EventType
                if event.type == EventType.CYCLE_STARTED:
                    progress.cycle_started(event.data.get("cycle", 0), 0)
                elif event.type == EventType.PLAN_CREATED:
                    # Update task count for the current cycle
                    pass
                elif event.type == EventType.TASK_STARTED:
                    progress.task_started(event.data.get("task", ""), "")
                elif event.type == EventType.TASK_FINISHED:
                    progress.task_finished(
                        event.data.get("task", ""),
                        "completed" if event.data.get("success") else "failed",
                        event.data.get("summary", "")
                    )
                elif event.type == EventType.TEST_STARTED:
                    progress.test_started()
                elif event.type == EventType.TEST_FINISHED:
                    progress.test_finished(
                        event.data.get("passed"),
                        False,
                        event.data.get("summary", "")
                    )
                elif event.type == EventType.STATE_SAVED:
                    progress.state_saved(event.data.get("path", ""))
                elif event.type == EventType.LOG:
                    progress.log(event.message)
                elif event.type == EventType.ERROR:
                    progress.error(event.message)
                original_emit(event)
            
            orchestrator.event_bus.emit = progress_emit
        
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
    
    max_cycles = run_settings.max_cycles if run_settings.max_cycles > 0 else None
    progress = ProgressTracker(total_cycles=max_cycles)
    
    try:
        result = asyncio.run(_run_and_release(orchestrator, progress))
    except KeyboardInterrupt:
        click.echo()
        click.secho(f"  {SYMBOLS['stop']} Furrow stopped by user.", fg="yellow")
        sys.exit(0)
    except Exception as exc:
        click.echo()
        click.secho(f"  {SYMBOLS['failed']} Furrow failed: {exc}", fg="red")
        sys.exit(1)
    
    elapsed = progress.final_elapsed()
    _print_summary(result, start_time=time.time() - elapsed)
    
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
@click.option("--quiet", "-q", is_flag=True, help="Suppress progress output, only show summary.")
def start(
    goal: str | None,
    model: str | None,
    max_cycles: int | None,
    workspace: Path | None,
    resume: bool,
    quiet: bool,
) -> None:
    """Start a Furrow run for GOAL (prompted for when omitted)."""
    if goal is None:
        goal = click.prompt("Enter your goal for Furrow")
    elif goal.strip() == "":
        click.secho("Goal cannot be empty.", fg="red")
        raise SystemExit(1)
    run_settings = _run_settings(model=model, max_cycles=max_cycles, workspace=workspace)
    if quiet:
        # Run without progress tracking for quiet mode
        _execute_quiet(goal=goal, run_settings=run_settings, resume=resume)
    else:
        _execute(goal=goal, run_settings=run_settings, resume=resume)


def _execute_quiet(goal: str, run_settings: Settings, resume: bool) -> None:
    """Run the orchestrator quietly and print only the summary."""
    store = StateStore(run_settings.state_path())
    orchestrator = Orchestrator(
        goal=goal,
        settings=run_settings,
        state_store=store,
        resume=resume,
    )
    start_time = time.time()
    try:
        result = asyncio.run(_run_and_release(orchestrator))
    except KeyboardInterrupt:
        click.echo("Furrow stopped by user.")
        sys.exit(0)
    except Exception as exc:
        click.secho(f"Furrow failed: {exc}", fg="red")
        sys.exit(1)
    elapsed = time.time() - start_time
    _print_summary(result, start_time=time.time() - elapsed)
    skipped = bool(getattr(result, "skipped", False))
    tests_run = getattr(result, "tests_run", 0) or 0
    if skipped or result.passed or tests_run == 0:
        sys.exit(0)
    else:
        sys.exit(1)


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
        click.secho(f"✅ Cleared saved furrow run state: {store.path}", fg="green")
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


if __name__ == "__main__":
    main()