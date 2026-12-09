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
    planner_model: str | None = None,
    worker_model: str | None = None,
    tester_model: str | None = None,
    max_parallel_tasks: int | None = None,
    max_worker_iterations: int | None = None,
    max_retries: int | None = None,
    max_task_retries: int | None = None,
    request_timeout: float | None = None,
    command_timeout: float | None = None,
    test_timeout: float | None = None,
    max_tokens: int | None = None,
    enable_linting: bool | None = None,
    enable_type_checking: bool | None = None,
    commit_on_success: bool | None = None,
    push_on_success: bool | None = None,
    base_branch: str | None = None,
    auto_install_deps: bool | None = None,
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
    if planner_model is not None:
        updates["planner_model"] = planner_model
    if worker_model is not None:
        updates["worker_model"] = worker_model
    if tester_model is not None:
        updates["tester_model"] = tester_model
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
    if enable_linting is not None:
        updates["enable_linting"] = enable_linting
    if enable_type_checking is not None:
        updates["enable_type_checking"] = enable_type_checking
    if commit_on_success is not None:
        updates["commit_on_success"] = commit_on_success
    if push_on_success is not None:
        updates["push_on_success"] = push_on_success
    if base_branch is not None:
        updates["base_branch"] = base_branch
    if auto_install_deps is not None:
        updates["auto_install_deps"] = auto_install_deps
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


def _print_state(state: RunState, verbose: bool = False) -> None:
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
            if verbose:
                if task.result:
                    click.echo(f"    Result: {task.result}")
                if task.error:
                    click.secho(f"    Error:  {task.error}", fg="red")
                if task.attempts > 0:
                    click.echo(f"    Attempts: {task.attempts}")
                if task.started_at:
                    click.echo(f"    Started:  {task.started_at}")
                if task.finished_at:
                    click.echo(f"    Finished: {task.finished_at}")
    else:
        click.echo("Tasks:  (none)")
    if verbose and state.history:
        click.echo("History:")
        for entry in state.history:
            click.echo(f"  Cycle {entry.cycle}: {entry.plan_rationale}")
            if entry.test_summary:
                click.echo(f"    Tests: {entry.test_summary}")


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
    configure_logging(settings.log_level)


@main.command()
@click.argument("goal", required=False)
@click.option("--model", default=None, help="Override the LLM model.")
@click.option("--planner-model", default=None, help="Override the planner model.")
@click.option("--worker-model", default=None, help="Override the worker model.")
@click.option("--tester-model", default=None, help="Override the tester model.")
@click.option("--max-cycles", type=click.IntRange(min=0), default=None, help=MAX_CYCLES_HELP)
@click.option("--max-parallel-tasks", type=click.IntRange(min=1), default=None, help="Max parallel tasks per cycle.")
@click.option("--max-worker-iterations", type=click.IntRange(min=1), default=None, help="Max iterations per worker task.")
@click.option("--max-retries", type=click.IntRange(min=0), default=None, help="Max LLM retries.")
@click.option("--max-task-retries", type=click.IntRange(min=0), default=None, help="Max retries per task.")
@click.option("--request-timeout", type=float, default=None, help="LLM request timeout (seconds).")
@click.option("--command-timeout", type=float, default=None, help="Command execution timeout (seconds).")
@click.option("--test-timeout", type=float, default=None, help="Test command timeout (seconds).")
@click.option("--max-tokens", type=click.IntRange(min=1), default=None, help="Max tokens per LLM response.")
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
@click.option("--resume", is_flag=True, help="Resume the persisted run instead of starting fresh.")
@click.option("--enable-linting/--disable-linting", default=None, help="Enable/disable linting in tests.")
@click.option("--enable-type-checking/--disable-type-checking", default=None, help="Enable/disable type checking in tests.")
@click.option("--commit-on-success/--no-commit-on-success", default=None, help="Auto-commit on successful test run.")
@click.option("--push-on-success/--no-push-on-success", default=None, help="Auto-push on successful test run.")
@click.option("--base-branch", default=None, help="Base branch for version control.")
@click.option("--auto-install-deps/--no-auto-install-deps", default=None, help="Auto-install dependencies before running.")
@click.option("--web", is_flag=True, help="Open web UI instead of running in terminal.")
def start(
    goal: str | None,
    model: str | None,
    planner_model: str | None,
    worker_model: str | None,
    tester_model: str | None,
    max_cycles: int | None,
    max_parallel_tasks: int | None,
    max_worker_iterations: int | None,
    max_retries: int | None,
    max_task_retries: int | None,
    request_timeout: float | None,
    command_timeout: float | None,
    test_timeout: float | None,
    max_tokens: int | None,
    workspace: Path | None,
    resume: bool,
    enable_linting: bool | None,
    enable_type_checking: bool | None,
    commit_on_success: bool | None,
    push_on_success: bool | None,
    base_branch: str | None,
    auto_install_deps: bool | None,
    web: bool,
) -> None:
    """Start a Furrow run for GOAL (prompted for when omitted)."""
    if goal is None and not resume:
        goal = click.prompt("Enter your goal for Furrow")
    elif goal is not None and goal.strip() == "":
        click.secho("Goal cannot be empty.", fg="red")
        raise SystemExit(1)
    
    run_settings = _run_settings(
        model=model,
        max_cycles=max_cycles,
        workspace=workspace,
        planner_model=planner_model,
        worker_model=worker_model,
        tester_model=tester_model,
        max_parallel_tasks=max_parallel_tasks,
        max_worker_iterations=max_worker_iterations,
        max_retries=max_retries,
        max_task_retries=max_task_retries,
        request_timeout=request_timeout,
        command_timeout=command_timeout,
        test_timeout=test_timeout,
        max_tokens=max_tokens,
        enable_linting=enable_linting,
        enable_type_checking=enable_type_checking,
        commit_on_success=commit_on_success,
        push_on_success=push_on_success,
        base_branch=base_branch,
        auto_install_deps=auto_install_deps,
    )
    
    if web:
        # Launch web server
        from furrow.web.server import run
        click.echo(f"Starting Furrow web UI at http://{run_settings.web_host}:{run_settings.web_port}")
        click.echo("Press Ctrl+C to stop.")
        try:
            run(host=run_settings.web_host, port=run_settings.web_port)
        except KeyboardInterrupt:
            pass
        return
    
    _execute(goal=goal or "", run_settings=run_settings, resume=resume)


@main.command()
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
@click.option("--verbose", "-v", is_flag=True, help="Show detailed task information.")
def status(workspace: Path | None, verbose: bool) -> None:
    """Show the state of the persisted Furrow run."""
    run_settings = _run_settings(workspace=workspace)
    store = StateStore(run_settings.state_path())
    state = store.load()
    if state is None:
        click.echo("No furrow run state found.")
        return
    _print_state(state, verbose=verbose)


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
@click.option("--model", default=None, help="Override the LLM model.")
@click.option("--max-parallel-tasks", type=click.IntRange(min=1), default=None, help="Max parallel tasks per cycle.")
@click.option("--enable-linting/--disable-linting", default=None, help="Enable/disable linting in tests.")
@click.option("--enable-type-checking/--disable-type-checking", default=None, help="Enable/disable type checking in tests.")
def resume(
    workspace: Path | None,
    max_cycles: int | None,
    model: str | None,
    max_parallel_tasks: int | None,
    enable_linting: bool | None,
    enable_type_checking: bool | None,
) -> None:
    """Resume the persisted Furrow run."""
    run_settings = _run_settings(
        max_cycles=max_cycles,
        workspace=workspace,
        model=model,
        max_parallel_tasks=max_parallel_tasks,
        enable_linting=enable_linting,
        enable_type_checking=enable_type_checking,
    )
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
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
def web(host: str, port: int, workspace: Path | None) -> None:
    """Run the Furrow web server."""
    from furrow.web.server import run

    run_settings = _run_settings(workspace=workspace)
    # Override with CLI args
    run_settings.web_host = host
    run_settings.web_port = port
    
    try:
        run(host=run_settings.web_host, port=run_settings.web_port)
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
