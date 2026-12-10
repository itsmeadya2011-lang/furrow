"""Command line interface for Furrow.

Commands:
    furrow start "<goal>"  start (or resume) an agent run against a goal
    furrow status          show the persisted state of the last run
    furrow resume          continue the persisted run
    furrow reset           delete the persisted run state
    furrow web             serve the web UI
    furrow init            initialize a project with Furrow configuration
    furrow models          show available LLM models and pricing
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
from furrow.costs import DEFAULT_PRICING, PRICING_SNAPSHOT_DATE
from furrow.llm import release_client
from furrow.logging import configure_logging

WORKSPACE_HELP = "Project directory the agent works in."
MAX_CYCLES_HELP = "Maximum number of cycles (0 = unlimited)."
MAX_PARALLEL_HELP = "Maximum number of parallel tasks (default: 5)."
MODEL_HELP = "Override the LLM model (e.g., claude-3-5-haiku-20241022, gpt-4o-mini)."


def _run_settings(
    model: str | None = None,
    max_cycles: int | None = None,
    max_parallel: int | None = None,
    workspace: Path | None = None,
    planner_model: str | None = None,
    worker_model: str | None = None,
    tester_model: str | None = None,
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
    if max_parallel is not None:
        updates["max_parallel_tasks"] = max_parallel
    if workspace is not None:
        updates["workspace"] = Path(workspace)
    if planner_model is not None:
        updates["planner_model"] = planner_model
    if worker_model is not None:
        updates["worker_model"] = worker_model
    if tester_model is not None:
        updates["tester_model"] = tester_model
    merged = {**settings.model_dump(), **updates}
    return Settings.model_validate(merged)


def _print_models() -> None:
    """Print available models and their pricing."""
    click.echo(f"Model pricing (snapshot: {PRICING_SNAPSHOT_DATE})")
    click.echo("")
    for model, pricing in sorted(DEFAULT_PRICING.items()):
        click.echo(f"  {model}")
        click.echo(f"    Input:  ${pricing.input_per_million:.2f} / 1M tokens")
        click.echo(f"    Output: ${pricing.output_per_million:.2f} / 1M tokens")
        click.echo("")
    click.echo("Override with FURROW_MODEL_PRICING environment variable or --model-pricing config.")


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
    configure_logging(settings.log_level)


@main.command()
@click.argument("goal", required=False)
@click.option("--model", default=None, help=MODEL_HELP)
@click.option("--planner-model", default=None, help="Override the planner model.")
@click.option("--worker-model", default=None, help="Override the worker model.")
@click.option("--tester-model", default=None, help="Override the tester model.")
@click.option("--max-cycles", type=click.IntRange(min=0), default=None, help=MAX_CYCLES_HELP)
@click.option("--max-parallel", type=click.IntRange(min=1), default=None, help=MAX_PARALLEL_HELP)
@click.option(
    "--workspace",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help=WORKSPACE_HELP,
)
@click.option("--resume", is_flag=True, help="Resume the persisted run instead of starting fresh.")
@click.option("--test-command", default=None, help="Override the test command (e.g., 'pytest -x').")
def start(
    goal: str | None,
    model: str | None,
    planner_model: str | None,
    worker_model: str | None,
    tester_model: str | None,
    max_cycles: int | None,
    max_parallel: int | None,
    workspace: Path | None,
    resume: bool,
    test_command: str | None,
) -> None:
    """Start a Furrow run for GOAL (prompted for when omitted)."""
    if goal is None:
        goal = click.prompt("Enter your goal for Furrow")
    elif goal.strip() == "":
        click.secho("Goal cannot be empty.", fg="red")
        raise SystemExit(1)
    run_settings = _run_settings(
        model=model,
        planner_model=planner_model,
        worker_model=worker_model,
        tester_model=tester_model,
        max_cycles=max_cycles,
        max_parallel=max_parallel,
        workspace=workspace,
    )
    if test_command:
        run_settings = run_settings.model_copy(update={"test_command": test_command})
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
@click.option("--model", default=None, help=MODEL_HELP)
@click.option("--planner-model", default=None, help="Override the planner model.")
@click.option("--worker-model", default=None, help="Override the worker model.")
@click.option("--tester-model", default=None, help="Override the tester model.")
@click.option("--max-parallel", type=click.IntRange(min=1), default=None, help=MAX_PARALLEL_HELP)
def resume(
    workspace: Path | None,
    max_cycles: int | None,
    model: str | None,
    planner_model: str | None,
    worker_model: str | None,
    tester_model: str | None,
    max_parallel: int | None,
) -> None:
    """Resume the persisted Furrow run with optional overrides."""
    run_settings = _run_settings(
        model=model,
        planner_model=planner_model,
        worker_model=worker_model,
        tester_model=tester_model,
        max_cycles=max_cycles,
        max_parallel=max_parallel,
        workspace=workspace,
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
@click.option("--reload", is_flag=True, help="Enable auto-reload for development.")
def web(host: str, port: int, reload: bool) -> None:
    """Run the Furrow web server."""
    from furrow.web.server import run

    try:
        run(host=host, port=port, reload=reload)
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
def init(workspace: Path | None) -> None:
    """Initialize a project with Furrow configuration files."""
    from furrow.config import settings as global_settings
    target = Path(workspace) if workspace else Path.cwd()
    target.mkdir(parents=True, exist_ok=True)

    # Create .furrow directory for state
    furrow_dir = target / ".furrow"
    furrow_dir.mkdir(exist_ok=True)

    # Create .env.example with Furrow settings
    env_example = target / ".env.example"
    if not env_example.exists():
        env_content = f"""# Furrow Configuration
# Copy this file to .env and customize

# LLM Provider (anthropic, openai, ollama)
FURROW_PROVIDER=anthropic

# Default model (used for all agents unless overridden)
FURROW_MODEL={global_settings.model}

# Per-agent model overrides
# FURROW_PLANNER_MODEL=claude-3-5-haiku-20241022
# FURROW_WORKER_MODEL=claude-3-5-haiku-20241022
# FURROW_TESTER_MODEL=claude-3-5-haiku-20241022

# Maximum cycles (0 = unlimited)
FURROW_MAX_CYCLES=0

# Maximum parallel tasks
FURROW_MAX_PARALLEL_TASKS=5

# Worker iterations per task
FURROW_MAX_WORKER_ITERATIONS=12

# Timeouts (seconds)
FURROW_COMMAND_TIMEOUT=300
FURROW_TEST_TIMEOUT=600
FURROW_REQUEST_TIMEOUT=120

# Logging level (DEBUG, INFO, WARNING, ERROR)
FURROW_LOG_LEVEL=INFO

# Test command override (auto-detected if not set)
# FURROW_TEST_COMMAND=pytest -q

# Model pricing overrides (JSON)
# FURROW_MODEL_PRICING={{\"my-model\": {{\"input_per_million\": 1.0, \"output_per_million\": 2.0}}}}
"""
        env_example.write_text(env_content)
        click.echo(f"Created {env_example}")

    # Create .gitignore entries for .furrow
    gitignore = target / ".gitignore"
    gitignore_entries = [
        "",
        "# Furrow",
        ".furrow/",
    ]
    if gitignore.exists():
        content = gitignore.read_text()
        if ".furrow/" not in content:
            gitignore.write_text(content + "\n" + "\n".join(gitignore_entries))
            click.echo(f"Updated {gitignore} with .furrow/ entry")
    else:
        gitignore.write_text("\n".join(gitignore_entries).strip() + "\n")
        click.echo(f"Created {gitignore}")

    click.echo(f"\nInitialized Furrow in {target}")
    click.echo("Next steps:")
    click.echo("  1. Copy .env.example to .env and add your API keys")
    click.echo("  2. Run 'furrow start \"your goal\"' to begin")
    click.echo("  3. Run 'furrow web' for the web UI")


@main.command()
def models() -> None:
    """Show available LLM models and their pricing."""
    _print_models()


if __name__ == "__main__":
    main()
