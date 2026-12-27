"""Furrow - autonomous coding agent with an infinite parallel development loop."""

from furrow.config import (
    Plan,
    Provider,
    RunResult,
    Settings,
    TaskModel,
    TaskStatus,
    TestResult,
    Usage,
    WorkerResult,
    settings,
)
from furrow.core.events import Event, EventBus, EventType
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import HistoryEntry, RunState, StateStore
from furrow.agents.planner import PlannerAgent
from furrow.agents.tester import TesterAgent
from furrow.agents.worker import WorkerAgent, is_command_denied, resolve_in_workspace
from furrow.llm import LLMClient
from furrow.plugins import ToolPlugin, build_worker_tools, load_plugins

__version__ = "0.1.0"

__all__ = [
    "Plan",
    "Provider",
    "RunResult",
    "Settings",
    "TaskModel",
    "TaskStatus",
    "TestResult",
    "Usage",
    "WorkerResult",
    "settings",
    "Event",
    "EventBus",
    "EventType",
    "Orchestrator",
    "HistoryEntry",
    "RunState",
    "StateStore",
    "PlannerAgent",
    "TesterAgent",
    "WorkerAgent",
    "is_command_denied",
    "resolve_in_workspace",
    "LLMClient",
    "ToolPlugin",
    "build_worker_tools",
    "load_plugins",
    "__version__",
]


def run(
    goal: str,
    *,
    max_cycles: int = 0,
    max_parallel_tasks: int = 5,
    max_worker_iterations: int = 12,
    max_task_retries: int = 1,
    workspace: str | None = None,
) -> RunResult:
    """Convenience entry point for running Furrow programmatically.

    Builds settings, constructs an orchestrator, runs it to completion, and
    returns the :class:`RunResult`.  The LLM client is released automatically.

    Example::

        import asyncio
        from furrow import run

        result = asyncio.run(run("Add a CLI --version flag", max_cycles=3))
        print(result.passed, result.tasks_completed, result.files_changed)
    """
    import asyncio

    from furrow.cli.main import _run_settings, _run_and_release
    from furrow.core.state import StateStore

    run_settings = _run_settings(
        max_cycles=max_cycles,
        max_parallel_tasks=max_parallel_tasks,
        max_worker_iterations=max_worker_iterations,
        max_task_retries=max_task_retries,
        workspace=workspace,
    )
    store = StateStore(run_settings.state_path())
    orchestrator = Orchestrator(
        goal=goal,
        settings=run_settings,
        state_store=store,
    )
    return asyncio.run(_run_and_release(orchestrator))
