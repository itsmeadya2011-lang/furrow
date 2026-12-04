"""Furrow - autonomous coding agent with an infinite parallel development loop.

Furrow is an autonomous coding system that breaks down high-level goals into
parallelizable tasks, executes them with worker agents, runs tests to verify
correctness, and iterates until the goal is achieved or a stopping condition
is met.

Main components:
- Orchestrator: Coordinates the plan-execute-test loop
- PlannerAgent: Breaks goals into tasks
- WorkerAgent: Implements tasks using tools (read/write/run/search)
- TesterAgent: Runs test suites and determines pass/fail
- Web UI: Real-time monitoring via FastAPI + WebSocket
- CLI: Command-line interface for running and managing runs

Example:
    >>> from furrow import Orchestrator, Settings
    >>> settings = Settings(max_cycles=5)
    >>> orchestrator = Orchestrator(goal="Build a REST API", settings=settings)
    >>> result = await orchestrator.run()
"""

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
)
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import RunState, StateStore
from furrow.llm import LLMClient, LLMResponse, ToolCall

__all__ = [
    "LLMClient",
    "LLMResponse",
    "ToolCall",
    "Orchestrator",
    "Plan",
    "Provider",
    "RunResult",
    "RunState",
    "Settings",
    "StateStore",
    "TaskModel",
    "TaskStatus",
    "TestResult",
    "Usage",
    "WorkerResult",
]
