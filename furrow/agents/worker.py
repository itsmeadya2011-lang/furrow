"""Worker agent for the Furrow autonomous coding system.

The WorkerAgent executes individual tasks by interacting with an LLM that has
access to tools for reading, writing, searching, and running commands in the
workspace. It handles the conversation loop with the LLM, executes tool calls,
and returns a summary of the work performed.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from furrow.agents.tools import WorkerTools
from furrow.config import Settings, TaskModel, WorkerResult
from furrow.config import settings as global_settings
from furrow.llm import LLMClient, LLMResponse, ToolCall
from furrow.agents.prompts import WORKER_SYSTEM
from furrow.agents.command_policy import (
    MAX_LIST_ENTRIES,
    _extract_command_substitutions,
)
from furrow.agents.tools import WorkerTools
import json
from furrow.logging import get_logger

logger = get_logger(__name__)

# Stop reasons that indicate the model response was truncated, so a worker
# turn with no tool calls is a failure rather than a completed task.
TRUNCATED_STOP_REASONS = frozenset({"max_tokens", "length"})


class WorkerAgent:
    """Executes a single task using an LLM with tool access."""

    def __init__(
        self,
        task: TaskModel,
        client: LLMClient | None = None,
        settings: Settings | None = None,
        workspace: Path | None = None,
        goal: str = "",
    ) -> None:
        self.task = task
        self.settings = settings if settings is not None else global_settings
        self.workspace = Path(workspace) if workspace is not None else Path(self.settings.workspace)
        self.client = client if client is not None else LLMClient(settings=self.settings)
        self.goal = goal
        self.files_changed: set[str] = set()

    async def run(self) -> WorkerResult:
        """Run the worker agent to completion."""
        try:
            return await self._run()
        except Exception as exc:  # pragma: no cover - defensive
            return WorkerResult(summary=str(exc), success=False, error=str(exc), iterations=0)

    async def _run(self) -> WorkerResult:
        """Internal run loop with error handling."""
        max_iters = self.settings.max_worker_iterations
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": self._initial_text(),
            }
        ]
        iterations = 0
        tools = WorkerTools(
            client=self.client,
            settings=self.settings,
            workspace=self.workspace,
            goal=self.goal,
        )

        for i in range(max_iters):
            iterations = i + 1
            response: LLMResponse = await self.client.chat(
                messages, tools=tools.get_tool_definitions(), system=WORKER_SYSTEM, model=self.settings.worker_model
            )
            if not response.tool_calls:
                summary = response.text.strip() if response.text.strip() else "Task completed."
                if response.stop_reason in TRUNCATED_STOP_REASONS:
                    return WorkerResult(
                        summary=summary,
                        success=False,
                        files_changed=sorted(tools.files_changed),
                        iterations=iterations,
                        error=f"worker response truncated (stop_reason={response.stop_reason})",
                    )
                return WorkerResult(
                    summary=summary,
                    success=True,
                    files_changed=sorted(tools.files_changed),
                    iterations=iterations,
                )
            # append assistant turn
            blocks: list[dict[str, Any]] = []
            if response.text:
                blocks.append({"type": "text", "text": response.text})
            for tc in response.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                )
            messages.append({"role": "assistant", "content": blocks})

            # execute tools
            result_blocks: list[dict[str, Any]] = []
            for tc in response.tool_calls:
                result = await tools.execute_tool(tc)
                result_blocks.append(
                    {"type": "tool_result", "tool_use_id": tc.id, "content": result}
                )
            messages.append({"role": "user", "content": result_blocks})

        # budget exhausted: the worker was truncated, so this is NOT a success.
        # Reporting success here would make the orchestrator mark the task as
        # completed instead of retrying it.
        return WorkerResult(
            summary="worker iteration budget exhausted",
            success=False,
            files_changed=sorted(tools.files_changed),
            iterations=max_iters,
            error="worker iteration budget exhausted",
        )

    def _initial_text(self) -> str:
        """Build the initial prompt for the worker."""
        parts = []
        if self.goal:
            parts.append(f"Overall goal: {self.goal}")
        parts.append(f"Task: {self.task.description}")
        parts.append(f"Files to touch: {', '.join(self.task.files) if self.task.files else 'any'}")
        parts.append(f"Workspace: {self.workspace}")
        return "\n".join(parts)

    # Backward-compatible delegation methods for tests
    def _create_tools(self) -> WorkerTools:
        """Create a WorkerTools instance for direct method access (test compatibility)."""
        return WorkerTools(
            client=self.client,
            settings=self.settings,
            workspace=self.workspace,
            goal=self.goal,
        )

    async def _execute_tool(self, tc: ToolCall) -> str:
        """Execute a tool call directly (test compatibility)."""
        tools = self._create_tools()
        return await tools.execute_tool(tc)

    async def _run_command(self, command: str) -> str:
        """Run a command directly (test compatibility)."""
        tools = self._create_tools()
        return await tools._run_command(command)

    async def _list_files(self, path: str) -> str:
        """List files directly (test compatibility)."""
        tools = self._create_tools()
        return await tools._list_files(path)

    async def _read_file(self, path: str) -> str:
        """Read a file directly (test compatibility)."""
        tools = self._create_tools()
        return await tools._read_file(path)

    async def _write_file(self, path: str, content: str) -> str:
        """Write a file directly (test compatibility)."""
        tools = self._create_tools()
        return await tools._write_file(path, content)

    async def _search(self, pattern: str, path: str) -> str:
        """Search files directly (test compatibility)."""
        tools = self._create_tools()
        return await tools._search(pattern, path)

    async def _delete_file(self, path: str) -> str:
        """Delete a file directly (test compatibility)."""
        tools = self._create_tools()
        return await tools._delete_file(path)

    # Backward-compatible static methods for tests
    @staticmethod
    def _coerce_tool_args(arguments: Any) -> dict[str, Any] | None:
        """Coerce tool arguments to a dict, handling string JSON (test compatibility)."""
        if arguments is None:
            return {}
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            text = arguments.strip()
            if not text:
                return {}
            try:
                parsed = json.loads(text)
            except (ValueError, RecursionError):
                return None
            if isinstance(parsed, dict):
                return parsed
            return None
        return None

    @staticmethod
    async def _kill_process_tree(proc: Any, new_session: bool) -> None:
        """Kill a timed-out command together with every process it spawned (test compatibility)."""
        return await _kill_process_tree_impl(proc, new_session)

    @staticmethod
    def _coerce_tool_args(arguments: Any) -> dict[str, Any] | None:
        """Coerce tool arguments to a dict, handling string JSON (test compatibility)."""
        return WorkerTools._coerce_tool_args(arguments)

    @classmethod
    async def _kill_process_tree(cls, proc: asyncio.subprocess.Process, new_session: bool) -> None:
        """Kill a timed-out command together with every process it spawned (test compatibility)."""
        await WorkerTools._kill_process_tree(proc, new_session)