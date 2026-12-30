"""Shared run-settings construction for the CLI and web server.

Both ``furrow start``/``furrow resume`` and the web ``POST /api/start`` /
``WS /ws`` endpoints build a validated :class:`furrow.config.Settings` object
from optional tuning overrides. This module holds the single implementation so
the two entry points cannot drift apart.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import ValidationError

from furrow.config import Settings, settings


def build_run_settings(
    *,
    model: str | None = None,
    max_cycles: int | None = None,
    workspace: Path | None = None,
    max_parallel_tasks: int | None = None,
    max_worker_iterations: int | None = None,
    max_retries: int | None = None,
    max_task_retries: int | None = None,
    request_timeout: float | None = None,
    command_timeout: float | None = None,
    test_timeout: float | None = None,
    max_tokens: int | None = None,
    max_cost_usd: float | None = None,
    planner_model: str | None = None,
    worker_model: str | None = None,
    tester_model: str | None = None,
    test_command: str | None = None,
) -> Settings:
    """Return a validated copy of the global settings with overrides applied.

    The module level ``settings`` object is never mutated: a fresh validated
    instance is constructed for this run only.

    Precedence: a provided ``model`` sets all three roles (planner, worker,
    tester); a non-None per-role parameter then wins over ``model`` for that
    role alone. Unspecified roles keep ``model``/default behavior.

    Parameters
    ----------
    max_cost_usd:
        Maximum total USD the run may spend before stopping (> 0; unset =
        unlimited). Kept as ``max_cost_usd`` internally; callers that use the
        legacy ``max_cost`` spelling should map it here before calling.
    """
    if all(
        value is None
        for value in (
            model,
            max_cycles,
            workspace,
            max_parallel_tasks,
            max_worker_iterations,
            max_retries,
            max_task_retries,
            request_timeout,
            command_timeout,
            test_timeout,
            max_tokens,
            max_cost_usd,
            planner_model,
            worker_model,
            tester_model,
            test_command,
        )
    ):
        return settings

    updates: dict[str, Any] = {}
    if model is not None:
        updates["model"] = model
        updates["planner_model"] = model
        updates["worker_model"] = model
        updates["tester_model"] = model
    if max_cycles is not None:
        updates["max_cycles"] = max_cycles
    if workspace is not None:
        updates["workspace"] = Path(workspace)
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
    if max_cost_usd is not None:
        updates["max_cost_usd"] = max_cost_usd
    if planner_model is not None:
        updates["planner_model"] = planner_model
    if worker_model is not None:
        updates["worker_model"] = worker_model
    if tester_model is not None:
        updates["tester_model"] = tester_model
    if test_command is not None:
        updates["test_command"] = test_command
    merged = {**settings.model_dump(), **updates}
    return Settings.model_validate(merged)
