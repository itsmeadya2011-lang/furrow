from __future__ import annotations

from furrow.agents.parsing import parse_plan
from furrow.agents.prompts import PLANNER_PROMPT, PLANNER_SYSTEM
from furrow.config import Plan, Settings, TaskModel
from furrow.config import settings as global_settings
from furrow.llm import LLMClient


class PlannerAgent:
    def __init__(self, client: LLMClient | None = None, settings: Settings | None = None) -> None:
        self.settings = settings if settings is not None else global_settings
        self.client = client if client is not None else LLMClient(settings=self.settings)

    async def plan(
        self,
        goal: str,
        context: str = "",
        history: list[dict] | None = None,
        recent_tasks: list[TaskModel] | None = None,
        test_summary: str | None = None,
        files_changed: list[str] | None = None,
    ) -> Plan:
        """Generate a plan with rich context for better task decomposition.
        
        Args:
            goal: The high-level goal
            context: Additional context (e.g., test failures)
            history: Recent cycle history entries
            recent_tasks: Tasks from the most recent cycle
            test_summary: Summary of the last test run
            files_changed: Files changed in recent cycles
        """
        prompt_parts = [PLANNER_PROMPT, f"\n\nGoal: {goal}"]
        
        if context:
            prompt_parts.append(f"\n\nContext:\n{context}")
        
        # Add recent history for continuity
        if history:
            history_lines = ["\n\nRecent History:"]
            for entry in history[-3:]:  # Last 3 cycles
                history_lines.append(f"  Cycle {entry.get('cycle', '?')}: {entry.get('plan_rationale', '')}")
                for task_summary in entry.get('task_summaries', []):
                    history_lines.append(f"    - {task_summary}")
                test_status = "passed" if entry.get('tests_passed') else ("skipped" if entry.get('test_summary', '').lower().find('skipped') >= 0 else "failed")
                history_lines.append(f"    Tests: {test_status} - {entry.get('test_summary', '')}")
            prompt_parts.append("\n".join(history_lines))
        
        # Add recent task statuses
        if recent_tasks:
            task_lines = ["\n\nRecent Task Status:"]
            for task in recent_tasks:
                status = task.status
                files = f" [{', '.join(task.files_changed)}]" if task.files_changed else ""
                task_lines.append(f"  {task.id}: {status} - {task.description}{files}")
                if task.error and task.status == "failed":
                    task_lines.append(f"    Error: {task.error[:200]}")
            prompt_parts.append("\n".join(task_lines))
        
        # Add test summary
        if test_summary:
            prompt_parts.append(f"\n\nLast Test Run:\n{test_summary}")
        
        # Add files changed
        if files_changed:
            prompt_parts.append(f"\n\nRecently Modified Files:\n{', '.join(files_changed)}")
        
        prompt = "".join(prompt_parts)
        
        model = self.settings.planner_model
        response = await self.client.complete(prompt, system=PLANNER_SYSTEM, model=model)
        try:
            return parse_plan(response)
        except ValueError as first:
            stricter = (
                prompt
                + "\n\nYour previous reply could not be parsed. Reply with ONLY a JSON object "
                + "matching the required shape, no prose, no markdown fences."
            )
            response2 = await self.client.complete(stricter, system=PLANNER_SYSTEM, model=model)
            try:
                return parse_plan(response2)
            except ValueError as second:
                raw = response2 if isinstance(response2, str) else str(response2)
                raise ValueError(
                    "Planner output could not be parsed. "
                    f"attempt 1: {first}. attempt 2: {second}. Response: {raw[:500]}"
                ) from second
