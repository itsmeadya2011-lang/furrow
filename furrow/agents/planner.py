from __future__ import annotations

from furrow.agents.parsing import parse_plan
from furrow.agents.prompts import PLANNER_PROMPT, PLANNER_SYSTEM
from furrow.config import Plan, Settings, TaskModel
from furrow.config import settings as global_settings
from furrow.llm import LLMClient
from furrow.logging import get_logger

logger = get_logger(__name__)


class PlannerAgent:
    def __init__(self, client: LLMClient | None = None, settings: Settings | None = None) -> None:
        self.settings = settings if settings is not None else global_settings
        self.client = client if client is not None else LLMClient(settings=self.settings)

    async def plan(self, goal: str, context: str = "", existing_tasks: list[TaskModel] | None = None) -> Plan:
        prompt = PLANNER_PROMPT + "\n\nGoal: " + goal
        if context:
            prompt += "\n\nContext:\n" + context
        if existing_tasks:
            # Summarize existing tasks to help the planner understand what's already done
            task_summary = "\n".join(
                f"  {t.id}: {t.status} - {t.description}"
                + (f" (files: {', '.join(t.files)})" if t.files else "")
                for t in existing_tasks
            )
            prompt += f"\n\nExisting tasks:\n{task_summary}"
            prompt += "\n\nPlan the NEXT cycle. Do not re-plan completed tasks. Only add new tasks or modify pending/failed ones."

        model = self.settings.planner_model
        response = await self.client.complete(prompt, system=PLANNER_SYSTEM, model=model)
        try:
            return parse_plan(response)
        except ValueError as first:
            logger.warning("Planner output could not be parsed on first attempt: %s", first)
            stricter = (
                prompt
                + "\n\nYour previous reply could not be parsed. Reply with ONLY a JSON object "
                + "matching the required shape, no prose, no markdown fences."
            )
            response2 = await self.client.complete(stricter, system=PLANNER_SYSTEM, model=model)
            try:
                return parse_plan(response2)
            except ValueError as second:
                logger.error("Planner output could not be parsed on second attempt: %s", second)
                raw = response2 if isinstance(response2, str) else str(response2)
                raise ValueError(
                    "Planner output could not be parsed. "
                    f"attempt 1: {first}. attempt 2: {second}. Response: {raw[:500]}"
                ) from second
