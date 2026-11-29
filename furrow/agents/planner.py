from __future__ import annotations

from furrow.agents.base import BaseAgent
from furrow.agents.parsing import parse_plan
from furrow.agents.prompts import PLANNER_PROMPT, PLANNER_SYSTEM
from furrow.config import Plan, Settings
from furrow.llm import LLMClient
from furrow.logging import get_logger

logger = get_logger(__name__)


class PlannerAgent(BaseAgent):
    """Agent responsible for creating execution plans from goals."""

    def __init__(self, client: LLMClient | None = None, settings: Settings | None = None) -> None:
        super().__init__(name="planner", client=client, settings=settings)

    async def execute(self, goal: str, context: str = "") -> Plan:
        """Create a plan for the given goal.

        Args:
            goal: The high-level goal to plan for
            context: Optional context from previous cycles (e.g., test failures)

        Returns:
            A Plan containing tasks with dependencies
        """

        async def _plan() -> Plan:
            prompt = PLANNER_PROMPT + "\n\nGoal: " + goal
            if context:
                prompt += "\n\nContext:\n" + context

            model = self.settings.planner_model
            self.logger.debug("planning", goal=goal, model=model, has_context=bool(context))
            response = await self.client.complete(prompt, system=PLANNER_SYSTEM, model=model)

            try:
                plan = parse_plan(response)
                self.logger.info(
                    "plan_created", tasks=len(plan.tasks), rationale=plan.rationale[:100]
                )
                return plan
            except ValueError as first:
                self.logger.warning("plan_parse_failed", attempt=1, error=str(first))
                stricter = (
                    prompt
                    + "\n\nYour previous reply could not be parsed. Reply with ONLY a JSON object "
                    + "matching the required shape, no prose, no markdown fences."
                )
                response2 = await self.client.complete(stricter, system=PLANNER_SYSTEM, model=model)
                try:
                    plan = parse_plan(response2)
                    self.logger.info("plan_created_retry", tasks=len(plan.tasks))
                    return plan
                except ValueError as second:
                    raw = response2 if isinstance(response2, str) else str(response2)
                    self.logger.error(
                        "plan_parse_failed", attempt=2, error=str(second), response=raw[:500]
                    )
                    raise ValueError(
                        "Planner output could not be parsed. "
                        f"attempt 1: {first}. attempt 2: {second}. Response: {raw[:500]}"
                    ) from second

        return await self._retry_with_backoff(_plan)

    # Backward compatibility
    async def plan(self, goal: str, context: str = "") -> Plan:
        """Backward compatible method name."""
        return await self.execute(goal, context)