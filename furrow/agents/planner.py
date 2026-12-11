from __future__ import annotations

from furrow.agents.parsing import parse_plan
from furrow.agents.prompts import PLANNER_PROMPT, PLANNER_SYSTEM
from furrow.config import Plan, Settings
from furrow.config import settings as global_settings
from furrow.llm import LLMClient


class PlannerAgent:
    def __init__(self, client: LLMClient | None = None, settings: Settings | None = None) -> None:
        self.settings = settings if settings is not None else global_settings
        self.client = client if client is not None else LLMClient(settings=self.settings)

    async def plan(self, goal: str, context: str = "") -> Plan:
        prompt = PLANNER_PROMPT + "\n\nGoal: " + goal
        if context:
            prompt += "\n\nContext:\n" + context

        model = self.settings.planner_model
        response = await self.client.complete(prompt, system=PLANNER_SYSTEM, model=model)
        try:
            plan = parse_plan(response)
        except ValueError as first:
            stricter = (
                prompt
                + "\n\nYour previous reply could not be parsed. Reply with ONLY a JSON object "
                + "matching the required shape, no prose, no markdown fences."
            )
            response2 = await self.client.complete(stricter, system=PLANNER_SYSTEM, model=model)
            try:
                plan = parse_plan(response2)
            except ValueError as second:
                raw = response2 if isinstance(response2, str) else str(response2)
                raise ValueError(
                    "Planner output could not be parsed. "
                    f"attempt 1: {first}. attempt 2: {second}. Response: {raw[:500]}"
                ) from second
        
        # Validate the plan for dependency cycles
        validate_dependencies(plan.tasks)
        return plan


def validate_dependencies(tasks: list) -> None:
    """Validate task dependencies for cycles and missing references.
    
    Raises:
        ValueError: If a cycle is detected or a dependency references a non-existent task.
    """
    if not tasks:
        return
    
    task_ids = {t.id for t in tasks}
    id_to_task = {t.id: t for t in tasks}
    
    # Check for missing dependencies
    for task in tasks:
        for dep in task.dependencies:
            if dep not in task_ids:
                raise ValueError(f"Task {task.id} depends on non-existent task: {dep}")
    
    # Detect cycles using DFS
    visited = set()
    rec_stack = set()
    
    def dfs(task_id: str) -> bool:
        visited.add(task_id)
        rec_stack.add(task_id)
        
        task = id_to_task[task_id]
        for dep in task.dependencies:
            if dep not in visited:
                if dfs(dep):
                    return True
            elif dep in rec_stack:
                # Found a cycle
                raise ValueError(f"Dependency cycle detected involving task: {task_id} -> {dep}")
        
        rec_stack.remove(task_id)
        return False
    
    for task in tasks:
        if task.id not in visited:
            dfs(task.id)
