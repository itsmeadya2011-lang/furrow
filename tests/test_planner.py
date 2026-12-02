from __future__ import annotations

import asyncio

from furrow.agents.planner import PlannerAgent
from furrow.config import Plan, Settings


class FakeLLMClient:
    def __init__(self, response="", raises=None, responses=None):
        self.responses = responses if responses is not None else [response]
        self.raises = raises
        self.prompts = []
        self.models = []
        self._call_count = 0

    async def complete(self, prompt, system="", model=None):
        self.prompts.append(prompt)
        self.models.append(model)
        if self.raises:
            raise self.raises
        if self._call_count < len(self.responses):
            result = self.responses[self._call_count]
            self._call_count += 1
            return result
        return self.responses[-1]  # Return last response if more calls than responses


def run(coro):
    """Run a coroutine to completion on a fresh event loop."""
    return asyncio.run(coro)


def test_valid_json():
    client = FakeLLMClient(
        response='{"tasks":[{"id":"1","description":"do thing"}],"rationale":"r"}'
    )
    s = Settings(_env_file=None)
    agent = PlannerAgent(client=client, settings=s)
    plan = run(agent.plan("goal"))
    assert isinstance(plan, Plan)
    assert len(plan.tasks) == 1
    assert plan.tasks[0].id == "1"


def test_fenced_json():
    client = FakeLLMClient(response='```json\n{"tasks":[],"rationale":"x"}\n```')
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert plan.tasks == []


def test_prose_surrounded():
    client = FakeLLMClient(
        response='Here is plan: {"tasks":[{"id":"2","description":"d"}],"rationale":"y"} thanks'
    )
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert plan.tasks[0].id == "2"


def test_invalid_twice_raises():
    client = FakeLLMClient(response="not json at all")
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    try:
        run(agent.plan("g"))
        raised = False
    except ValueError as e:
        raised = True
        assert "not json" in str(e) or "response" in str(e).lower() or len(str(e)) > 0
    assert raised


def test_context_included():
    client = FakeLLMClient(response='{"tasks":[],"rationale":""}')
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    run(agent.plan("g", context="FAILING TESTS"))
    assert "FAILING TESTS" in client.prompts[0]


def test_uses_planner_model():
    client = FakeLLMClient(response='{"tasks":[],"rationale":""}')
    s = Settings(_env_file=None, planner_model="my-model")
    agent = PlannerAgent(client=client, settings=s)
    run(agent.plan("g"))
    assert client.models[0] == "my-model"


def test_empty_goal_returns_empty_plan():
    client = FakeLLMClient(response='{"tasks":[],"rationale":"empty goal"}')
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan(""))
    assert plan.tasks == []
    assert plan.rationale == "empty goal"


def test_missing_rationale_defaults_to_empty():
    client = FakeLLMClient(response='{"tasks":[{"id":"1","description":"d"}]}')
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert plan.rationale == ""


def test_missing_tasks_defaults_to_empty():
    client = FakeLLMClient(response='{"rationale":"no tasks"}')
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert plan.tasks == []


def test_task_with_dependencies():
    response = {
        "tasks": [
            {"id": "1", "description": "first", "dependencies": []},
            {"id": "2", "description": "second", "dependencies": ["1"]},
            {"id": "3", "description": "third", "dependencies": ["1", "2"]},
        ],
        "rationale": "ordered"
    }
    import json
    client = FakeLLMClient(response=json.dumps(response))
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert len(plan.tasks) == 3
    assert plan.tasks[1].dependencies == ["1"]
    assert plan.tasks[2].dependencies == ["1", "2"]


def test_task_with_files():
    response = {
        "tasks": [
            {"id": "1", "description": "write file", "files": ["src/a.py", "tests/test_a.py"]},
        ],
        "rationale": "files"
    }
    import json
    client = FakeLLMClient(response=json.dumps(response))
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert plan.tasks[0].files == ["src/a.py", "tests/test_a.py"]


def test_plan_retry_on_parse_failure():
    """Planner should retry once with stricter prompt on parse failure."""
    client = FakeLLMClient(
        responses=[
            "not valid json",
            '{"tasks":[{"id":"1","description":"retry works"}],"rationale":"retry"}'
        ]
    )
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert len(client.prompts) == 2  # first attempt + retry
    assert plan.tasks[0].description == "retry works"


def test_plan_raises_on_second_parse_failure():
    """Planner should raise after two failed parse attempts."""
    client = FakeLLMClient(responses=["not json", "also not json"])
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    try:
        run(agent.plan("g"))
        assert False, "should have raised"
    except ValueError as e:
        assert "Planner output could not be parsed" in str(e)
        assert "attempt 1" in str(e) and "attempt 2" in str(e)


def test_large_number_of_tasks():
    """Planner should handle plans with many tasks."""
    tasks = [{"id": str(i), "description": f"task {i}"} for i in range(50)]
    import json
    client = FakeLLMClient(response=json.dumps({"tasks": tasks, "rationale": "many"}))
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert len(plan.tasks) == 50


def test_special_characters_in_description():
    """Task descriptions with special characters should parse correctly."""
    import json
    client = FakeLLMClient(response=json.dumps({
        "tasks": [{"id": "1", "description": "fix 'quotes' and \"double\" and <tags>"}],
        "rationale": "special chars"
    }))
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert "quotes" in plan.tasks[0].description
    assert "double" in plan.tasks[0].description
