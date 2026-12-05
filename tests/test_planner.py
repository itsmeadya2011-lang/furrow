from __future__ import annotations

import asyncio

from furrow.agents.planner import PlannerAgent
from furrow.config import Plan, Settings


class FakeLLMClient:
    def __init__(self, response="", raises=None):
        self.response = response
        self.raises = raises
        self.prompts = []
        self.models = []

    async def complete(self, prompt, system="", model=None):
        self.prompts.append(prompt)
        self.models.append(model)
        if self.raises:
            raise self.raises
        return self.response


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


class SequenceLLMClient:
    """Fake client that returns a different response on each ``complete`` call.

    Mirrors :class:`FakeLLMClient` (records prompts/models) but pops from a
    list of queued responses so retry behavior can be exercised.
    """

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.models = []
        self.calls = 0

    async def complete(self, prompt, system="", model=None):
        self.prompts.append(prompt)
        self.models.append(model)
        self.calls += 1
        if not self.responses:
            raise AssertionError("complete() called more times than expected")
        return self.responses.pop(0)


def test_planner_success_unfenced_json():
    client = FakeLLMClient(
        response='{"tasks":[{"id":"1","description":"do thing"},{"id":"2","description":"two"}],"rationale":"r"}'
    )
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("build a thing"))
    assert isinstance(plan, Plan)
    assert len(plan.tasks) == 2
    assert plan.tasks[0].id == "1"
    assert plan.tasks[1].description == "two"
    assert plan.rationale == "r"
    assert len(client.prompts) == 1


def test_planner_success_fenced_json():
    client = FakeLLMClient(
        response='```json\n{"tasks":[{"id":"7","description":"fenced"}],"rationale":"why"}\n```'
    )
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert isinstance(plan, Plan)
    assert len(plan.tasks) == 1
    assert plan.tasks[0].id == "7"
    assert plan.rationale == "why"


def test_planner_retries_then_succeeds():
    client = SequenceLLMClient(
        responses=[
            "this is not json at all, sorry",
            '{"tasks":[{"id":"9","description":"second try"}],"rationale":"ok"}',
        ]
    )
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("goal that needs retry"))
    assert isinstance(plan, Plan)
    assert len(plan.tasks) == 1
    assert plan.tasks[0].id == "9"
    assert client.calls == 2
    assert len(client.prompts) == 2


def test_planner_both_attempts_malformed_raises():
    client = SequenceLLMClient(
        responses=[
            "garbage first response >>>",
            "still not json, more garbage ###",
        ]
    )
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    raised = False
    try:
        run(agent.plan("g"))
    except ValueError as e:
        raised = True
        assert "could not be parsed" in str(e).lower()
    assert raised
    assert client.calls == 2


def test_planner_empty_tasks_returns_empty_plan():
    client = FakeLLMClient(response='{"tasks": [], "rationale": "nothing to do"}')
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("g"))
    assert isinstance(plan, Plan)
    assert plan.tasks == []
    assert plan.rationale == "nothing to do"


def test_planner_goal_included_in_prompt():
    goal = "Implement the frobnicator feature end-to-end"
    client = FakeLLMClient(response='{"tasks":[],"rationale":""}')
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    run(agent.plan(goal))
    assert goal in client.prompts[0]
