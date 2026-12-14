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


class SequenceFakeLLMClient:
    """Fake client that returns a sequence of responses for retry testing."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.models = []

    async def complete(self, prompt, system="", model=None):
        self.prompts.append(prompt)
        self.models.append(model)
        if not self.responses:
            return ""
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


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


def test_retry_on_unparseable_then_valid():
    """First reply unparseable -> stricter re-prompt -> second reply valid -> Plan returned."""
    responses = [
        "not json at all",
        '{"tasks":[{"id":"1","description":"do thing"}],"rationale":"r"}',
    ]
    client = SequenceFakeLLMClient(responses)
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("goal"))
    assert isinstance(plan, Plan)
    assert len(plan.tasks) == 1
    assert plan.tasks[0].id == "1"
    # Two prompts were sent: initial and stricter retry
    assert len(client.prompts) == 2
    assert "could not be parsed" in client.prompts[1]
    assert "ONLY a JSON object" in client.prompts[1]


def test_client_complete_raises_on_first_call_propagates():
    """client.complete raising on first call propagates the exception (no retry)."""
    client = SequenceFakeLLMClient([RuntimeError("boom")])
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    try:
        run(agent.plan("goal"))
        raised = False
    except RuntimeError as e:
        raised = True
        assert "boom" in str(e)
    assert raised


def test_client_complete_raises_on_second_call_wrapped():
    """client.complete raising on second call wraps in ValueError with both attempts."""
    responses = [
        "not json",
        RuntimeError("second boom"),
    ]
    client = SequenceFakeLLMClient(responses)
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    try:
        run(agent.plan("goal"))
        raised = False
    except ValueError as e:
        raised = True
        assert "attempt 1" in str(e)
        assert "attempt 2" in str(e)
        assert "second boom" in str(e)
    assert raised
