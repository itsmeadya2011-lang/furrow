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
    """Fake client that returns a sequence of responses, then repeats the last."""
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.models = []
        self._call_count = 0

    async def complete(self, prompt, system="", model=None):
        self.prompts.append(prompt)
        self.models.append(model)
        idx = min(self._call_count, len(self.responses) - 1)
        self._call_count += 1
        return self.responses[idx]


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


def test_retry_includes_first_error_and_excerpt_in_second_prompt():
    # First response is invalid JSON, second is valid
    first_response = 'not json at all {'
    second_response = '{"tasks":[{"id":"1","description":"fixed"}],"rationale":"ok"}'
    client = SequenceFakeLLMClient([first_response, second_response])
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    plan = run(agent.plan("goal"))
    assert isinstance(plan, Plan)
    assert len(plan.tasks) == 1
    assert plan.tasks[0].id == "1"
    # Second prompt should contain the first parse error message and/or excerpt
    assert len(client.prompts) == 2
    second_prompt = client.prompts[1]
    # Should include excerpt of first response (first 300 chars)
    assert first_response[:30] in second_prompt  # excerpt is present
    # Should include the error message (JSON decode error)
    assert (
        "json" in second_prompt.lower()
        or "decode" in second_prompt.lower()
        or "expecting" in second_prompt.lower()
    )


class RaisingOnSecondCallFakeLLMClient:
    """Fake client that returns first response, then raises on second call."""
    def __init__(self, first_response, provider_error):
        self.first_response = first_response
        self.provider_error = provider_error
        self.prompts = []
        self.models = []
        self._call_count = 0

    async def complete(self, prompt, system="", model=None):
        self.prompts.append(prompt)
        self.models.append(model)
        self._call_count += 1
        if self._call_count == 1:
            return self.first_response
        raise self.provider_error


def test_retry_provider_error_raises_with_both_failures_chained():
    # First response invalid, second call raises provider error
    first_response = "not json at all"
    provider_error = RuntimeError("provider connection failed")
    client = RaisingOnSecondCallFakeLLMClient(first_response, provider_error)
    agent = PlannerAgent(client=client, settings=Settings(_env_file=None))
    try:
        run(agent.plan("goal"))
        raised = False
    except ValueError as e:
        raised = True
        # Error should mention both the first parse failure and the provider error
        err_str = str(e)
        assert "first parse failure" in err_str.lower() or "parse" in err_str.lower()
        assert "provider error" in err_str.lower() or "provider" in err_str.lower()
        # __cause__ should be the provider error
        assert e.__cause__ is provider_error
    assert raised
