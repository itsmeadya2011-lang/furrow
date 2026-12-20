from __future__ import annotations

import asyncio

import pytest

from furrow.agents.planner import PlannerAgent
from furrow.agents.tester import TesterAgent
from furrow.agents.worker import WorkerAgent
from furrow.config import Provider, Settings, TaskModel, TestResult
from furrow.llm import LLMResponse


def run(coro):
    """Run a coroutine to completion on a fresh event loop."""
    return asyncio.run(coro)


class _RecordingPlannerClient:
    """Fake client recording the ``provider`` kwarg forwarded to ``complete``."""

    def __init__(self, responses=None, raises_for_provider=None):
        self.responses = list(responses or ['{"tasks":[],"rationale":""}'])
        self.raises_for_provider = raises_for_provider
        self.calls: list[dict[str, object]] = []
        self._index = 0

    async def complete(self, prompt, system="", model=None, provider=None):
        self.calls.append(
            {"prompt": prompt, "system": system, "model": model, "provider": provider}
        )
        if self.raises_for_provider is not None and provider == self.raises_for_provider:
            raise ValueError(f"Unsupported provider: {provider}")
        response = self.responses[min(self._index, len(self.responses) - 1)]
        self._index += 1
        return response


class _RecordingWorkerClient:
    """Fake client recording the ``provider`` kwarg forwarded to ``chat``."""

    def __init__(self, response=None):
        self.response = response or LLMResponse(text="done", tool_calls=[])
        self.calls: list[dict[str, object]] = []

    async def chat(self, messages, tools=None, system="", model=None, provider=None):
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "system": system,
                "model": model,
                "provider": provider,
            }
        )
        return self.response


class _RecordingTesterClient:
    """Fake client recording the ``provider`` kwarg forwarded to ``complete``."""

    def __init__(self, response=None, raises_for_provider=None):
        self.response = response or '{"passed": true, "summary": "ok"}'
        self.raises_for_provider = raises_for_provider
        self.calls: list[dict[str, object]] = []

    async def complete(self, prompt, system="", model=None, provider=None):
        self.calls.append(
            {"prompt": prompt, "system": system, "model": model, "provider": provider}
        )
        if self.raises_for_provider is not None and provider == self.raises_for_provider:
            raise ValueError(f"Unsupported provider: {provider}")
        return self.response


class _FakeProc:
    """Stand-in subprocess with a fixed exit status and empty output."""

    pid = 1
    returncode = 0

    async def communicate(self):
        return b"", b""

    async def wait(self):
        return self.returncode

    def kill(self):
        return None


async def _fake_create_subprocess_exec(*args, **kwargs):
    return _FakeProc()


async def _fake_detect_command() -> list[str]:
    return ["echo", "hi"]


def test_planner_forwards_provider_on_initial_and_retry():
    """plan() forwards planner_provider to complete() on both calls, incl. the retry."""
    settings = Settings(_env_file=None, planner_provider=Provider.OPENAI)
    client = _RecordingPlannerClient(
        responses=[
            "not json at all",
            '{"tasks":[{"id":"1","description":"d"}],"rationale":"r"}',
        ]
    )
    agent = PlannerAgent(client=client, settings=settings)
    plan = run(agent.plan("g"))
    assert len(plan.tasks) == 1
    assert plan.tasks[0].id == "1"
    assert len(client.calls) == 2
    assert client.calls[0]["provider"] == Provider.OPENAI
    assert client.calls[1]["provider"] == Provider.OPENAI


def test_planner_uses_global_provider_when_none():
    """plan() forwards provider=None when planner_provider is not set."""
    settings = Settings(_env_file=None)
    client = _RecordingPlannerClient()
    agent = PlannerAgent(client=client, settings=settings)
    run(agent.plan("g"))
    assert len(client.calls) == 1
    assert client.calls[0]["provider"] is None


def test_planner_invalid_provider_propagates_valueerror():
    """An invalid planner_provider propagates as ValueError from plan()."""
    settings = Settings(_env_file=None)
    settings.planner_provider = "bogus"
    client = _RecordingPlannerClient(raises_for_provider="bogus")
    agent = PlannerAgent(client=client, settings=settings)
    with pytest.raises(ValueError, match="Unsupported provider"):
        run(agent.plan("g"))


def test_worker_forwards_worker_provider_when_set(tmp_path):
    """_run() forwards worker_provider to chat()."""
    task = TaskModel(id="1", description="x")
    settings = Settings(_env_file=None, workspace=tmp_path, worker_provider=Provider.OPENAI)
    client = _RecordingWorkerClient()
    agent = WorkerAgent(task=task, client=client, settings=settings, workspace=tmp_path)
    run(agent.run())
    assert len(client.calls) == 1
    assert client.calls[0]["provider"] == Provider.OPENAI


def test_worker_uses_global_provider_when_none(tmp_path):
    """_run() forwards provider=None when worker_provider is not set."""
    task = TaskModel(id="1", description="x")
    settings = Settings(_env_file=None, workspace=tmp_path)
    client = _RecordingWorkerClient()
    agent = WorkerAgent(task=task, client=client, settings=settings, workspace=tmp_path)
    run(agent.run())
    assert len(client.calls) == 1
    assert client.calls[0]["provider"] is None


def test_tester_forwards_tester_provider_when_set(tmp_path, monkeypatch):
    """run() forwards tester_provider to complete()."""
    settings = Settings(
        _env_file=None, workspace=tmp_path, tester_provider=Provider.OPENAI
    )
    client = _RecordingTesterClient()
    agent = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    agent.detect_command = _fake_detect_command
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_create_subprocess_exec)
    res = run(agent.run("g", []))
    assert isinstance(res, TestResult)
    assert res.passed is True
    assert len(client.calls) == 1
    assert client.calls[0]["provider"] == Provider.OPENAI


def test_tester_uses_global_provider_when_none(tmp_path, monkeypatch):
    """run() forwards provider=None when tester_provider is not set."""
    settings = Settings(_env_file=None, workspace=tmp_path)
    client = _RecordingTesterClient()
    agent = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    agent.detect_command = _fake_detect_command
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_create_subprocess_exec)
    res = run(agent.run("g", []))
    assert isinstance(res, TestResult)
    assert len(client.calls) == 1
    assert client.calls[0]["provider"] is None


def test_tester_swallows_invalid_provider(tmp_path, monkeypatch):
    """run() never raises for tester; a bad provider sets llm_result=None instead."""
    settings = Settings(_env_file=None, workspace=tmp_path)
    settings.tester_provider = "bogus"
    client = _RecordingTesterClient(raises_for_provider="bogus")
    agent = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    agent.detect_command = _fake_detect_command
    monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_create_subprocess_exec)
    res = run(agent.run("g", []))
    assert isinstance(res, TestResult)
    assert res.passed is True
    assert len(client.calls) == 1
    assert client.calls[0]["provider"] == "bogus"
