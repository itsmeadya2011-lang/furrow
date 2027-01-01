"""Per-role model routing: planner/worker/tester may use different providers.

The routing decision is made by the agents, which pass their role's provider
override to ``LLMClient.complete``/``chat``; the client then uses that
provider's HTTP client instead of the global one. These tests cover the settings
plumbing, the role-provider resolution, the client dispatch and the three
agent call sites without touching the network.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from furrow.agents.planner import PlannerAgent
from furrow.agents.tester import TesterAgent
from furrow.agents.worker import WorkerAgent
from furrow.config import Provider, Settings, TaskModel
from furrow.llm import LLMClient, LLMResponse, role_provider


class RecordingClient:
    """Minimal LLM client stub that records the arguments each role sends."""

    def __init__(self, response: str = "", raises: Exception | None = None) -> None:
        self.response = response
        self.raises = raises
        self.calls: list[dict[str, Any]] = []

    async def complete(
        self,
        prompt: str,
        system: str = "",
        model: str | None = None,
        provider: Provider | str | None = None,
    ) -> str:
        self.calls.append(
            {"prompt": prompt, "system": system, "model": model, "provider": provider}
        )
        if self.raises is not None:
            raise self.raises
        return self.response

    async def chat(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        system: str = "",
        model: str | None = None,
        provider: Provider | str | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": messages,
                "tools": tools,
                "system": system,
                "model": model,
                "provider": provider,
            }
        )
        return LLMResponse(text=self.response)

    async def read_file(self, path: str | Path) -> str:
        return Path(path).read_text(encoding="utf-8")

    async def write_file(self, path: str | Path, content: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")

    def list_files(self, directory: str | Path) -> list[str]:
        return [str(p) for p in Path(directory).rglob("*") if p.is_file()]


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(_env_file=None, workspace=tmp_path, **overrides)


def test_role_provider_defaults_to_none() -> None:
    settings = Settings(_env_file=None)
    assert settings.planner_provider is None
    assert settings.worker_provider is None
    assert settings.tester_provider is None


def test_role_provider_accepts_all_three_providers() -> None:
    settings = Settings(
        _env_file=None,
        planner_provider="openai",
        worker_provider="anthropic",
        tester_provider="ollama",
    )
    assert settings.planner_provider is Provider.OPENAI
    assert settings.worker_provider is Provider.ANTHROPIC
    assert settings.tester_provider is Provider.OLLAMA


def test_role_provider_reads_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FURROW_PLANNER_PROVIDER", "openai")
    monkeypatch.setenv("FURROW_WORKER_PROVIDER", "ollama")
    settings = Settings(_env_file=None)
    assert settings.planner_provider is Provider.OPENAI
    assert settings.worker_provider is Provider.OLLAMA
    assert settings.tester_provider is None


def test_role_provider_rejects_an_unknown_name() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, planner_provider="bogus")  # type: ignore[arg-type]


def test_role_provider_helper_skips_unset_and_global_values() -> None:
    assert role_provider(Settings(_env_file=None), "planner") is None
    # Equal to the global provider: the normal single-provider path is used.
    assert role_provider(Settings(_env_file=None, planner_provider="anthropic"), "planner") is None
    assert role_provider(
        Settings(_env_file=None, planner_provider="openai"), "planner"
    ) is Provider.OPENAI
    # An override for one role must not leak into another.
    assert role_provider(Settings(_env_file=None, planner_provider="openai"), "worker") is None


def test_llm_client_complete_dispatches_to_the_selected_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = LLMClient(settings=Settings(_env_file=None, provider="anthropic"))
    calls: list[str] = []

    async def fake_anthropic(prompt: str, system: str, model: str | None) -> LLMResponse:
        calls.append("anthropic")
        return LLMResponse(text="text")

    async def fake_openai(
        client_obj: object, prompt: str, system: str, model: str | None
    ) -> LLMResponse:
        calls.append("openai")
        return LLMResponse(text="text")

    client._complete_anthropic = fake_anthropic  # type: ignore[method-assign]
    client._complete_openai = fake_openai  # type: ignore[method-assign]

    assert asyncio.run(client.complete("hi")) == "text"
    assert calls == ["anthropic"]

    assert asyncio.run(client.complete("hi", provider="openai")) == "text"
    assert calls == ["anthropic", "openai"]

    # An explicit provider equal to the global one still works.
    assert asyncio.run(client.complete("hi", provider="anthropic")) == "text"
    assert calls == ["anthropic", "openai", "anthropic"]


def test_llm_client_chat_dispatches_to_the_selected_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    client = LLMClient(settings=Settings(_env_file=None, provider="anthropic"))
    calls: list[str] = []

    async def fake_chat_anthropic(
        messages: list[dict], tools: list[dict] | None, system: str, model: str | None
    ) -> LLMResponse:
        calls.append("anthropic")
        return LLMResponse(text="text")

    async def fake_chat_openai(
        client_obj: object,
        messages: list[dict],
        tools: list[dict] | None,
        system: str,
        model: str | None,
    ) -> LLMResponse:
        calls.append("openai")
        return LLMResponse(text="text")

    client._chat_anthropic = fake_chat_anthropic  # type: ignore[method-assign]
    client._chat_openai_compatible = fake_chat_openai  # type: ignore[method-assign]

    response = asyncio.run(client.chat([{"role": "user", "content": "hi"}]))
    assert response.text == "text"
    assert calls == ["anthropic"]

    response = asyncio.run(
        client.chat([{"role": "user", "content": "hi"}], provider="openai")
    )
    assert response.text == "text"
    assert calls == ["anthropic", "openai"]


def test_planner_passes_its_role_provider(tmp_path: Path) -> None:
    client = RecordingClient(response='{"tasks": [], "rationale": "done"}')
    settings = make_settings(tmp_path, planner_provider="openai")
    agent = PlannerAgent(client=client, settings=settings)  # type: ignore[arg-type]
    plan = asyncio.run(agent.plan("goal"))
    assert plan.tasks == []
    assert client.calls[0]["provider"] is Provider.OPENAI
    assert client.calls[0]["model"] == settings.planner_model


def test_planner_omits_provider_when_it_matches_the_global_one(
    tmp_path: Path,
) -> None:
    client = RecordingClient(response='{"tasks": [], "rationale": "done"}')
    settings = make_settings(tmp_path)  # global provider is anthropic
    agent = PlannerAgent(client=client, settings=settings)  # type: ignore[arg-type]
    asyncio.run(agent.plan("goal"))
    assert client.calls[0]["provider"] is None


def test_tester_passes_its_role_provider(tmp_path: Path) -> None:
    client = RecordingClient(response='{"passed": true, "summary": "ok", "failures": []}')
    settings = make_settings(tmp_path, tester_provider="openai")
    agent = TesterAgent(client=client, settings=settings, workspace=tmp_path)

    async def fake_detect() -> list[str] | None:
        return ["true"]

    agent.detect_command = fake_detect  # type: ignore[method-assign]
    result = asyncio.run(agent.run("goal", []))
    assert result.passed is True
    assert client.calls[0]["provider"] is Provider.OPENAI
    assert client.calls[0]["model"] == settings.tester_model


def test_worker_passes_its_role_provider(tmp_path: Path) -> None:
    client = RecordingClient(response="done")
    settings = make_settings(tmp_path, worker_provider="openai")
    task = TaskModel(id="1", description="do something")
    agent = WorkerAgent(
        task=task, client=client, settings=settings, workspace=tmp_path  # type: ignore[arg-type]
    )
    result = asyncio.run(agent.run())
    assert result.success is True
    assert client.calls[0]["provider"] is Provider.OPENAI
    assert client.calls[0]["model"] == settings.worker_model


def test_worker_omits_provider_when_it_matches_the_global_one(tmp_path: Path) -> None:
    client = RecordingClient(response="done")
    settings = make_settings(tmp_path)  # global provider is anthropic
    task = TaskModel(id="1", description="do something")
    agent = WorkerAgent(
        task=task, client=client, settings=settings, workspace=tmp_path  # type: ignore[arg-type]
    )
    result = asyncio.run(agent.run())
    assert result.success is True
    assert client.calls[0]["provider"] is None


def test_cli_run_settings_accepts_role_providers() -> None:
    from furrow.cli.main import _run_settings

    settings = _run_settings(planner_provider="openai", tester_provider="ollama")
    assert settings.planner_provider is Provider.OPENAI
    assert settings.tester_provider is Provider.OLLAMA
    assert settings.worker_provider is None


def test_web_run_settings_accepts_role_providers() -> None:
    from furrow.web.server import _run_settings as web_run_settings

    settings = web_run_settings(worker_provider="anthropic")
    assert settings.worker_provider is Provider.ANTHROPIC
    assert settings.planner_provider is None
    assert settings.tester_provider is None