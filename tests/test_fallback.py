import asyncio

import pytest

from furrow.config import Provider, Settings, Usage
from furrow.core.events import EventBus
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import StateStore
from furrow.llm import FallbackLLMClient, LLMClient, LLMResponse, build_client


class ScriptedClient(LLMClient):
    def __init__(
        self, settings, complete_result=None, chat_result=None,
        complete_exc=None, chat_exc=None,
        complete_usage=None, chat_usage=None,
    ):
        super().__init__(settings=settings)
        self.complete_result = complete_result
        self.chat_result = chat_result
        self.complete_exc = complete_exc
        self.chat_exc = chat_exc
        self.complete_usage = complete_usage
        self.chat_usage = chat_usage
        self.complete_calls = 0
        self.chat_calls = 0
        self.complete_models = []
        self.chat_models = []

    async def complete(self, prompt, system="", model=None):
        self.complete_calls += 1
        self.complete_models.append(model)
        if self.complete_usage is not None:
            self.total_usage.add(self.complete_usage)
        if self.complete_exc is not None:
            raise self.complete_exc
        self.total_usage.add(Usage(input_tokens=1, output_tokens=1, calls=1, cost_usd=0.1))
        return self.complete_result

    async def chat(self, messages, tools=None, system="", model=None):
        self.chat_calls += 1
        self.chat_models.append(model)
        if self.chat_usage is not None:
            self.total_usage.add(self.chat_usage)
        if self.chat_exc is not None:
            raise self.chat_exc
        self.total_usage.add(Usage(input_tokens=1, output_tokens=1, calls=1, cost_usd=0.1))
        return self.chat_result


def test_with_fallback_none():
    s = Settings()
    assert s.with_fallback() is None


def test_with_fallback_provider_only():
    s = Settings(fallback_provider="openai")
    r = s.with_fallback()
    assert r.provider.value == "openai"
    assert r.model == s.model


def test_with_fallback_model():
    s = Settings(fallback_provider="openai", fallback_model="gpt-4")
    r = s.with_fallback()
    assert r.provider.value == "openai"
    assert r.model == "gpt-4"
    assert r.planner_model == "gpt-4"
    assert r.worker_model == "gpt-4"
    assert r.tester_model == "gpt-4"


def test_build_client_plain():
    s = Settings()
    c = build_client(s)
    assert type(c) is LLMClient


def test_build_client_fallback():
    s = Settings(fallback_provider="openai")
    c = build_client(s)
    assert isinstance(c, FallbackLLMClient)
    assert isinstance(c.primary, LLMClient)
    assert isinstance(c.fallback, LLMClient)


@pytest.mark.asyncio
async def test_primary_success():
    s = Settings()
    prim = ScriptedClient(s, complete_result="hi", chat_result=LLMResponse(text="chat"))
    fb = ScriptedClient(s)
    fc = FallbackLLMClient(prim, fb)
    assert await fc.complete("p") == "hi"
    assert prim.complete_calls == 1
    assert fb.complete_calls == 0


@pytest.mark.asyncio
async def test_fallback_on_raise():
    s = Settings()
    prim = ScriptedClient(s, complete_exc=RuntimeError("boom"))
    fb = ScriptedClient(s, complete_result="fallback")
    fc = FallbackLLMClient(prim, fb)
    assert await fc.complete("p", system="sys", model="m") == "fallback"
    assert fb.complete_calls == 1


@pytest.mark.asyncio
async def test_both_raise_chained():
    s = Settings()
    prim = ScriptedClient(s, complete_exc=RuntimeError("p"))
    fb = ScriptedClient(s, complete_exc=ValueError("f"))
    fc = FallbackLLMClient(prim, fb)
    with pytest.raises(ValueError) as ei:
        await fc.complete("p")
    assert isinstance(ei.value.__cause__, RuntimeError)


@pytest.mark.asyncio
async def test_cancelled_propagates():
    s = Settings()
    prim = ScriptedClient(s, complete_exc=asyncio.CancelledError())
    fb = ScriptedClient(s, complete_result="x")
    fc = FallbackLLMClient(prim, fb)
    with pytest.raises(asyncio.CancelledError):
        await fc.complete("p")
    assert fb.complete_calls == 0


@pytest.mark.asyncio
async def test_chat_fallback():
    s = Settings()
    prim = ScriptedClient(s, chat_exc=RuntimeError("p"))
    fb = ScriptedClient(s, chat_result=LLMResponse(text="fb"))
    fc = FallbackLLMClient(prim, fb)
    r = await fc.chat([{"role": "user", "content": "hi"}], tools=[], system="s", model="m")
    assert r.text == "fb"


def _settings(tmp_path, **kwargs) -> Settings:
    return Settings(_env_file=None, workspace=tmp_path, **kwargs)


def _store(tmp_path):
    return StateStore(tmp_path / "state.json")


@pytest.mark.asyncio
async def test_orchestrator_builds_fallback_client_and_falls_through(
    tmp_path, monkeypatch
):
    """With a fallback provider configured, Orchestrator builds a FallbackLLMClient
    and a failing primary is retried on the fallback provider."""
    import furrow.core.orchestrator as orchestrator_module

    settings = _settings(
        tmp_path,
        fallback_provider="openai",
        fallback_model="gpt-4",
    )
    primary = ScriptedClient(settings, complete_exc=RuntimeError("primary down"))
    fallback = ScriptedClient(settings.with_fallback(), complete_result="fallback answer")

    def fake_build_client(s: Settings) -> FallbackLLMClient:
        assert s is settings
        return FallbackLLMClient(primary, fallback)

    monkeypatch.setattr(orchestrator_module, "build_client", fake_build_client)
    orch = Orchestrator(
        goal="g",
        settings=settings,
        state_store=_store(tmp_path),
        event_bus=EventBus(),
    )

    assert isinstance(orch.client, FallbackLLMClient)
    assert await orch.client.complete("x") == "fallback answer"
    assert primary.complete_calls == 1
    assert fallback.complete_calls == 1
    # The fallback used the configured provider/model for every role.
    assert orch.client.fallback.settings.provider == Provider.OPENAI
    assert orch.client.fallback.settings.model == "gpt-4"
    assert orch.client.fallback.settings.planner_model == "gpt-4"
    assert orch.client.fallback.settings.worker_model == "gpt-4"
    assert orch.client.fallback.settings.tester_model == "gpt-4"


@pytest.mark.asyncio
async def test_orchestrator_builds_plain_client_without_fallback(tmp_path):
    """Without a fallback provider the Orchestrator builds a plain LLMClient."""
    settings = _settings(tmp_path)
    orch = Orchestrator(
        goal="g",
        settings=settings,
        state_store=_store(tmp_path),
        event_bus=EventBus(),
    )

    assert type(orch.client) is LLMClient
    assert not isinstance(orch.client, FallbackLLMClient)


@pytest.mark.asyncio
async def test_orchestrator_keeps_injected_client_when_fallback_configured(tmp_path):
    """An explicitly injected client is used unchanged even with a fallback configured."""
    settings = _settings(tmp_path, fallback_provider="openai")
    injected = ScriptedClient(settings, complete_result="injected")

    orch = Orchestrator(
        goal="g",
        client=injected,
        settings=settings,
        state_store=_store(tmp_path),
        event_bus=EventBus(),
    )

    assert orch.client is injected
    assert await orch.client.complete("x") == "injected"
    assert injected.complete_calls == 1


@pytest.mark.asyncio
async def test_fallback_client_merges_usage_from_both_providers():
    """After a primary failure and fallback success, total_usage sums both clients."""
    settings = Settings(_env_file=None)
    primary = ScriptedClient(
        settings,
        complete_exc=RuntimeError("boom"),
        complete_usage=Usage(input_tokens=10, output_tokens=20, calls=3, cost_usd=0.01),
    )
    fallback = ScriptedClient(settings, complete_result="ok")
    fc = FallbackLLMClient(primary, fallback)

    assert await fc.complete("x") == "ok"
    assert primary.complete_calls == 1
    assert fallback.complete_calls == 1

    expected = Usage()
    expected.add(primary.total_usage)
    expected.add(fallback.total_usage)
    assert fc.total_usage == expected
    assert fc.total_usage.input_tokens == expected.input_tokens == 11
    assert fc.total_usage.output_tokens == expected.output_tokens == 21
    assert fc.total_usage.calls == expected.calls == 4
    assert fc.total_usage.cost_usd == pytest.approx(expected.cost_usd)


@pytest.mark.asyncio
async def test_fallback_client_merges_usage_for_chat():
    """The chat path also aggregates usage from both providers."""
    settings = Settings(_env_file=None)
    primary = ScriptedClient(
        settings,
        chat_exc=RuntimeError("boom"),
        chat_usage=Usage(input_tokens=5, output_tokens=6, calls=2, cost_usd=0.005),
    )
    fallback = ScriptedClient(settings, chat_result=LLMResponse(text="fb"))
    fc = FallbackLLMClient(primary, fallback)

    response = await fc.chat([{"role": "user", "content": "hi"}], tools=[])

    assert response.text == "fb"
    expected = Usage()
    expected.add(primary.total_usage)
    expected.add(fallback.total_usage)
    assert fc.total_usage == expected
    assert fc.total_usage.input_tokens == 6
    assert fc.total_usage.output_tokens == 7
    assert fc.total_usage.calls == 3
    assert fc.total_usage.cost_usd == pytest.approx(0.105)


@pytest.mark.asyncio
@pytest.mark.parametrize("role_model", ["planner-model", "worker-model", "tester-model"])
async def test_fallback_remmaps_role_model_to_fallback_model(role_model):
    primary_settings = Settings(
        model="primary-default",
        planner_model="planner-model",
        worker_model="worker-model",
        tester_model="tester-model",
        fallback_provider="openai",
        fallback_model="gpt-4",
    )
    fallback_settings = primary_settings.with_fallback()
    primary = ScriptedClient(primary_settings, complete_exc=RuntimeError("boom"))
    fallback = ScriptedClient(fallback_settings, complete_result="fallback")
    fc = FallbackLLMClient(primary, fallback)

    assert await fc.complete("p", model=role_model) == "fallback"
    assert fallback.complete_models == ["gpt-4"]


@pytest.mark.asyncio
@pytest.mark.parametrize("role_model", ["planner-model", "worker-model", "tester-model"])
async def test_fallback_no_fallback_model_keeps_role_model(role_model):
    primary_settings = Settings(
        model="primary-default",
        planner_model="planner-model",
        worker_model="worker-model",
        tester_model="tester-model",
        fallback_provider="openai",
    )
    fallback_settings = primary_settings.with_fallback()
    primary = ScriptedClient(primary_settings, complete_exc=RuntimeError("boom"))
    fallback = ScriptedClient(fallback_settings, complete_result="fallback")
    fc = FallbackLLMClient(primary, fallback)

    assert await fc.complete("p", model=role_model) == "fallback"
    assert fallback.complete_models == [role_model]


@pytest.mark.asyncio
async def test_fallback_custom_model_forwarded_unchanged():
    primary_settings = Settings(
        model="primary-default",
        planner_model="planner-model",
        worker_model="worker-model",
        tester_model="tester-model",
        fallback_provider="openai",
        fallback_model="gpt-4",
    )
    fallback_settings = primary_settings.with_fallback()
    primary = ScriptedClient(primary_settings, complete_exc=RuntimeError("boom"))
    fallback = ScriptedClient(fallback_settings, complete_result="fallback")
    fc = FallbackLLMClient(primary, fallback)

    assert await fc.complete("p", model="custom-model") == "fallback"
    assert fallback.complete_models == ["custom-model"]
