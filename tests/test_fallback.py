import asyncio

import pytest

from furrow.config import Settings, Usage
from furrow.llm import FallbackLLMClient, LLMClient, LLMResponse, build_client


class ScriptedClient(LLMClient):
    def __init__(
        self, settings, complete_result=None, chat_result=None,
        complete_exc=None, chat_exc=None,
    ):
        super().__init__(settings=settings)
        self.complete_result = complete_result
        self.chat_result = chat_result
        self.complete_exc = complete_exc
        self.chat_exc = chat_exc
        self.complete_calls = 0
        self.chat_calls = 0

    async def complete(self, prompt, system="", model=None):
        self.complete_calls += 1
        if self.complete_exc is not None:
            raise self.complete_exc
        self.total_usage.add(Usage(input_tokens=1, output_tokens=1, calls=1, cost_usd=0.1))
        return self.complete_result

    async def chat(self, messages, tools=None, system="", model=None):
        self.chat_calls += 1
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
