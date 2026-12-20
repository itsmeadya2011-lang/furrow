from __future__ import annotations

from typing import Any

import pytest

from furrow.config import Provider, Settings
from furrow.llm import LLMClient
from furrow.plugins import emit_hook, register_hook, unregister_hook


class _RecordingChoice:
    def __init__(self, content: str) -> None:
        self.message = _RecordingMessage(content)
        self.finish_reason = "stop"


class _RecordingMessage:
    def __init__(self, content: str) -> None:
        self.content = content
        self.tool_calls: list[Any] | None = None


class _RecordingResponse:
    def __init__(self, content: str) -> None:
        self.choices = [_RecordingChoice(content)]
        self.usage = None


class _RecordingCompletions:
    def __init__(self, content: str = "ok") -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> _RecordingResponse:
        self.calls.append(dict(kwargs))
        return _RecordingResponse(self.content)


class _RecordingChat:
    def __init__(self, content: str = "ok") -> None:
        self.completions = _RecordingCompletions(content)


class _RecordingOpenAI:
    """Fake AsyncOpenAI-like client recording chat.completions.create calls."""

    def __init__(self, content: str = "ok") -> None:
        self.chat = _RecordingChat(content)


class _RecordingAnthropicTextBlock:
    def __init__(self, text: str) -> None:
        self.type = "text"
        self.text = text


class _RecordingAnthropicResponse:
    def __init__(self, text: str) -> None:
        self.content = [_RecordingAnthropicTextBlock(text)]
        self.usage = None
        self.stop_reason = "end_turn"


class _RecordingAnthropicMessages:
    def __init__(self, response: _RecordingAnthropicResponse) -> None:
        self._response = response
        self.calls: list[dict[str, object]] = []

    async def create(self, **kwargs: object) -> _RecordingAnthropicResponse:
        self.calls.append(dict(kwargs))
        return self._response


class _RecordingAnthropicClient:
    """Fake AsyncAnthropic-like client recording messages.create calls."""

    def __init__(self, response: _RecordingAnthropicResponse) -> None:
        self.messages = _RecordingAnthropicMessages(response)


def _openai_client(content: str = "ok") -> _RecordingOpenAI:
    return _RecordingOpenAI(content)


def _anthropic_client(text: str = "hi") -> _RecordingAnthropicClient:
    return _RecordingAnthropicClient(_RecordingAnthropicResponse(text))


async def test_complete_provider_none_uses_settings_provider_anthropic():
    """provider=None keeps the old settings.provider behavior (anthropic)."""
    settings = Settings(provider=Provider.ANTHROPIC)
    client = LLMClient(settings=settings)
    client._anthropic = _anthropic_client("anthropic-text")

    result = await client.complete("hi", provider=None)

    assert result == "anthropic-text"
    assert len(client._anthropic.messages.calls) == 1
    assert client._anthropic.messages.calls[0]["model"] == "claude-sonnet-4-20250514"


async def test_complete_provider_none_uses_settings_provider_openai():
    """provider=None keeps the old settings.provider behavior (openai)."""
    settings = Settings(provider=Provider.OPENAI, model="gpt-4o-mini")
    client = LLMClient(settings=settings)
    client._openai = _openai_client("openai-text")

    result = await client.complete("hi", provider=None)

    assert result == "openai-text"
    assert len(client._openai.chat.completions.calls) == 1
    assert client._openai.chat.completions.calls[0]["model"] == "gpt-4o-mini"


async def test_complete_string_provider_routes_to_openai():
    """A string provider value routes to that provider's path."""
    settings = Settings(provider=Provider.ANTHROPIC)
    client = LLMClient(settings=settings)
    client._anthropic = _anthropic_client("anthropic-text")
    client._openai = _openai_client("openai-text")

    result = await client.complete("hi", provider="openai")

    assert result == "openai-text"
    assert len(client._openai.chat.completions.calls) == 1
    assert len(client._anthropic.messages.calls) == 0


async def test_complete_provider_member_routes_to_anthropic():
    """A Provider member value routes to that provider's path."""
    settings = Settings(provider=Provider.OPENAI)
    client = LLMClient(settings=settings)
    client._anthropic = _anthropic_client("anthropic-text")
    client._openai = _openai_client("openai-text")

    result = await client.complete("hi", provider=Provider.ANTHROPIC)

    assert result == "anthropic-text"
    assert len(client._anthropic.messages.calls) == 1
    assert len(client._openai.chat.completions.calls) == 0


async def test_chat_provider_none_uses_settings_provider():
    """chat with provider=None keeps settings.provider behavior."""
    settings = Settings(provider=Provider.OPENAI)
    client = LLMClient(settings=settings)
    client._openai = _openai_client("chat-text")

    result = await client.chat([{"role": "user", "content": "hi"}], provider=None)

    assert result.text == "chat-text"
    assert len(client._openai.chat.completions.calls) == 1


async def test_chat_string_provider_routes_to_anthropic():
    """chat routes to the named provider even when it differs from settings."""
    settings = Settings(provider=Provider.OPENAI)
    client = LLMClient(settings=settings)
    client._anthropic = _anthropic_client("chat-anthropic")
    client._openai = _openai_client("chat-openai")

    result = await client.chat(
        [{"role": "user", "content": "hi"}], provider="anthropic"
    )

    assert result.text == "chat-anthropic"
    assert len(client._anthropic.messages.calls) == 1
    assert len(client._openai.chat.completions.calls) == 0


async def test_complete_invalid_provider_raises_valueerror():
    """An invalid provider value raises a clear ValueError."""
    client = LLMClient(settings=Settings(provider=Provider.ANTHROPIC))

    with pytest.raises(ValueError, match="Unsupported provider: bogus"):
        await client.complete("hi", provider="bogus")


async def test_complete_invalid_provider_member_raises_valueerror():
    """An invalid non-member provider value raises a clear ValueError."""
    client = LLMClient(settings=Settings(provider=Provider.ANTHROPIC))

    with pytest.raises(ValueError, match="Unsupported provider: not-a-provider"):
        await client.chat([{"role": "user", "content": "hi"}], provider="not-a-provider")


# --- plugin tests ---


def test_plugin_register_emit_unregister_order():
    """Callbacks emit in registration order and unregister stops them."""
    captured1: list[object] = []
    captured2: list[object] = []

    def c1(**kwargs: object) -> None:
        captured1.append(kwargs)

    def c2(**kwargs: object) -> None:
        captured2.append(kwargs)

    register_hook("order", c1)
    register_hook("order", c2)
    emit_hook("order", step=1)
    emit_hook("order", step=2)

    assert captured1 == [{"step": 1}, {"step": 2}]
    assert captured2 == [{"step": 1}, {"step": 2}]

    unregister_hook("order", c1)
    emit_hook("order", step=3)

    assert captured1 == [{"step": 1}, {"step": 2}]
    assert captured2 == [{"step": 1}, {"step": 2}, {"step": 3}]

    unregister_hook("order", c2)
    emit_hook("order", step=4)

    assert captured2 == [{"step": 1}, {"step": 2}, {"step": 3}]


def test_plugin_idempotent_re_register_calls_once():
    """Registering the same (name, callback) twice invokes it once per emit."""
    calls: list[object] = []

    def cb(**kwargs: object) -> None:
        calls.append(kwargs)

    register_hook("idem", cb)
    register_hook("idem", cb)

    emit_hook("idem", n=1)
    emit_hook("idem", n=2)

    assert calls == [{"n": 1}, {"n": 2}]

    unregister_hook("idem", cb)


def test_plugin_emit_unregistered_hook_is_noop():
    """Emitting an unregistered hook is a silent no-op and never raises."""
    emit_hook("does-not-exist", a=1)


def test_plugin_unregister_unknown_callback_is_noop():
    """Unregistering a never-registered callback is a no-op."""
    unregister_hook("no-such-hook", lambda **kw: None)
    emit_hook("no-such-hook", a=1)


def test_plugin_raising_callback_is_swallowed_and_logged(monkeypatch):
    """A raising callback is logged and swallowed; it never propagates."""
    logged: list[str] = []

    def fake_exception(msg: str, *args: object) -> None:
        logged.append(msg % args if args else msg)

    monkeypatch.setattr("furrow.plugins.logger.exception", fake_exception)

    calls: list[object] = []

    def good_cb(**kwargs: object) -> None:
        calls.append(kwargs)

    def bad_cb(**kwargs: object) -> None:
        raise RuntimeError("plugin boom")

    register_hook("raises", good_cb)
    register_hook("raises", bad_cb)

    # Must not propagate.
    emit_hook("raises", x=1)

    assert calls == [{"x": 1}]
    assert logged, "expected the raising callback to be logged"
    assert any("raises" in entry for entry in logged)

    unregister_hook("raises", good_cb)
    unregister_hook("raises", bad_cb)
