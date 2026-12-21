"""Shared pytest fixtures for the Furrow test suite.

Provides a reusable :class:`FakeLLMClient` (supports both ``complete`` and
``chat``, used by planner/worker/tester tests), a ``make_settings`` helper,
and a ``run`` helper for executing coroutines in synchronous tests.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from furrow.config import Settings
from furrow.llm import LLMResponse, ToolCall


class FakeLLMClient:
    """A fake LLM client that returns canned responses.

    Supports both ``complete`` (planner/tester) and ``chat`` (worker)
    interfaces. Responses are popped from a list; an ``Exception`` item is
    raised instead of returned.
    """

    def __init__(self, responses: list[Any] | None = None, response: Any = "") -> None:
        self.responses = list(responses or [])
        self.response = response
        self.calls: list[dict[str, Any]] = []
        self.prompts: list[str] = []
        self.models: list[str | None] = []

    async def complete(self, prompt: str, system: str = "", model: str | None = None) -> str:
        self.prompts.append(prompt)
        self.models.append(model)
        self.calls.append(
            {"method": "complete", "prompt": prompt, "system": system, "model": model}
        )
        if self.responses:
            item = self.responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item if isinstance(item, str) else str(item)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str = "",
        model: str | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "method": "chat",
                "messages": messages,
                "tools": tools,
                "system": system,
                "model": model,
            }
        )
        if self.responses:
            item = self.responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item if isinstance(item, LLMResponse) else LLMResponse(text=str(item))
        if isinstance(self.response, Exception):
            raise self.response
        if isinstance(self.response, LLMResponse):
            return self.response
        return LLMResponse(text=str(self.response), tool_calls=[])

    async def read_file(self, path: Any) -> str:
        return Path(path).read_text()

    async def write_file(self, path: Any, content: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(content)

    def list_files(self, directory: Any) -> list[str]:
        return [str(p) for p in Path(directory).rglob("*") if p.is_file()]


@pytest.fixture
def fake_llm_client() -> FakeLLMClient:
    """Return a fresh FakeLLMClient with an empty response."""
    return FakeLLMClient()


def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    """Build a Settings object pointing at a temp workspace."""
    return Settings(_env_file=None, workspace=tmp_path, **overrides)


def run(coro: Any) -> Any:
    """Run a coroutine to completion on a fresh event loop."""
    return asyncio.run(coro)
