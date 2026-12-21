from __future__ import annotations

import asyncio
from pathlib import Path

from furrow.config import Settings


class FakeLLMClient:
    """A minimal stand-in for LLMClient used across test modules.

    Supports both ``chat`` (returning items from a response list) and
    ``complete`` (returning a fixed string).  Items in the response list may
    be :class:`LLMResponse` instances or exceptions (raised on ``chat``).
    """

    def __init__(self, responses=None, response="", raises=None):
        self.responses = list(responses) if responses is not None else []
        self.response = response
        self.raises = raises
        self.calls = []
        self.prompts = []
        self.models = []

    async def chat(self, messages, tools=None, system="", model=None):
        self.calls.append(
            {"messages": messages, "tools": tools, "system": system, "model": model}
        )
        if self.raises:
            raise self.raises
        if self.responses:
            item = self.responses.pop(0)
            if isinstance(item, Exception):
                raise item
            return item
        from furrow.llm import LLMResponse

        return LLMResponse(text=self.response, tool_calls=[])

    async def complete(self, prompt, system="", model=None):
        self.prompts.append(prompt)
        self.models.append(model)
        if self.raises:
            raise self.raises
        return self.response

    async def read_file(self, path):
        return Path(path).read_text()

    async def write_file(self, path, content):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(content)

    def list_files(self, directory):
        return [str(p) for p in Path(directory).rglob("*") if p.is_file()]


def make_settings(tmp_path, **kwargs):
    """Create a :class:`furrow.config.Settings` for testing.

    Defaults point the workspace at ``tmp_path`` and disable external
    services.  Extra keyword arguments are passed through to
    :class:`Settings`.
    """
    defaults = {
        "workspace": tmp_path,
        "_env_file": None,
        "max_cycles": 3,
        "max_parallel_tasks": 2,
        "max_task_retries": 1,
        "max_worker_iterations": 12,
    }
    defaults.update(kwargs)
    return Settings(**defaults)


def run(coro):
    """Run a coroutine to completion on a fresh event loop."""
    return asyncio.run(coro)
