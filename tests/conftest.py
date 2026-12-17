"""Shared test fixtures for the Furrow test suite.

Provides reusable fakes and factories so individual test modules don't each
need to redefine the same stubs.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from furrow.config import Settings, TaskModel
from furrow.llm import LLMResponse, ToolCall


class FakeLLMClient:
    """A minimal fake LLM client for use in tests.

    ``responses`` is consumed in order by ``chat``. ``complete`` always returns
    an empty string. ``read_file``/``write_file``/``list_files`` operate on the
    real filesystem relative to *workspace*.
    """

    def __init__(self, responses=None, workspace=None):
        self.responses = list(responses or [])
        self.calls = []
        self.workspace = Path(workspace) if workspace is not None else None

    async def chat(self, messages, tools=None, system="", model=None):
        self.calls.append(
            {"messages": messages, "tools": tools, "system": system, "model": model}
        )
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def complete(self, prompt, system="", model=None):
        self.calls.append({"prompt": prompt, "system": system, "model": model})
        return ""

    async def read_file(self, path):
        if self.workspace is not None:
            path = str(self.workspace / path)
        return Path(path).read_text()

    async def write_file(self, path, content):
        if self.workspace is not None:
            path = str(self.workspace / path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(content)

    def list_files(self, directory):
        if self.workspace is not None:
            directory = str(self.workspace / directory)
        return [str(p) for p in Path(directory).rglob("*") if p.is_file()]


@pytest.fixture
def fake_llm_client():
    """Return a FakeLLMClient with no pre-loaded responses."""
    return FakeLLMClient()


@pytest.fixture
def make_settings(tmp_path):
    """Return a Settings factory bound to a temp workspace."""

    def _make(**overrides):
        base = dict(workspace=tmp_path, _env_file=None)
        base.update(overrides)
        return Settings(**base)

    return _make


@pytest.fixture
def sample_task():
    """Return a sample TaskModel."""
    return TaskModel(id="1", description="do the thing", files=["a.py"])


@pytest.fixture
def worker_result():
    """Return a successful WorkerResult."""
    from furrow.config import WorkerResult

    return WorkerResult(summary="done", success=True, files_changed=["a.py"])


@pytest.fixture
def test_result_passed():
    """Return a passing TestResult."""
    from furrow.config import TestResult

    return TestResult(passed=True, summary="all tests passed", failures=[])


@pytest.fixture
def test_result_failed():
    """Return a failing TestResult."""
    from furrow.config import TestResult

    return TestResult(
        passed=False,
        summary="tests failed",
        failures=["test_foo - assertion error"],
    )
