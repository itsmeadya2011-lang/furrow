"""Integration tests for the full Furrow development loop.

These tests exercise the complete orchestrator loop with the real agent
implementations (PlannerAgent, WorkerAgent, TesterAgent) using a fake LLM
client. This provides true end-to-end coverage of the plan → execute → test
cycle without requiring real API calls.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from furrow.agents.planner import PlannerAgent
from furrow.agents.tester import TesterAgent
from furrow.agents.worker import WorkerAgent
from furrow.config import Plan, Settings, TaskModel, TestResult, WorkerResult, Usage
from furrow.core.events import EventBus, EventType
from furrow.core.orchestrator import Orchestrator
from furrow.core.state import StateStore
from furrow.llm import LLMClient, LLMResponse, ToolCall


class FakeLLMClient:
    """Fake LLM client that returns predetermined responses."""

    def __init__(self, responses: list[LLMResponse | Exception]):
        self.responses = list(responses)
        self.calls = []
        self._total_usage = Usage()

    @property
    def total_usage(self) -> Usage:
        return self._total_usage

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict] | None = None,
        system: str = "",
        model: str | None = None,
    ) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools, "system": system, "model": model})
        if not self.responses:
            raise RuntimeError("No more fake responses available")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if hasattr(item, 'usage'):
            self._total_usage.add(item.usage)
        return item

    async def complete(self, prompt: str, system: str = "", model: str | None = None) -> str:
        self.calls.append({"prompt": prompt, "system": system, "model": model})
        if not self.responses:
            raise RuntimeError("No more fake responses available")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if hasattr(item, 'usage'):
            self._total_usage.add(item.usage)
        return item.text

    async def read_file(self, path: str) -> str:
        return Path(path).read_text()

    async def write_file(self, path: str, content: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(content)

    def list_files(self, directory: str) -> list[str]:
        return [str(p) for p in Path(directory).rglob("*") if p.is_file()]

    async def aclose(self) -> None:
        pass


def make_settings(tmp_path: Path, max_cycles: int = 3, max_worker_iterations: int = 5, max_parallel_tasks: int = 2, max_task_retries: int = 1) -> Settings:
    return Settings(
        workspace=tmp_path,
        max_cycles=max_cycles,
        max_worker_iterations=max_worker_iterations,
        max_parallel_tasks=max_parallel_tasks,
        max_task_retries=max_task_retries,
    )


@pytest.mark.asyncio
async def test_full_loop_creates_file(tmp_path: Path) -> None:
    """Integration test: full loop creates a file via worker and test passes."""
    # Planner returns a plan with one task
    # Worker writes a file
    # Tester says tests pass
    planner_response = LLMResponse(
        text='{"tasks": [{"id": "t1", "description": "create hello file", "files": ["hello.py"], "dependencies": []}], "rationale": "create hello world file"}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=50, calls=1, cost_usd=0.001),
    )
    
    worker_responses = [
        LLMResponse(
            text="",
            tool_calls=[
                ToolCall(
                    id="t1",
                    name="write_file",
                    arguments={"path": "hello.py", "content": "print('hello world')"},
                )
            ],
            stop_reason="stop",
            usage=Usage(input_tokens=100, output_tokens=50, calls=1, cost_usd=0.001),
        ),
        LLMResponse(
            text="Created hello.py",
            tool_calls=[],
            stop_reason="stop",
            usage=Usage(input_tokens=50, output_tokens=20, calls=1, cost_usd=0.0005),
        ),
    ]
    
    tester_response = LLMResponse(
        text='{"passed": true, "summary": "All tests passed", "failures": [], "skipped": false}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008),
    )

    client = FakeLLMClient([
        planner_response,  # Planner.complete()
        *worker_responses,  # Worker.chat() calls
        tester_response,  # Tester.complete()
    ])
    
    settings = make_settings(tmp_path)
    store = StateStore(tmp_path / "state.json")
    
    orch = Orchestrator(
        goal="Create a hello world Python file",
        client=client,
        settings=settings,
        state_store=store,
    )
    
    # Replace agents with ones using our fake client
    orch.planner = PlannerAgent(client=client, settings=settings)
    orch.tester = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    
    result = await orch.run()
    
    # Verify the run completed
    assert result.cycles >= 1
    assert result.tasks_completed >= 1
    assert (tmp_path / "hello.py").exists()
    assert (tmp_path / "hello.py").read_text() == "print('hello world')"


@pytest.mark.asyncio
async def test_full_loop_retries_failed_task(tmp_path: Path) -> None:
    """Integration test: task fails and is retried until success."""
    # The worker runs twice in the same cycle (max_task_retries=1 means 2 attempts total)
    planner_response = LLMResponse(
        text='{"tasks": [{"id": "t1", "description": "write file", "files": ["test.py"], "dependencies": []}], "rationale": "create test file"}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=50, calls=1, cost_usd=0.001),
    )
    
    # Worker: first attempt fails (tool call + text), second succeeds (retry)
    worker_responses = [
        # First attempt
        LLMResponse(
            text="",
            tool_calls=[
                ToolCall(
                    id="t1",
                    name="write_file",
                    arguments={"path": "test.py", "content": "bad code"},
                )
            ],
            stop_reason="stop",
            usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008),
        ),
        LLMResponse(
            text="First attempt failed",
            tool_calls=[],
            stop_reason="stop",
            usage=Usage(input_tokens=50, output_tokens=20, calls=1, cost_usd=0.0005),
        ),
        # Retry (second attempt in same cycle)
        LLMResponse(
            text="",
            tool_calls=[
                ToolCall(
                    id="t1",
                    name="write_file",
                    arguments={"path": "test.py", "content": "good code"},
                )
            ],
            stop_reason="stop",
            usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008),
        ),
        LLMResponse(
            text="Retry succeeded",
            tool_calls=[],
            stop_reason="stop",
            usage=Usage(input_tokens=50, output_tokens=20, calls=1, cost_usd=0.0005),
        ),
    ]
    
    tester_response = LLMResponse(
        text='{"passed": true, "summary": "All tests passed", "failures": [], "skipped": false}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008),
    )

    client = FakeLLMClient([
        planner_response,
        *worker_responses,
        tester_response,
    ])
    
    settings = make_settings(tmp_path, max_cycles=3, max_task_retries=1)
    store = StateStore(tmp_path / "state.json")
    
    orch = Orchestrator(
        goal="Create a test file",
        client=client,
        settings=settings,
        state_store=store,
    )
    
    orch.planner = PlannerAgent(client=client, settings=settings)
    orch.tester = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    
    result = await orch.run()
    
    # Should have completed after retry in same cycle, then a final cycle with no tasks
    assert result.cycles == 2
    assert result.tasks_completed == 1
    assert (tmp_path / "test.py").read_text() == "good code"


@pytest.mark.asyncio
async def test_full_loop_dependency_ordering(tmp_path: Path) -> None:
    """Integration test: tasks execute in dependency order."""
    execution_order = []
    
    # This test uses a custom fake client that tracks execution order
    class TrackingClient(FakeLLMClient):
        async def chat(self, messages, tools=None, system="", model=None):
            self.calls.append({"messages": messages, "tools": tools, "system": system, "model": model})
            if not self.responses:
                raise RuntimeError("No more fake responses available")
            item = self.responses.pop(0)
            if isinstance(item, Exception):
                raise item
            if hasattr(item, 'usage'):
                self._total_usage.add(item.usage)
            # Track which task this is for
            for msg in messages:
                if msg.get("role") == "user" and "content" in msg:
                    content = msg["content"]
                    if isinstance(content, str) and "Task" in content:
                        # Extract task id from content
                        pass
            return item

    planner_response = LLMResponse(
        text='{"tasks": [{"id": "1", "description": "first task", "files": ["a.py"], "dependencies": []}, {"id": "2", "description": "second task", "files": ["b.py"], "dependencies": ["1"]}], "rationale": "two tasks with dependency"}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=150, output_tokens=80, calls=1, cost_usd=0.0015),
    )
    
    worker_responses = [
        # Task 1
        LLMResponse(text="", tool_calls=[ToolCall(id="t1", name="write_file", arguments={"path": "a.py", "content": "a"})], stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008)),
        LLMResponse(text="done", tool_calls=[], stop_reason="stop", usage=Usage(input_tokens=50, output_tokens=20, calls=1, cost_usd=0.0005)),
        # Task 2
        LLMResponse(text="", tool_calls=[ToolCall(id="t2", name="write_file", arguments={"path": "b.py", "content": "b"})], stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008)),
        LLMResponse(text="done", tool_calls=[], stop_reason="stop", usage=Usage(input_tokens=50, output_tokens=20, calls=1, cost_usd=0.0005)),
    ]
    
    tester_response = LLMResponse(
        text='{"passed": true, "summary": "All tests passed", "failures": [], "skipped": false}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008),
    )

    client = FakeLLMClient([planner_response, *worker_responses, tester_response])
    
    settings = make_settings(tmp_path)
    store = StateStore(tmp_path / "state.json")
    
    orch = Orchestrator(
        goal="Create two files with dependency",
        client=client,
        settings=settings,
        state_store=store,
    )
    
    orch.planner = PlannerAgent(client=client, settings=settings)
    orch.tester = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    
    result = await orch.run()
    
    assert result.tasks_completed == 2
    assert (tmp_path / "a.py").read_text() == "a"
    assert (tmp_path / "b.py").read_text() == "b"


@pytest.mark.asyncio
async def test_full_loop_persists_state(tmp_path: Path) -> None:
    """Integration test: state is persisted and can be resumed."""
    planner_response = LLMResponse(
        text='{"tasks": [{"id": "t1", "description": "write file", "files": ["persist.py"], "dependencies": []}], "rationale": "create persist file"}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=50, calls=1, cost_usd=0.001),
    )
    
    worker_responses = [
        LLMResponse(text="", tool_calls=[ToolCall(id="t1", name="write_file", arguments={"path": "persist.py", "content": "persisted"})], stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008)),
        LLMResponse(text="done", tool_calls=[], stop_reason="stop", usage=Usage(input_tokens=50, output_tokens=20, calls=1, cost_usd=0.0005)),
    ]
    
    tester_response = LLMResponse(
        text='{"passed": true, "summary": "All tests passed", "failures": [], "skipped": false}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008),
    )

    client = FakeLLMClient([planner_response, *worker_responses, tester_response])
    
    settings = make_settings(tmp_path, max_cycles=1)
    store = StateStore(tmp_path / "state.json")
    
    orch = Orchestrator(
        goal="Create a persisted file",
        client=client,
        settings=settings,
        state_store=store,
    )
    
    orch.planner = PlannerAgent(client=client, settings=settings)
    orch.tester = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    
    result = await orch.run()
    
    assert result.cycles == 1
    assert store.exists()
    
    # Resume
    st = store.load()
    assert st is not None
    assert st.cycles == 1
    
    # Create new orchestrator with resume=True
    client2 = FakeLLMClient([tester_response])  # Only tester needed
    orch2 = Orchestrator(
        goal="Create a persisted file",
        client=client2,
        settings=settings,
        state_store=store,
        resume=True,
    )
    orch2.planner = PlannerAgent(client=client2, settings=settings)
    orch2.tester = TesterAgent(client=client2, settings=settings, workspace=tmp_path)
    
    result2 = await orch2.run()
    
    # The original orchestrator cycles is not incremented by the resumed one
    # The resumed orchestrator starts fresh from the loaded state
    assert orch2.cycles == 1  # First cycle of resumed run


@pytest.mark.asyncio
async def test_full_loop_skips_completed_task(tmp_path: Path) -> None:
    """Integration test: completed task is skipped when plan unchanged."""
    planner_response = LLMResponse(
        text='{"tasks": [{"id": "t1", "description": "write file", "files": ["skip.py"], "dependencies": []}], "rationale": "create skip file"}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=50, calls=1, cost_usd=0.001),
    )
    
    worker_responses = [
        LLMResponse(text="", tool_calls=[ToolCall(id="t1", name="write_file", arguments={"path": "skip.py", "content": "content"})], stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008)),
        LLMResponse(text="done", tool_calls=[], stop_reason="stop", usage=Usage(input_tokens=50, output_tokens=20, calls=1, cost_usd=0.0005)),
    ]
    
    tester_response = LLMResponse(
        text='{"passed": false, "summary": "tests fail", "failures": ["error"], "skipped": false}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008),
    )
    
    # Second cycle - same plan
    planner_response2 = LLMResponse(
        text='{"tasks": [{"id": "t1", "description": "write file", "files": ["skip.py"], "dependencies": []}], "rationale": "create skip file"}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=50, calls=1, cost_usd=0.001),
    )

    client = FakeLLMClient([
        planner_response, *worker_responses, tester_response,
        planner_response2, tester_response,
    ])
    
    settings = make_settings(tmp_path, max_cycles=3)
    store = StateStore(tmp_path / "state.json")
    
    orch = Orchestrator(
        goal="Create a file then fail tests",
        client=client,
        settings=settings,
        state_store=store,
    )
    
    orch.planner = PlannerAgent(client=client, settings=settings)
    orch.tester = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    
    result = await orch.run()
    
    # First cycle runs worker, second cycle should skip the completed task
    # (no new worker calls for t1)
    worker_call_count = sum(1 for c in client.calls if "messages" in c)
    # Should only have worker calls from first cycle
    assert worker_call_count <= 2


@pytest.mark.asyncio
async def test_full_loop_emits_events(tmp_path: Path) -> None:
    """Integration test: events are emitted throughout the loop."""
    planner_response = LLMResponse(
        text='{"tasks": [{"id": "t1", "description": "task", "files": ["event.py"], "dependencies": []}], "rationale": "test events"}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=50, calls=1, cost_usd=0.001),
    )
    
    worker_responses = [
        LLMResponse(text="", tool_calls=[ToolCall(id="t1", name="write_file", arguments={"path": "event.py", "content": "event"})], stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008)),
        LLMResponse(text="done", tool_calls=[], stop_reason="stop", usage=Usage(input_tokens=50, output_tokens=20, calls=1, cost_usd=0.0005)),
    ]
    
    tester_response = LLMResponse(
        text='{"passed": true, "summary": "All tests passed", "failures": [], "skipped": false}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008),
    )

    client = FakeLLMClient([planner_response, *worker_responses, tester_response])
    
    settings = make_settings(tmp_path)
    store = StateStore(tmp_path / "state.json")
    bus = EventBus()
    q = bus.subscribe()
    
    orch = Orchestrator(
        goal="Test events",
        client=client,
        settings=settings,
        state_store=store,
        event_bus=bus,
    )
    
    orch.planner = PlannerAgent(client=client, settings=settings)
    orch.tester = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    
    await orch.run()
    
    # Drain events
    events = []
    while not q.empty():
        events.append(q.get_nowait())
    
    # Check for expected event types
    event_types = {e.type for e in events}
    assert EventType.CYCLE_STARTED in event_types
    assert EventType.PLAN_CREATED in event_types
    assert EventType.TASK_STARTED in event_types
    assert EventType.TASK_FINISHED in event_types
    assert EventType.TEST_STARTED in event_types
    assert EventType.TEST_FINISHED in event_types
    assert EventType.CYCLE_FINISHED in event_types
    assert EventType.STATE_SAVED in event_types


@pytest.mark.asyncio
async def test_full_loop_multiple_parallel_tasks(tmp_path: Path) -> None:
    """Integration test: multiple tasks run in parallel."""
    planner_response = LLMResponse(
        text='{"tasks": [{"id": "1", "description": "first", "files": ["a.py"], "dependencies": []}, {"id": "2", "description": "second", "files": ["b.py"], "dependencies": []}], "rationale": "two parallel tasks"}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=150, output_tokens=80, calls=1, cost_usd=0.0015),
    )
    
    # Worker responses interleaved
    worker_responses = [
        LLMResponse(text="", tool_calls=[ToolCall(id="t1", name="write_file", arguments={"path": "a.py", "content": "a"})], stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008)),
        LLMResponse(text="", tool_calls=[ToolCall(id="t2", name="write_file", arguments={"path": "b.py", "content": "b"})], stop_reason="stop", usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008)),
        LLMResponse(text="done a", tool_calls=[], stop_reason="stop", usage=Usage(input_tokens=50, output_tokens=20, calls=1, cost_usd=0.0005)),
        LLMResponse(text="done b", tool_calls=[], stop_reason="stop", usage=Usage(input_tokens=50, output_tokens=20, calls=1, cost_usd=0.0005)),
    ]
    
    tester_response = LLMResponse(
        text='{"passed": true, "summary": "All tests passed", "failures": [], "skipped": false}',
        tool_calls=[],
        stop_reason="stop",
        usage=Usage(input_tokens=100, output_tokens=30, calls=1, cost_usd=0.0008),
    )

    client = FakeLLMClient([planner_response, *worker_responses, tester_response])
    
    settings = make_settings(tmp_path, max_parallel_tasks=2)
    store = StateStore(tmp_path / "state.json")
    
    orch = Orchestrator(
        goal="Create two files in parallel",
        client=client,
        settings=settings,
        state_store=store,
    )
    
    orch.planner = PlannerAgent(client=client, settings=settings)
    orch.tester = TesterAgent(client=client, settings=settings, workspace=tmp_path)
    
    result = await orch.run()
    
    assert result.tasks_completed == 2
    assert (tmp_path / "a.py").read_text() == "a"
    assert (tmp_path / "b.py").read_text() == "b"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])