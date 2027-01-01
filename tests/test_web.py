"""Tests for the Furrow web server.

Nothing here may touch the network and no real run may start: the orchestrator
is always replaced by :class:`FakeOrchestrator` and the settings point at a
temporary directory.
"""

from __future__ import annotations

import asyncio
import json
import re
import shutil
import subprocess
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, ClassVar, cast

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.websockets import WebSocketDisconnect

from furrow.config import Provider, RunResult, settings
from furrow.core.events import Event, EventBus, EventType
from furrow.core.state import HistoryEntry, RunState, StateStore
from furrow.web import server


class FakeOrchestrator:
    """Stand-in for the real orchestrator: records kwargs, emits two events."""

    init_kwargs: ClassVar[dict[str, Any]] = {}
    instances: ClassVar[list[FakeOrchestrator]] = []

    def __init__(
        self,
        goal: str,
        client: Any = None,
        settings: Any = None,
        state_store: Any = None,
        event_bus: Any = None,
        resume: bool = False,
    ) -> None:
        FakeOrchestrator.instances.append(self)
        FakeOrchestrator.init_kwargs = {
            "goal": goal,
            "client": client,
            "settings": settings,
            "state_store": state_store,
            "event_bus": event_bus,
            "resume": resume,
        }
        self.goal = goal
        self.event_bus = event_bus
        self._status: dict[str, Any] = {
            "goal": goal,
            "original_goal": goal,
            "cycles": 0,
            "stopped_reason": "",
            "tasks": [],
        }

    def status(self) -> dict[str, Any]:
        return self._status

    async def run(self) -> RunResult:
        if self.event_bus is not None:
            self.event_bus.emit(Event(type=EventType.CYCLE_STARTED, data={"cycle": 1}))
            self.event_bus.emit(Event(type=EventType.TASK_FINISHED, data={"task": "1"}))
        return RunResult(
            passed=True,
            cycles=1,
            tasks_completed=1,
            summary="done",
            stopped_reason="goal complete",
        )


class HangingOrchestrator(FakeOrchestrator):
    """Fake orchestrator whose run never finishes on its own."""

    async def run(self) -> RunResult:
        await asyncio.sleep(30)
        raise AssertionError("the hanging run should have been cancelled")


class RecordingClient:
    """Fake LLM client that records whether it was closed."""

    def __init__(self) -> None:
        self.closed = False

    async def aclose(self) -> None:
        self.closed = True


class ClientRecordingOrchestrator(FakeOrchestrator):
    """Fake orchestrator that owns a client recording its own closing."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.client = RecordingClient()


class FailingOrchestrator(ClientRecordingOrchestrator):
    """Fake orchestrator whose run always fails."""

    async def run(self) -> RunResult:
        raise RuntimeError("boom")


class ErrorReturningOrchestrator(FakeOrchestrator):
    """Fake orchestrator whose run reports a failure through RunResult.error."""

    async def run(self) -> RunResult:
        return RunResult(
            passed=False,
            cycles=1,
            tasks_completed=0,
            summary="stopped: planner failed: boom",
            stopped_reason="planner failed: boom",
            error="planner failed: boom",
        )


class HangingClientOrchestrator(ClientRecordingOrchestrator):
    """Fake orchestrator whose run never finishes on its own."""

    async def run(self) -> RunResult:
        await asyncio.sleep(30)
        raise AssertionError("the hanging run should have been cancelled")


def _wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    """Poll ``predicate`` until it holds or the timeout expires."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


@pytest.fixture(autouse=True)
def isolated_server(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Path]:
    """Point the server at a temporary workspace and reset the run registry."""
    run_settings = settings.model_copy(update={"workspace": tmp_path})
    monkeypatch.setattr(server, "settings", run_settings)
    server._reset_registry()
    yield tmp_path
    server._reset_registry()


@pytest.fixture
def fake_orchestrator(monkeypatch: pytest.MonkeyPatch) -> type[FakeOrchestrator]:
    """Replace the orchestrator in the web layer with the fake one."""
    FakeOrchestrator.init_kwargs = {}
    FakeOrchestrator.instances.clear()
    monkeypatch.setattr("furrow.web.server.Orchestrator", FakeOrchestrator)
    return FakeOrchestrator


@pytest.fixture
def client() -> Iterator[TestClient]:
    """A test client bound to the Furrow web app."""
    with TestClient(server.app) as test_client:
        yield test_client


def test_index_returns_html(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Furrow" in response.text


def test_index_contains_ui_hooks(client: TestClient) -> None:
    """The served page exposes stable hooks for the new UI."""
    html = client.get("/").text

    # Goal input, Start/Resume buttons and the log still exist.
    for hook in (
        'id="goal"',
        'id="start"',
        'id="resume"',
        'id="log"',
    ):
        assert hook in html, f"missing hook {hook}"

    # New status header hooks.
    for hook in (
        'id="goal-display"',
        'id="cycle"',
        'id="state"',
        'id="stopped-reason"',
        'id="usage"',
    ):
        assert hook in html, f"missing hook {hook}"

    # Task panel container.
    assert 'id="tasks"' in html


def test_index_uses_text_content_for_untrusted_text(client: TestClient) -> None:
    """Task text is assigned via textContent, never innerHTML interpolation."""
    html = client.get("/").text

    assert "textContent" in html
    assert "innerHTML" not in html


def test_index_script_declares_every_element_reference(client: TestClient) -> None:
    """Every ``*El`` identifier used in the inline script is declared there.

    Regression test for the bug where ``renderStatus()`` referenced
    ``goalDisplayEl``, ``cycleEl``, ``stateEl``, ``stoppedReasonEl`` and
    ``usageEl`` without declaring them, so every call threw a ReferenceError
    that ``loadStatus()`` swallowed in its catch.
    """
    html = client.get("/").text
    script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]

    used = set(re.findall(r"\b([A-Za-z_$][A-Za-z0-9_$]*El)\b", script))
    declared = set(re.findall(r"\bconst\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=", script))

    undeclared = used - declared
    assert not undeclared, f"used but never declared: {sorted(undeclared)}"


def test_index_status_header_elements_bound_in_script(client: TestClient) -> None:
    """The script binds to every status header element present in the page."""
    html = client.get("/").text
    script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]

    for element_id in ("goal-display", "cycle", "state", "stopped-reason", "usage"):
        assert f"getElementById('{element_id}')" in script, (
            f"script does not bind to #{element_id}"
        )


def test_index_script_resets_summary_when_a_run_starts(client: TestClient) -> None:
    """Starting a run resets the summary tracker so every run logs its summary.

    Regression test for the bug where ``lastSummary`` was never reset: two
    consecutive runs ending with the same summary (e.g. "stopped: goal
    complete") produced only one summary line in the log.
    """
    html = client.get("/").text
    script = html.split("<script>", 1)[1].rsplit("</script>", 1)[0]
    lines = script.splitlines()

    send_indexes = [index for index, line in enumerate(lines) if "socket.send(" in line]
    assert send_indexes, "the script never sends the start/resume message"

    for index in send_indexes:
        window = "\n".join(lines[max(0, index - 5) : index + 1])
        assert "lastSummary = null" in window, (
            "the summary tracker is not reset next to the start/resume message"
        )


def test_api_state_without_state(client: TestClient) -> None:
    response = client.get("/api/state")

    assert response.status_code == 200
    body = response.json()
    assert body["exists"] is False
    assert body["state"] is None


def test_api_state_with_state(client: TestClient, tmp_path: Path) -> None:
    store = StateStore(tmp_path / ".furrow" / "state.json")
    store.save(RunState(goal="ship it", original_goal="ship it", cycles=1))

    response = client.get("/api/state")

    assert response.status_code == 200
    body = response.json()
    assert body["exists"] is True
    assert body["state"]["original_goal"] == "ship it"


def test_api_history_without_state(client: TestClient) -> None:
    response = client.get("/api/history")

    assert response.status_code == 200
    body = response.json()
    assert body["history"] == []
    assert body["count"] == 0
    assert body["exists"] is False


def test_api_history_returns_newest_first_and_respects_limit(
    client: TestClient, tmp_path: Path
) -> None:
    store = StateStore(tmp_path / ".furrow" / "state.json")
    store.save(
        RunState(
            goal="g",
            original_goal="g",
            history=[
                HistoryEntry(cycle=1, tests_passed=True, test_summary="one"),
                HistoryEntry(cycle=2, tests_passed=False, test_summary="two"),
            ],
        )
    )

    response = client.get("/api/history")
    assert response.status_code == 200
    body = response.json()
    assert [e["cycle"] for e in body["history"]] == [2, 1]
    assert body["history"][0]["test_summary"] == "two"
    assert body["count"] == 2

    response = client.get("/api/history?limit=1")
    assert response.status_code == 200
    body = response.json()
    assert [e["cycle"] for e in body["history"]] == [2]
    assert body["count"] == 2


def test_api_history_corrupt_state_reports_empty_but_existing(
    client: TestClient, tmp_path: Path
) -> None:
    state_path = tmp_path / ".furrow" / "state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text("{not json", encoding="utf-8")

    response = client.get("/api/history")

    assert response.status_code == 200
    body = response.json()
    assert body["history"] == []
    assert body["count"] == 0
    assert body["exists"] is True


def test_api_history_rejects_an_invalid_limit(client: TestClient) -> None:
    assert client.get("/api/history?limit=0").status_code == 422
    assert client.get("/api/history?limit=101").status_code == 422


def test_index_contains_history_panel(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert 'id="history-list"' in html
    assert "renderHistory" in html
    assert "/api/history" in html


def test_index_script_loads_history_without_polling(client: TestClient) -> None:
    response = client.get("/")
    html = response.text
    start = html.index("<script>")
    end = html.index("</script>", start)
    script = html[start + len("<script>"):end]
    assert script.count("/api/history") == 1
    assert "loadHistory();" in script
    assert "setInterval(" not in script
    assert script.endswith("loadState();\n  loadStatus();")
    assert script.count("/api/status") == 1

def test_api_start_returns_started(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    response = client.post("/api/start", json={"goal": "build it"})

    assert response.status_code == 200
    body = response.json()
    assert body["started"] is True
    assert body["goal"] == "build it"
    kwargs = fake_orchestrator.init_kwargs
    assert kwargs["goal"] == "build it"
    assert kwargs["resume"] is False
    assert kwargs["event_bus"] is not None


def test_api_start_applies_the_test_command_override(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """POST /api/start accepts ``test_command`` and applies it to the run."""
    response = client.post(
        "/api/start", json={"goal": "build it", "test_command": "pytest -x"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["started"] is True
    assert body["goal"] == "build it"
    assert fake_orchestrator.init_kwargs["settings"].test_command == "pytest -x"


def test_api_start_blank_test_command_means_auto_detect(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A blank ``test_command`` is treated as "no explicit command" (None)."""
    response = client.post("/api/start", json={"goal": "build it", "test_command": ""})

    assert response.status_code == 200
    assert response.json()["started"] is True
    assert not fake_orchestrator.init_kwargs["settings"].test_command


def test_api_start_without_test_command_keeps_the_default(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """Omitting ``test_command`` leaves the default untouched (no behavior change)."""
    response = client.post("/api/start", json={"goal": "build it"})

    assert response.status_code == 200
    assert fake_orchestrator.init_kwargs["settings"].test_command == server.settings.test_command


def test_api_start_rejects_a_second_run(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    server._CURRENT["running"] = True

    response = client.post("/api/start", json={"goal": "build it"})

    assert response.status_code == 409
    body = response.json()
    assert body["started"] is False
    assert body["error"] == "a run is already in progress"


def test_api_status(client: TestClient, fake_orchestrator: type[FakeOrchestrator]) -> None:
    client.post("/api/start", json={"goal": "build it"})

    response = client.get("/api/status")

    assert response.status_code == 200
    body = response.json()
    assert "running" in body
    assert "status" in body
    assert "result" in body


def test_api_status_reports_run_error(client: TestClient) -> None:
    server._CURRENT["error"] = "boom"

    response = client.get("/api/status")

    assert response.status_code == 200
    assert response.json()["error"] == "boom"
    server._reset_registry()


def test_websocket_streams_events(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    messages: list[dict[str, Any]] = []

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "g"})
        for _ in range(20):
            try:
                message = ws.receive_json()
            except WebSocketDisconnect:
                break
            messages.append(message)
            if message.get("type") == "done":
                break

    events = [message for message in messages if message.get("type") != "done"]
    assert events, f"expected at least one event message, got {messages}"
    assert any(message.get("type") == "cycle_started" for message in events)
    assert any(message.get("type") == "task_finished" for message in events)

    done = messages[-1]
    assert done["type"] == "done"
    assert done["message"] == "done"
    assert done["data"]["passed"] is True


def test_websocket_requires_goal(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    messages: list[dict[str, Any]] = []

    with client.websocket_connect("/ws") as ws:
        ws.send_json({})
        try:
            messages.append(ws.receive_json())
        except WebSocketDisconnect:
            messages.append({"type": "closed"})

    assert messages, "the server must answer instead of hanging"
    assert "error" in json.dumps(messages[-1]).lower()


def test_websocket_rejects_a_second_run(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    # The registry is reset again by the ``isolated_server`` fixture.
    server._CURRENT["running"] = True

    messages: list[dict[str, Any]] = []
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "x"})
        try:
            messages.append(ws.receive_json())
        except WebSocketDisconnect:
            messages.append({"type": "closed"})

    assert messages, "the server must answer instead of hanging"
    assert messages[0]["type"] == "error"
    assert "already in progress" in messages[0]["message"]
    assert fake_orchestrator.instances == [], "no second run may be started"
    assert server._CURRENT["running"] is True, "the running run must not be touched"


def test_websocket_rejects_a_negative_max_cycles(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """The websocket path cannot smuggle an out-of-range ``max_cycles`` past the request model.

    The payload is rejected with an error frame and no run is started.
    """
    messages: list[dict[str, Any]] = []

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "x", "max_cycles": -1})
        try:
            messages.append(ws.receive_json())
        except WebSocketDisconnect:
            messages.append({"type": "closed"})

    assert messages, "the server must answer instead of hanging"
    assert messages[0]["type"] == "error"
    assert "max_cycles" in messages[0]["message"]
    assert fake_orchestrator.instances == [], "no run may be started"
    assert server._CURRENT.get("running") is False


def test_websocket_applies_a_valid_max_cycles_override(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A valid ``max_cycles`` override reaches the orchestrator of the run."""
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "g", "max_cycles": 2})
        for _ in range(20):
            try:
                message = ws.receive_json()
            except WebSocketDisconnect:
                break
            if message.get("type") == "done":
                break

    assert fake_orchestrator.instances, "the run must have started"
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.max_cycles == 2


def test_websocket_rejects_a_non_positive_max_cost(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """The websocket path cannot smuggle a non-positive ``max_cost_usd`` past the request model."""
    messages: list[dict[str, Any]] = []

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "x", "max_cost_usd": 0})
        try:
            messages.append(ws.receive_json())
        except WebSocketDisconnect:
            messages.append({"type": "closed"})

    assert messages, "the server must answer instead of hanging"
    assert messages[0]["type"] == "error"
    assert "max_cost_usd" in messages[0]["message"]
    assert fake_orchestrator.instances == [], "no run may be started"
    assert server._CURRENT.get("running") is False


def test_websocket_applies_a_valid_max_cost_override(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A valid ``max_cost_usd`` override reaches the settings of the run."""
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "g", "max_cost_usd": 4})
        for _ in range(20):
            try:
                message = ws.receive_json()
            except WebSocketDisconnect:
                break
            if message.get("type") == "done":
                break

    assert fake_orchestrator.instances, "the run must have started"
    assert fake_orchestrator.init_kwargs["settings"].max_cost_usd == 4


def test_websocket_applies_the_test_command_override(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """The websocket payload accepts ``test_command`` and applies it."""
    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "g", "test_command": "pytest -x"})
        for _ in range(20):
            try:
                message = ws.receive_json()
            except WebSocketDisconnect:
                break
            if message.get("type") == "done":
                break

    assert fake_orchestrator.instances, "the run must have started"
    assert fake_orchestrator.init_kwargs["settings"].test_command == "pytest -x"


def test_websocket_applies_model_and_max_parallel_tasks_overrides(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A model override and another override reach the orchestrator's settings."""
    with client.websocket_connect("/ws") as ws:
        ws.send_json(
            {"goal": "g", "model": "claude-opus-4-1", "max_parallel_tasks": 7}
        )
        for _ in range(20):
            try:
                message = ws.receive_json()
            except WebSocketDisconnect:
                break
            if message.get("type") == "done":
                break

    assert fake_orchestrator.instances, "the run must have started"
    run_settings = fake_orchestrator.init_kwargs["settings"]
    # ``model`` mirrors the CLI ``--model``: it sets planner, worker and tester too.
    assert run_settings.model == "claude-opus-4-1"
    assert run_settings.planner_model == "claude-opus-4-1"
    assert run_settings.worker_model == "claude-opus-4-1"
    assert run_settings.tester_model == "claude-opus-4-1"
    assert run_settings.max_parallel_tasks == 7


def test_websocket_applies_per_role_model_overrides(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """``model`` sets all roles and ``worker_model`` wins over it for the worker."""
    with client.websocket_connect("/ws") as ws:
        ws.send_json(
            {"goal": "g", "model": "all", "worker_model": "w"}
        )
        for _ in range(20):
            try:
                message = ws.receive_json()
            except WebSocketDisconnect:
                break
            if message.get("type") == "done":
                break

    assert fake_orchestrator.instances, "the run must have started"
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.model == "all"
    assert run_settings.planner_model == "all"
    assert run_settings.worker_model == "w"
    assert run_settings.tester_model == "all"


def test_websocket_applies_per_role_provider_overrides(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """Per-role provider overrides reach the run settings via the websocket."""
    with client.websocket_connect("/ws") as ws:
        ws.send_json(
            {
                "goal": "g",
                "planner_provider": "openai",
                "worker_provider": "ollama",
                "tester_provider": "anthropic",
            }
        )
        for _ in range(20):
            try:
                message = ws.receive_json()
            except WebSocketDisconnect:
                break
            if message.get("type") == "done":
                break

    assert fake_orchestrator.instances, "the run must have started"
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.planner_provider is Provider.OPENAI
    assert run_settings.worker_provider is Provider.OLLAMA
    assert run_settings.tester_provider is Provider.ANTHROPIC


def test_websocket_rejects_out_of_range_overrides_without_starting_a_run(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """Out-of-range tuning overrides are rejected on the websocket path.

    The payload is answered with an error frame and no run is started.
    """
    messages: list[dict[str, Any]] = []

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "x", "max_parallel_tasks": 0})
        try:
            messages.append(ws.receive_json())
        except WebSocketDisconnect:
            messages.append({"type": "closed"})

    assert messages, "the server must answer instead of hanging"
    assert messages[0]["type"] == "error"
    assert "max_parallel_tasks" in messages[0]["message"]
    assert fake_orchestrator.instances == [], "no run may be started"
    assert server._CURRENT.get("running") is False


def test_websocket_resume_uses_the_persisted_original_goal(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator], isolated_server: Path
) -> None:
    """A websocket resume with a different goal runs the saved original goal.

    Regression test for the bug where the websocket resume used the typed goal
    instead of the persisted ``original_goal``.
    """
    store = StateStore(isolated_server / ".furrow" / "state.json")
    store.save(RunState(goal="amended goal", original_goal="ship it", cycles=1))

    messages: list[dict[str, Any]] = []

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "typed goal", "resume": True})
        for _ in range(20):
            try:
                message = ws.receive_json()
            except WebSocketDisconnect:
                break
            messages.append(message)
            if message.get("type") == "done":
                break

    assert messages, "the server must answer instead of hanging"
    assert fake_orchestrator.instances, "the resumed run must have started"
    kwargs = fake_orchestrator.init_kwargs
    assert kwargs["goal"] == "ship it"
    assert kwargs["resume"] is True
    assert messages[-1]["type"] == "done"


def test_websocket_resume_without_state_rejects_a_goal(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A websocket resume without a saved state errors out and starts nothing.

    Regression test for the bug where a foreign run could be started under the
    ``resume`` flag from the websocket path.
    """
    messages: list[dict[str, Any]] = []

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "new goal", "resume": True})
        try:
            messages.append(ws.receive_json())
        except WebSocketDisconnect:
            messages.append({"type": "closed"})

    assert messages, "the server must answer instead of hanging"
    assert messages[0]["type"] == "error"
    assert "no goal to resume" in messages[0]["message"]
    assert fake_orchestrator.instances == [], "no run may be started"


def test_api_status_reports_not_running_after_run(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    client.post("/api/start", json={"goal": "build it"})

    assert _wait_until(lambda: client.get("/api/status").json()["running"] is False), (
        "the run never finished"
    )
    body = client.get("/api/status").json()
    assert body["running"] is False
    assert body["result"] is not None


def test_api_status_surfaces_an_error_returned_by_the_run(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A RunResult.error that is not raised must surface on GET /api/status."""
    monkeypatch.setattr("furrow.web.server.Orchestrator", ErrorReturningOrchestrator)
    ErrorReturningOrchestrator.init_kwargs = {}
    ErrorReturningOrchestrator.instances.clear()

    client.post("/api/start", json={"goal": "build it"})

    assert _wait_until(lambda: client.get("/api/status").json()["running"] is False), (
        "the run never finished"
    )
    body = client.get("/api/status").json()
    assert body["error"] == "planner failed: boom"
    assert body["result"]["error"] == "planner failed: boom"


def test_api_status_clears_error_after_a_successful_run(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A successful run must leave the top-level error field as None."""
    client.post("/api/start", json={"goal": "build it"})

    assert _wait_until(lambda: client.get("/api/status").json()["running"] is False), (
        "the run never finished"
    )
    body = client.get("/api/status").json()
    assert body["error"] is None
    assert body["result"]["error"] is None


def test_websocket_disconnect_clears_the_running_flag(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("furrow.web.server.Orchestrator", HangingOrchestrator)

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "x"})
        assert _wait_until(lambda: server._CURRENT.get("running") is True), "the run never started"

    # The client is gone: the run must be cancelled and the flag cleared.
    assert _wait_until(lambda: client.get("/api/status").json()["running"] is False), (
        "the running flag stayed stuck after the client disconnected"
    )
    body = client.get("/api/status").json()
    assert body["running"] is False
    run_task = server._CURRENT.get("task")
    assert run_task is not None
    assert _wait_until(lambda: bool(run_task.cancelled())), "the run was not cancelled"


def _inline_script(client: TestClient) -> str:
    """The inline script of the served page."""
    html = client.get("/").text
    return html.split("<script>", 1)[1].rsplit("</script>", 1)[0]


def _handler_for(script: str, button_id: str) -> str:
    """The ``onclick`` handler bound to ``#<button_id>`` (inclusive of its end)."""
    marker = f"document.getElementById('{button_id}').onclick"
    start = script.index(marker)
    return script[start : script.index("};", start) + 2]


def test_index_script_does_not_poll_status(client: TestClient) -> None:
    """The inline script must not poll GET /api/status on a timer.

    Documented behavior: the status header is refreshed by status fetches
    triggered by websocket events (task started/finished, done) plus a single
    fetch on page load -- never by a setInterval timer.
    """
    script = _inline_script(client)

    assert "setInterval(" not in script, "the script polls on a timer"
    assert "statusTimer" not in script, "the script still declares statusTimer"

    # /api/status is fetched only inside loadStatus(), never polled on a timer.
    assert script.count("/api/status") == 1, (
        "the script fetches /api/status outside of loadStatus()"
    )

    # Page load still performs a single status fetch at startup.
    assert script.strip().endswith("loadState();\n  loadStatus();"), (
        "page load must end with loadState(); loadStatus()"
    )

    # Event-driven refreshes are preserved.
    assert (
        "if (msg.type === 'task_started' || msg.type === 'task_finished') {"
        in script
    )
    assert "if (msg.type === 'done') {" in script


def test_index_script_never_concatenates_a_raw_status_into_a_class_name(
    client: TestClient,
) -> None:
    """The status class is built from a fixed map, never from the raw status.

    The task status is planned by the LLM, so it is untrusted input: it must
    never end up verbatim in a class name.
    """
    script = _inline_script(client)

    forbidden = (
        r"'status-'\s*\+\s*status\b",
        r'"status-"\s*\+\s*status\b',
        r"'[^']*status-'\s*\+\s*status\b",
        r'"[^"]*status-"\s*\+\s*status\b',
        r"status-\$\{",
        r"className\s*=\s*[^;]*?\+\s*status\s*;",
    )
    for pattern in forbidden:
        assert not re.search(pattern, script), (
            f"the script concatenates a raw status into a class name: {pattern}"
        )

    assert re.search(r"statusEl\.className\s*=\s*[^;]*statusClass\(", script), (
        "the status class is not built from statusClass()"
    )
    assert re.search(r"statusEl\.textContent\s*=", script), (
        "the status text is not written with textContent"
    )


def test_index_script_knows_every_status_and_falls_back_to_unknown(
    client: TestClient,
) -> None:
    """The safe status map lists the known statuses and falls back to unknown."""
    script = _inline_script(client)

    match = re.search(r"const\s+SAFE_STATUSES\s*=\s*\{(.*?)\};", script, re.DOTALL)
    assert match is not None, "the script has no SAFE_STATUSES map"
    body = match.group(1)

    for status in ("pending", "running", "completed", "failed", "blocked", "skipped"):
        assert re.search(rf"\b{status}\s*:", body), f"{status} is missing from the status map"

    assert re.search(r"\bunknown\s*:", body), "the status map has no unknown entry"
    assert "return 'unknown';" in script, "statusClass() has no unknown fallback"


def test_index_script_surfaces_cost_in_render_status(client: TestClient) -> None:
    """The inline script's renderStatus() reads usage.cost_usd and formats it with toFixed(6)."""
    script = _inline_script(client)

    # The script should reference usage.cost_usd
    assert "usage.cost_usd" in script, "script does not read usage.cost_usd"
    # The script should format the cost with toFixed(6)
    assert "toFixed(6)" in script, "script does not format cost with toFixed(6)"
    # The script should conditionally include the cost only when > 0
    assert "cost > 0" in script, "script does not guard cost display with cost > 0"


@pytest.fixture
def recording_orchestrator(
    monkeypatch: pytest.MonkeyPatch,
) -> type[ClientRecordingOrchestrator]:
    """Replace the orchestrator with a fake that owns a closable client."""
    FakeOrchestrator.instances.clear()
    monkeypatch.setattr("furrow.web.server.Orchestrator", ClientRecordingOrchestrator)
    return ClientRecordingOrchestrator


def test_api_start_releases_the_llm_client_when_the_run_finishes(
    client: TestClient, recording_orchestrator: type[ClientRecordingOrchestrator]
) -> None:
    """A finished background run releases the LLM client of the orchestrator."""
    response = client.post("/api/start", json={"goal": "build it"})

    assert response.status_code == 200
    assert len(recording_orchestrator.instances) == 1
    recorder = cast(RecordingClient, recording_orchestrator.instances[0].client)
    assert _wait_until(lambda: recorder.closed), "the run never released the client"


async def test_run_orchestrator_releases_the_client_when_the_run_raises() -> None:
    """A failing run still releases the client: the release lives in a finally."""
    orchestrator = FailingOrchestrator(goal="build it")

    with pytest.raises(RuntimeError):
        await server._run_orchestrator(cast(Any, orchestrator))

    assert orchestrator.client.closed is True


async def test_run_orchestrator_releases_the_client_when_the_run_is_cancelled() -> None:
    """A cancelled run (e.g. the websocket client left) releases the client."""
    orchestrator = HangingClientOrchestrator(goal="build it")

    task = asyncio.create_task(server._run_orchestrator(cast(Any, orchestrator)))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert orchestrator.client.closed is True


class _SentinelOrchestrator:
    """Minimal orchestrator stub: returns a sentinel result, has no client."""

    client = None

    def __init__(self, result: RunResult) -> None:
        self._result = result

    async def run(self) -> RunResult:
        return self._result


class _BoomOrchestrator:
    """Minimal orchestrator stub whose run always fails."""

    client = None

    async def run(self) -> RunResult:
        raise RuntimeError("boom")


async def test_run_and_drain_returns_result() -> None:
    """``_run_and_drain`` returns the orchestrator result and unsubscribes."""
    sentinel = RunResult(
        passed=True,
        cycles=1,
        tasks_completed=1,
        summary="sentinel",
        stopped_reason="goal complete",
    )
    stub = _SentinelOrchestrator(sentinel)
    bus = EventBus()

    result = await server._run_and_drain(cast(Any, stub), bus)

    assert result is sentinel
    assert bus.subscriber_count == 0


async def test_run_and_drain_propagates_exception() -> None:
    """A failing run propagates and still leaves no subscriber behind."""
    stub = _BoomOrchestrator()
    bus = EventBus()

    with pytest.raises(RuntimeError, match="boom"):
        await server._run_and_drain(cast(Any, stub), bus)

    assert bus.subscriber_count == 0


async def test_run_and_drain_awaits_and_cancels_the_drain_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The background drain task is cancelled and awaited, not left pending."""
    sentinel = RunResult(
        passed=True,
        cycles=1,
        tasks_completed=1,
        summary="sentinel",
        stopped_reason="goal complete",
    )
    bus = EventBus()
    created: list[asyncio.Task[Any]] = []
    original_create_task = asyncio.create_task

    def tracking_create_task(coro: Any, **kwargs: Any) -> asyncio.Task[Any]:
        task = original_create_task(coro, **kwargs)
        created.append(task)
        return task

    monkeypatch.setattr(asyncio, "create_task", tracking_create_task)

    result = await server._run_and_drain(cast(Any, _SentinelOrchestrator(sentinel)), bus)

    assert result is sentinel
    assert len(created) == 1
    drain = created[0]
    assert drain.done()
    assert drain.cancelled()
    assert bus.subscriber_count == 0


def test_index_contains_status_skipped_css_rule(client: TestClient) -> None:
    html = client.get("/").text
    assert ".status-skipped" in html


def test_start_request_rejects_negative_max_cycles(client: TestClient) -> None:
    response = client.post("/api/start", json={"goal": "x", "max_cycles": -1})
    assert response.status_code == 422


def test_api_start_rejects_a_negative_max_cycles_without_starting_a_run(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """An out-of-range ``max_cycles`` never reaches the orchestrator."""
    response = client.post("/api/start", json={"goal": "x", "max_cycles": -1})

    assert response.status_code == 422
    assert fake_orchestrator.instances == [], "no run may be started"
    assert server._CURRENT.get("running") is False


def test_api_start_applies_model_and_max_parallel_tasks_overrides(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A model override and another override reach the orchestrator's settings."""
    response = client.post(
        "/api/start",
        json={"goal": "build it", "model": "claude-opus-4-1", "max_parallel_tasks": 7},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["started"] is True
    assert body["goal"] == "build it"
    kwargs = fake_orchestrator.init_kwargs
    assert kwargs["goal"] == "build it"
    run_settings = kwargs["settings"]
    # ``model`` mirrors the CLI ``--model``: it sets planner, worker and tester too.
    assert run_settings.model == "claude-opus-4-1"
    assert run_settings.planner_model == "claude-opus-4-1"
    assert run_settings.worker_model == "claude-opus-4-1"
    assert run_settings.tester_model == "claude-opus-4-1"
    assert run_settings.max_parallel_tasks == 7


def test_api_start_applies_a_valid_max_cycles_override(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A valid ``max_cycles`` override reaches the orchestrator's settings."""
    response = client.post("/api/start", json={"goal": "build it", "max_cycles": 3})

    assert response.status_code == 200
    body = response.json()
    assert body["started"] is True
    assert fake_orchestrator.init_kwargs["settings"].max_cycles == 3


def test_api_start_applies_per_role_model_overrides(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """``model`` sets all roles and ``worker_model`` wins over it for the worker."""
    response = client.post(
        "/api/start",
        json={"goal": "build it", "model": "all", "worker_model": "w"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["started"] is True
    assert body["goal"] == "build it"
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.model == "all"
    assert run_settings.planner_model == "all"
    assert run_settings.worker_model == "w"
    assert run_settings.tester_model == "all"


def test_api_start_applies_per_role_provider_overrides(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """Per-role provider overrides reach the run settings through HTTP."""
    response = client.post(
        "/api/start",
        json={
            "goal": "build it",
            "planner_provider": "openai",
            "worker_provider": "ollama",
            "tester_provider": "anthropic",
        },
    )

    assert response.status_code == 200
    assert response.json()["started"] is True
    run_settings = fake_orchestrator.init_kwargs["settings"]
    assert run_settings.planner_provider is Provider.OPENAI
    assert run_settings.worker_provider is Provider.OLLAMA
    assert run_settings.tester_provider is Provider.ANTHROPIC


def test_api_start_rejects_out_of_range_overrides_without_starting_a_run(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """Out-of-range tuning overrides are rejected with 422 and never start a run."""
    for payload in (
        {"goal": "x", "max_parallel_tasks": 0},
        {"goal": "x", "request_timeout": 0},
    ):
        response = client.post("/api/start", json=payload)
        assert response.status_code == 422, payload
    assert fake_orchestrator.instances == [], "no run may be started"
    assert server._CURRENT.get("running") is False


def test_run_settings_applies_a_valid_max_cycles_override() -> None:
    """A valid override is applied to the settings of the run."""
    original = server.settings.max_cycles

    run_settings = server._run_settings(3)

    assert run_settings.max_cycles == 3
    assert server.settings.max_cycles == original, "the shared settings must not be modified"


def test_run_settings_without_override_returns_the_current_settings() -> None:
    """Without an override the current settings are used as they are."""
    assert server._run_settings(None) is server.settings


def test_run_settings_rejects_an_out_of_range_max_cycles() -> None:
    """An out-of-range override is rejected instead of silently accepted.

    ``model_copy(update=...)`` skips the pydantic validation, so a negative
    ``max_cycles`` used to build a ``Settings`` object that violates the
    bounds of ``furrow.config.Settings``.
    """
    with pytest.raises(ValidationError):
        server._run_settings(-1)


def test_run_settings_applies_a_valid_max_cost_override() -> None:
    """A valid max-cost override is applied to the settings of the run."""
    run_settings = server._run_settings(max_cost_usd=2.5)
    assert run_settings.max_cost_usd == 2.5


def test_run_settings_rejects_an_out_of_range_max_cost() -> None:
    """A zero or negative max-cost override is rejected instead of silently accepted."""
    with pytest.raises(ValidationError):
        server._run_settings(max_cost_usd=0)


def test_build_orchestrator_uses_run_settings_for_the_state_store(
    fake_orchestrator: type[FakeOrchestrator], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The state store path comes from the run settings, not the module-global settings."""
    custom_workspace = tmp_path / "custom"
    run_settings = server.settings.model_copy(update={"workspace": custom_workspace})
    # ``_build_orchestrator`` forwards every tuning override to ``_run_settings``
    # as keyword arguments, so the stand-in must accept them (it ignores them
    # and returns the fixed ``run_settings`` the test asserts on).
    monkeypatch.setattr(server, "_run_settings", lambda **kwargs: run_settings)

    bus = server.EventBus()
    server._build_orchestrator("g", False, None, bus)

    assert fake_orchestrator.instances, "orchestrator must be instantiated"
    kwargs = fake_orchestrator.init_kwargs
    state_store = kwargs["state_store"]
    assert state_store.path == run_settings.state_path()
    assert state_store.path != server.settings.state_path()


def test_api_start_rejects_a_non_string_goal(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A non-string goal is rejected with 422 and no orchestrator is created."""
    response = client.post("/api/start", json={"goal": ["not", "a", "string"]})

    assert response.status_code == 422
    assert fake_orchestrator.instances == [], "no run may be started"


def test_api_start_applies_a_valid_max_cost_override(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A valid ``max_cost_usd`` override reaches the settings of the run."""
    response = client.post("/api/start", json={"goal": "build it", "max_cost_usd": 2.5})

    assert response.status_code == 200
    assert fake_orchestrator.init_kwargs["settings"].max_cost_usd == 2.5


def test_api_start_rejects_a_non_positive_max_cost(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """A zero max cost is rejected with 422 and no run is started."""
    response = client.post("/api/start", json={"goal": "build it", "max_cost_usd": 0})

    assert response.status_code == 422
    assert fake_orchestrator.instances == [], "no run may be started"


def test_api_start_resume_without_state_returns_400(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator], isolated_server: Path
) -> None:
    """Resuming without a saved state returns 400 and no orchestrator is created."""
    response = client.post("/api/start", json={"goal": "", "resume": True})

    assert response.status_code == 400
    body = response.json()
    assert body["started"] is False
    assert body["error"] == "no goal to resume"
    assert fake_orchestrator.instances == [], "no run may be started"


def test_api_start_resume_ignores_a_different_goal(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator], isolated_server: Path
) -> None:
    """Resume always continues the saved run with its original goal.

    Regression test for the bug where a typed goal silently replaced the
    persisted goal (and, without a state, a foreign run could be started under
    the ``resume`` flag).
    """
    store = StateStore(isolated_server / ".furrow" / "state.json")
    store.save(RunState(goal="amended goal", original_goal="ship it", cycles=1))

    response = client.post("/api/start", json={"goal": "typed goal", "resume": True})

    assert response.status_code == 200
    body = response.json()
    assert body["started"] is True
    assert body["goal"] == "ship it"
    assert fake_orchestrator.init_kwargs["goal"] == "ship it"
    assert fake_orchestrator.init_kwargs["resume"] is True


def test_api_start_resume_without_state_rejects_a_goal(
    client: TestClient, fake_orchestrator: type[FakeOrchestrator]
) -> None:
    """Resume without a saved state rejects a supplied goal and starts nothing.

    Regression test for the bug where a foreign run could be started under the
    ``resume`` flag when no saved state existed.
    """
    response = client.post("/api/start", json={"goal": "new goal", "resume": True})

    assert response.status_code == 400
    body = response.json()
    assert body["started"] is False
    assert body["error"] == "no goal to resume"
    assert fake_orchestrator.instances == [], "no run may be started"


def test_api_stop_when_idle_returns_stopped_false(client: TestClient) -> None:
    """POST /api/stop with no run in progress returns 200 with stopped False."""
    response = client.post("/api/stop")

    assert response.status_code == 200
    body = response.json()
    assert body["stopped"] is False
    assert body["error"] == "no run in progress"


async def test_api_stop_cancels_running_task(client: TestClient) -> None:
    """POST /api/stop with a running task cancels it and returns stopped True."""
    # Create a real asyncio task that we can verify gets cancelled
    async def dummy_coro() -> None:
        await asyncio.sleep(10)

    task = asyncio.create_task(dummy_coro())
    server._CURRENT.update(
        {
            "running": True,
            "orchestrator": None,
            "result": None,
            "task": task,
            "error": None,
        }
    )

    try:
        response = client.post("/api/stop")

        assert response.status_code == 200
        body = response.json()
        assert body["stopped"] is True
        # Give the event loop a chance to process the cancellation
        await asyncio.sleep(0)
        assert task.cancelled() or task.done()
    finally:
        server._reset_registry()


async def test_api_stop_cancels_a_websocket_run(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """POST /api/stop cancels a run started over the websocket."""
    monkeypatch.setattr("furrow.web.server.Orchestrator", HangingOrchestrator)

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"goal": "x"})
        assert _wait_until(lambda: server._CURRENT.get("running") is True), (
            "the websocket run never started"
        )

        response = client.post("/api/stop")

        assert response.status_code == 200
        assert response.json() == {"stopped": True}
        assert server._CURRENT.get("running") is False


async def test_api_stop_does_nothing_when_task_already_done(client: TestClient) -> None:
    """POST /api/stop with an already-done task reports stopped False."""
    async def dummy_coro() -> str:
        return "done"

    task = asyncio.create_task(dummy_coro())
    await asyncio.sleep(0)  # let it complete
    server._CURRENT.update(
        {
            "running": True,
            "orchestrator": None,
            "result": None,
            "task": task,
            "error": None,
        }
    )

    try:
        response = client.post("/api/stop")

        assert response.status_code == 200
        body = response.json()
        assert body["stopped"] is False
        assert body["error"] == "no run in progress"
    finally:
        server._reset_registry()


def test_index_contains_stop_button(client: TestClient) -> None:
    """The served page includes a Stop button with id='stop'."""
    html = client.get("/").text
    assert 'id="stop"' in html


def test_index_script_renders_cycle_finished(client: TestClient) -> None:
    """The UI handles cycle_finished events instead of dumping raw JSON."""
    body = client.get("/").text
    assert "cycle_finished" in body
    assert "type === 'cycle_finished'" in body


def test_index_script_resume_sends_an_empty_goal(client: TestClient) -> None:
    """Resume must not send the goal-box text; the server resolves the saved goal.

    Regression test for the bug where the Resume button submitted the typed
    goal alongside ``resume: true``.
    """
    script = _inline_script(client)

    start = script.index("document.getElementById('resume').onclick")
    handler = script[start : script.index("};", start)]

    assert "resume: true" in handler
    assert "goal: ''" in handler
    assert "goalEl.value" not in handler


def test_index_contains_tuning_inputs(client: TestClient) -> None:
    """The page exposes max cycles and max parallel tasks as number inputs."""
    html = client.get("/").text

    assert 'id="max-cycles"' in html
    assert 'id="max-parallel-tasks"' in html
    assert 'type="number"' in html


def test_index_script_start_sends_tuning_overrides(client: TestClient) -> None:
    """Start reads both tuning inputs and sends them with the goal."""
    handler = _handler_for(_inline_script(client), "start")

    assert "readTuning()" in handler
    assert "max_cycles" in handler
    assert "max_parallel_tasks" in handler
    assert "goal: goalEl.value" in handler
    assert "resume: false" in handler


def test_index_script_resume_sends_tuning_overrides_but_not_the_goal(
    client: TestClient,
) -> None:
    """Resume sends the tuning overrides but still resolves the goal server-side."""
    handler = _handler_for(_inline_script(client), "resume")

    assert "readTuning()" in handler
    assert "max_cycles" in handler
    assert "max_parallel_tasks" in handler
    assert "resume: true" in handler
    assert "goal: ''" in handler
    assert "goalEl.value" not in handler


def test_index_script_tuning_defaults_to_null_when_empty(client: TestClient) -> None:
    """Empty tuning inputs send nulls; invalid input is rejected with a null."""
    script = _inline_script(client)

    assert "function readTuning()" in script
    assert "let maxCycles = null;" in script
    assert "let maxParallelTasks = null;" in script
    assert "parsed < 0" in script, "max cycles has no lower bound"
    assert "parsed < 1" in script, "max parallel tasks has no lower bound"


def _extract_js_function(script: str, name: str) -> str:
    """Return the source of a top-level JS function declared in ``script``.

    Brace depth and string literals are tracked so object literals and
    conditionals inside the function body do not confuse the end detection.
    """
    start = script.index(f"function {name}(")
    depth = 0
    quote: str | None = None
    index = start
    while index < len(script):
        char = script[index]
        if quote is not None:
            if char == "\\":
                index += 2
                continue
            if char == quote:
                quote = None
        elif char in ("'", '"'):
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return script[start : index + 1]
        index += 1
    raise AssertionError(f"could not extract function {name} from the inline script")


def _click_handler_payload(
    script: str, button_id: str, values: dict[str, str]
) -> tuple[dict[str, Any] | None, str]:
    """Click a Start/Resume handler in Node and capture the payload and log."""
    # The page load calls are replaced by direct clicks below. Provide a DOM
    # stub whose elements carry the test values and expose the log element so
    # the handler's output can be inspected. The boot script declares its own
    # element constants, so only `document` is provided here.
    boot = script[: script.index("loadState();\n  loadStatus();")]
    harness = (
        "let sent = null;\n"
        + "const values = "
        + json.dumps(values)
        + ";\n"
        + "const stubs = {};\n"
        + "const document = { getElementById: (id) => {\n"
        + "  if (!(id in stubs)) {\n"
        + "    stubs[id] = { value: values[id] ?? '', textContent: '', scrollTop: 0 };\n"
        + "  }\n"
        + "  return stubs[id];\n"
        + "} };\n"
        + boot
        + "\nconnect = (payload) => { sent = payload; };\n"
        + "document.getElementById('"
        + button_id
        + "').onclick();\n"
        + "console.log(JSON.stringify({ payload: sent, log: stubs['log'].textContent }));\n"
    )
    result = subprocess.run(
        ["node", "-e", harness], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    output = json.loads(result.stdout)
    payload: dict[str, Any] | None = output["payload"]
    log: str = output["log"]
    return payload, log


def test_index_contains_max_cost_input(client: TestClient) -> None:
    """The Start/Resume bar exposes a Max cost (USD) number input."""
    html = client.get("/").text

    assert 'id="max-cost-usd"' in html
    assert 'type="number"' in html
    assert 'placeholder="Max cost (USD, empty = default)"' in html


def test_index_script_read_tuning_handles_max_cost(client: TestClient) -> None:
    """readTuning() reads Max cost and maps empty to a null override."""
    script = _inline_script(client)
    tuning = _extract_js_function(script, "readTuning")

    assert "const maxCostEl = document.getElementById('max-cost-usd');" in tuning
    assert "let maxCostUsd = null;" in tuning
    assert "if (costText === '')" in tuning
    assert "maxCostUsd = null;" in tuning
    assert "Number.isFinite(parsed)" in tuning
    assert "parsed <= 0" in tuning
    assert "max_cost_usd: maxCostUsd" in tuning


def test_index_script_start_and_resume_send_max_cost(client: TestClient) -> None:
    """Both Start and Resume forward the parsed Max cost override."""
    script = _inline_script(client)

    for button_id in ("start", "resume"):
        handler = _handler_for(script, button_id)
        assert "readTuning()" in handler
        assert "max_cost_usd: tuning.max_cost_usd" in handler
        assert "max_cycles" in handler
        assert "max_parallel_tasks" in handler


def test_index_script_refuses_to_start_on_invalid_tuning(
    client: TestClient,
) -> None:
    """Invalid tuning (including a non-positive cost) logs and refuses to connect."""
    script = _inline_script(client)

    for button_id in ("start", "resume"):
        handler = _handler_for(script, button_id)
        assert "tuning === null" in handler
        assert "cost must be a number > 0" in handler
        # The invalid branch returns before connect() is reached.
        assert "return;" in handler[: handler.index("connect(")]


@pytest.mark.skipif(
    shutil.which("node") is None,
    reason="node is required to execute the inline JavaScript",
)
def test_index_read_tuning_max_cost_semantics(client: TestClient) -> None:
    """The real readTuning() maps empty Max cost to null and rejects invalid values."""
    script = _inline_script(client)
    read_tuning = _extract_js_function(script, "readTuning")

    cases: list[tuple[dict[str, str], dict[str, Any] | None]] = [
        (
            {},
            {"max_cycles": None, "max_parallel_tasks": None, "max_cost_usd": None},
        ),
        (
            {"max-cycles": "3", "max-parallel-tasks": "2", "max-cost-usd": "2.5"},
            {"max_cycles": 3, "max_parallel_tasks": 2, "max_cost_usd": 2.5},
        ),
        (
            {"max-cycles": "0", "max-parallel-tasks": "1", "max-cost-usd": "0.01"},
            {"max_cycles": 0, "max_parallel_tasks": 1, "max_cost_usd": 0.01},
        ),
        (
            {"max-cycles": "3", "max-parallel-tasks": "2", "max-cost-usd": ""},
            {"max_cycles": 3, "max_parallel_tasks": 2, "max_cost_usd": None},
        ),
        ({"max-cycles": "3", "max-parallel-tasks": "2", "max-cost-usd": "abc"}, None),
        ({"max-cycles": "3", "max-parallel-tasks": "2", "max-cost-usd": "0"}, None),
        ({"max-cycles": "3", "max-parallel-tasks": "2", "max-cost-usd": "-1"}, None),
        ({"max-cycles": "3", "max-parallel-tasks": "2", "max-cost-usd": "Infinity"}, None),
    ]

    for values, expected in cases:
        dom = "const values = " + json.dumps(values) + ";\n"
        dom += (
            "const document = { getElementById: (id) =>\n"
            "  Object.prototype.hasOwnProperty.call(values, id)\n"
            "    ? { value: values[id] }\n"
            "    : null\n"
            "};\n"
        )
        result = subprocess.run(
            [
                "node",
                "-e",
                dom + read_tuning + "\nconsole.log(JSON.stringify(readTuning()));\n",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == expected, values


@pytest.mark.skipif(
    shutil.which("node") is None,
    reason="node is required to execute the inline JavaScript",
)
def test_index_start_resume_forward_cost_and_reject_invalid(
    client: TestClient,
) -> None:
    """Clicking Start/Resume sends max_cost_usd; an invalid cost logs and sends nothing."""
    script = _inline_script(client)
    valid = {
        "goal": "build it",
        "max-cycles": "3",
        "max-parallel-tasks": "2",
        "max-cost-usd": "2.5",
    }

    payload, _ = _click_handler_payload(script, "start", valid)
    assert payload == {
        "goal": "build it",
        "resume": False,
        "max_cycles": 3,
        "max_parallel_tasks": 2,
        "max_cost_usd": 2.5,
    }

    payload, _ = _click_handler_payload(script, "resume", valid)
    assert payload == {
        "goal": "",
        "resume": True,
        "max_cycles": 3,
        "max_parallel_tasks": 2,
        "max_cost_usd": 2.5,
    }

    payload, log = _click_handler_payload(
        script, "start", {**valid, "max-cost-usd": "0"}
    )
    assert payload is None
    assert "invalid tuning" in log
    assert "cost must be a number > 0" in log
