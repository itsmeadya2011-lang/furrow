"""Tests for the optional worker-tool plugin system."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, ClassVar

import pytest
from click.testing import CliRunner

from furrow.agents.prompts import WORKER_TOOLS
from furrow.agents.worker import WorkerAgent
from furrow.cli.main import main
from furrow.config import Plan, Settings, TaskModel, WorkerResult
from furrow.core.orchestrator import Orchestrator
from furrow.llm import LLMResponse, ToolCall
from furrow.plugins import ToolPlugin, build_worker_tools, load_plugins, tool_schema


class FakeLLMClient:
    def __init__(self, responses: list[LLMResponse]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system: str = "",
        model: str | None = None,
    ) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools, "system": system, "model": model})
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def complete(self, prompt: str, system: str = "", model: str | None = None) -> str:
        return ""

    async def read_file(self, path: str | Path) -> str:
        return Path(path).read_text()

    async def write_file(self, path: str | Path, content: str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)

    def list_files(self, directory: str | Path) -> list[str]:
        return [str(p) for p in Path(directory).rglob("*") if p.is_file()]


def make_plugin(
    name: str = "greet",
    *,
    async_handler: bool = False,
    result: Any = "hello",
    error: BaseException | None = None,
) -> tuple[ToolPlugin, list[tuple[dict[str, Any], Path]]]:
    calls: list[tuple[dict[str, Any], Path]] = []

    def sync_handler(arguments: dict[str, Any], workspace: Path) -> Any:
        calls.append((arguments, workspace))
        if error is not None:
            raise error
        return result

    if async_handler:
        async def handler(arguments: dict[str, Any], workspace: Path) -> Any:
            calls.append((arguments, workspace))
            if error is not None:
                raise error
            await asyncio.sleep(0)
            return result

        handler_fn = handler
    else:
        handler_fn = sync_handler

    plugin = ToolPlugin(
        name=name,
        description=f"{name} test tool",
        parameters={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        },
        handler=handler_fn,  # type: ignore[arg-type]
    )
    return plugin, calls


def test_tool_schema_and_build_worker_tools_includes_plugins() -> None:
    plugin, _ = make_plugin()
    builtin_names = {tool["name"] for tool in build_worker_tools()}
    tools = build_worker_tools([plugin])
    assert tools[:6] == build_worker_tools()[:6]
    assert tools[-1]["name"] == "greet"
    assert tools[-1]["description"] == plugin.description
    assert tools[-1]["parameters"] == plugin.parameters
    assert "greet" not in builtin_names


def test_plugin_name_colliding_with_builtin_is_rejected() -> None:
    plugin, _ = make_plugin(name="read_file")
    with pytest.raises(ValueError, match="collides"):
        build_worker_tools([plugin])


@pytest.mark.parametrize(
    "builtin_name",
    [tool["name"] for tool in WORKER_TOOLS],
    ids=[tool["name"] for tool in WORKER_TOOLS],
)
def test_load_plugins_rejects_builtin_collision(tmp_path: Path, builtin_name: str) -> None:
    plugin_file = tmp_path / "builtin_collision_plugin.py"
    plugin_file.write_text(
        f"""
from furrow.plugins import ToolPlugin

def handler(arguments, workspace):
    return "must not load"

PLUGINS = [
    ToolPlugin(
        name={builtin_name!r},
        description="Collides with a built-in tool.",
        parameters={{"type": "object", "properties": {{}}}},
        handler=handler,
    ),
]
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="built-in") as excinfo:
        load_plugins([str(plugin_file)])
    assert "collides" in str(excinfo.value)


def test_load_plugins_rejects_builtin_collision_from_dict_entry(
    tmp_path: Path,
) -> None:
    plugin_file = tmp_path / "builtin_dict_collision_plugin.py"
    plugin_file.write_text(
        """
PLUGINS = [
    {
        "name": "search",
        "description": "Collides with a built-in tool.",
        "parameters": {"type": "object", "properties": {}},
        "handler": lambda arguments, workspace: "must not load",
    }
]
""",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="built-in") as excinfo:
        load_plugins([str(plugin_file)])
    assert "collides" in str(excinfo.value)


def test_duplicate_plugin_names_are_rejected() -> None:
    first, _ = make_plugin(name="same")
    second, _ = make_plugin(name="same")
    with pytest.raises(ValueError, match="duplicate"):
        build_worker_tools([first, second])


def test_tool_schema_shape() -> None:
    plugin, _ = make_plugin()
    assert tool_schema(plugin) == {
        "name": "greet",
        "description": plugin.description,
        "parameters": plugin.parameters,
    }


def test_plugin_run_awaits_async_handler_and_stringifies_result() -> None:
    plugin, calls = make_plugin(async_handler=True, result=42)
    result = asyncio.run(plugin.run({"name": "ada"}, Path("/tmp/ws")))
    assert result == "42"
    assert calls == [({"name": "ada"}, Path("/tmp/ws"))]


def test_plugin_run_sync_handler() -> None:
    plugin, calls = make_plugin(result="hi")
    assert asyncio.run(plugin.run({"name": "bob"}, Path("/tmp/ws"))) == "hi"
    assert calls and calls[0][0] == {"name": "bob"}


def test_load_plugins_from_file(tmp_path: Path) -> None:
    plugin_file = tmp_path / "my_plugin.py"
    plugin_file.write_text(
        """
from furrow.plugins import ToolPlugin

def handler(arguments, workspace):
    return f"double:{int(arguments['value']) * 2}:{workspace.name}"

PLUGINS = [
    ToolPlugin(
        name="double",
        description="Double a number.",
        parameters={
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
        },
        handler=handler,
    ),
]
""",
        encoding="utf-8",
    )

    plugins = load_plugins([str(plugin_file)])
    assert len(plugins) == 1
    assert plugins[0].name == "double"
    assert asyncio.run(plugins[0].run({"value": 21}, tmp_path)) == f"double:42:{tmp_path.name}"


def test_load_plugins_from_file_tools_alias(tmp_path: Path) -> None:
    plugin_file = tmp_path / "alias_plugin.py"
    plugin_file.write_text(
        """
from furrow.plugins import ToolPlugin

TOOLS = [
    ToolPlugin(
        name="ping",
        description="Ping.",
        parameters={"type": "object", "properties": {}},
        handler=lambda arguments, workspace: "pong",
    )
]
""",
        encoding="utf-8",
    )
    assert [plugin.name for plugin in load_plugins([str(plugin_file)])] == ["ping"]


def test_load_plugins_from_dotted_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "furrow_test_plugin_mod.py").write_text(
        """
from furrow.plugins import ToolPlugin

PLUGINS = [
    ToolPlugin(
        name="dotted",
        description="Dotted.",
        parameters={"type": "object", "properties": {}},
        handler=lambda arguments, workspace: "dotted-ok",
    )
]
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    plugins = load_plugins(["furrow_test_plugin_mod"])
    assert [plugin.name for plugin in plugins] == ["dotted"]
    assert asyncio.run(plugins[0].run({}, tmp_path)) == "dotted-ok"


def test_load_plugins_supports_module_attribute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "furrow_test_plugin_mod2.py").write_text(
        """
from furrow.plugins import ToolPlugin

EXPORTS = [
    ToolPlugin(
        name="attr",
        description="Attr.",
        parameters={"type": "object", "properties": {}},
        handler=lambda arguments, workspace: "attr-ok",
    )
]
""",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    assert [p.name for p in load_plugins(["furrow_test_plugin_mod2:EXPORTS"])] == ["attr"]


def test_load_plugins_rejects_missing_attribute(tmp_path: Path) -> None:
    plugin_file = tmp_path / "empty_plugin.py"
    plugin_file.write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="has no attribute"):
        load_plugins([str(plugin_file)])


def test_load_plugins_rejects_malformed_entry(tmp_path: Path) -> None:
    plugin_file = tmp_path / "bad_plugin.py"
    plugin_file.write_text(
        "PLUGINS = [{'name': 'x', 'description': 'd', 'parameters': {}}]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="handler"):
        load_plugins([str(plugin_file)])


def test_load_plugins_rejects_non_string_dict_name(tmp_path: Path) -> None:
    plugin_file = tmp_path / "non_string_name_plugin.py"
    plugin_file.write_text(
        """
PLUGINS = [
    {
        "name": 42,
        "description": "Bad name.",
        "parameters": {"type": "object", "properties": {}},
        "handler": lambda arguments, workspace: "nope",
    }
]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="name must be a string"):
        load_plugins([str(plugin_file)])


def test_load_plugins_rejects_duplicate_names(tmp_path: Path) -> None:
    plugin_file = tmp_path / "dup_plugin.py"
    plugin_file.write_text(
        """
from furrow.plugins import ToolPlugin

def handler(arguments, workspace):
    return "ok"

PLUGINS = [
    ToolPlugin(name="dup", description="d", parameters={"type": "object"}, handler=handler),
    ToolPlugin(name="dup", description="d2", parameters={"type": "object"}, handler=handler),
]
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate"):
        load_plugins([str(plugin_file)])


def test_worker_executes_plugin_tool(tmp_path: Path) -> None:
    plugin, calls = make_plugin()
    client = FakeLLMClient(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="t1", name="greet", arguments={"name": "ada"})]
            ),
            LLMResponse(text="done"),
        ]
    )
    settings = Settings(workspace=tmp_path, max_worker_iterations=5)
    agent = WorkerAgent(
        task=TaskModel(id="1", description="greet"),
        client=client,
        settings=settings,
        workspace=tmp_path,
        plugins=[plugin],
    )
    result = asyncio.run(agent.run())
    assert result.success is True
    assert "greet" in [tool["name"] for tool in client.calls[0]["tools"]]
    assert calls == [({"name": "ada"}, tmp_path)]
    assert "hello" in client.calls[1]["messages"][-1]["content"][0]["content"]


def test_worker_stringifies_non_string_plugin_result(tmp_path: Path) -> None:
    plugin, _ = make_plugin(result=123)
    client = FakeLLMClient(
        [
            LLMResponse(tool_calls=[ToolCall(id="t1", name="greet", arguments={"name": "a"})]),
            LLMResponse(text="done"),
        ]
    )
    agent = WorkerAgent(
        task=TaskModel(id="1", description="greet"),
        client=client,
        settings=Settings(workspace=tmp_path, max_worker_iterations=5),
        workspace=tmp_path,
        plugins=[plugin],
    )
    result = asyncio.run(agent.run())
    assert result.success is True
    assert "123" in str(client.calls[1]["messages"][-1]["content"][0]["content"])


def test_plugin_error_is_returned_and_worker_recovers(tmp_path: Path) -> None:
    plugin, _ = make_plugin(error=RuntimeError("boom"))
    client = FakeLLMClient(
        [
            LLMResponse(tool_calls=[ToolCall(id="t1", name="greet", arguments={"name": "a"})]),
            LLMResponse(text="recovered"),
        ]
    )
    agent = WorkerAgent(
        task=TaskModel(id="1", description="greet"),
        client=client,
        settings=Settings(workspace=tmp_path, max_worker_iterations=5),
        workspace=tmp_path,
        plugins=[plugin],
    )
    result = asyncio.run(agent.run())
    assert result.success is True
    tool_result = client.calls[1]["messages"][-1]["content"][0]["content"]
    assert "plugin 'greet' failed" in tool_result
    assert "boom" in tool_result


class FakeOrchestrator:
    init_kwargs: ClassVar[dict[str, Any]] = {}

    def __init__(self, **kwargs: Any) -> None:
        FakeOrchestrator.init_kwargs = kwargs
        self.client = None

    async def run(self) -> Any:
        from furrow.config import RunResult

        return RunResult(passed=True, cycles=1, tasks_completed=0, summary="ok")


@pytest.mark.parametrize("command", ["start", "resume"])
def test_cli_passes_plugins_to_orchestrator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    plugin_file = tmp_path / "cli_plugin.py"
    plugin_file.write_text(
        """
from furrow.plugins import ToolPlugin

PLUGINS = [
    ToolPlugin(
        name="cli_tool",
        description="CLI plugin.",
        parameters={"type": "object", "properties": {}},
        handler=lambda arguments, workspace: "ok",
    )
]
""",
        encoding="utf-8",
    )
    monkeypatch.setattr("furrow.cli.main.Orchestrator", FakeOrchestrator)
    if command == "resume":
        from furrow.core.state import RunState, StateStore

        StateStore(tmp_path / ".furrow" / "state.json").save(
            RunState(goal="do a thing", original_goal="do a thing")
        )
    runner = CliRunner()
    args = [command, "--workspace", str(tmp_path), "--plugin", str(plugin_file)]
    if command == "start":
        args.insert(1, "do a thing")
    result = runner.invoke(main, args)
    assert result.exit_code == 0, result.output
    assert [plugin.name for plugin in FakeOrchestrator.init_kwargs["plugins"]] == ["cli_tool"]


def test_cli_rejects_invalid_plugin(tmp_path: Path) -> None:
    plugin_file = tmp_path / "bad.py"
    plugin_file.write_text(
        "PLUGINS = [{'name': 'x', 'description': 'd', 'parameters': {}}]\n",
        encoding="utf-8",
    )
    result = CliRunner().invoke(
        main, ["start", "goal", "--workspace", str(tmp_path), "--plugin", str(plugin_file)]
    )
    assert result.exit_code == 1
    assert "Invalid plugin" in result.output
    assert "handler" in result.output


@pytest.mark.asyncio
async def test_orchestrator_passes_plugins_to_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, Any] = {}

    class FakeWorker:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

        async def run(self) -> WorkerResult:
            return WorkerResult(summary="ok", success=True)

    monkeypatch.setattr("furrow.core.orchestrator.WorkerAgent", FakeWorker)
    plugin, _ = make_plugin()
    orchestrator = Orchestrator(
        goal="g",
        settings=Settings(workspace=tmp_path),
        plugins=[plugin],
    )
    await orchestrator._execute(Plan(tasks=[TaskModel(id="1", description="d")], rationale="r"))
    assert captured["plugins"] == (plugin,)