"""Optional tools that extend the worker's built-in tool set.

The worker already has six built-in tools: ``read_file``, ``write_file``,
``list_files``, ``search``, ``delete_file`` and ``run_command``. A plugin adds
further tools without forking the agent, for example a tool that queries an
internal API or runs a project-specific linter.

A plugin is a :class:`ToolPlugin`: a name, a description, a JSON-schema-style
``parameters`` object and a callable handler. The handler receives the
arguments the model supplied and the workspace directory and returns a string
that is sent back to the model as the tool result. It may be synchronous or
asynchronous.

Loading
------
``load_plugins`` accepts a sequence of specs::

    "mypackage.plugins:TOOLS"     # dotted module + attribute holding one plugin
                                 # or a list/tuple of plugins
    "mypackage.plugins"           # same, reading the ``PLUGINS`` attribute
    "/path/to/plugin.py"          # file; reads its ``PLUGINS`` (or ``TOOLS``)
                                 # attribute

An entry may be a :class:`ToolPlugin`, a mapping with ``name``,
``description``, ``parameters`` and a callable ``handler`` (or ``run``), or any
object exposing those attributes (with ``handler``/``run``). Duplicate tool
names are rejected, including names that collide with a built-in tool.

Plugins are trusted code: they execute inside the Furrow process with the
user's privileges, outside the shell-command sandbox. Only load plugins you
wrote or otherwise trust.
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.util
import inspect
import sys
from collections.abc import Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from furrow.agents.prompts import WORKER_TOOLS

Handler = Callable[[dict[str, Any], Path], str | Awaitable[str]]


@dataclass(frozen=True)
class ToolPlugin:
    """A tool added to the worker's tool set.

    ``handler`` is called as ``handler(arguments, workspace)`` and may return a
    string or an awaitable of one. Non-string return values are stringified.
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Handler

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("plugin name must be a non-empty string")
        if not isinstance(self.description, str):
            raise ValueError("plugin description must be a string")
        if not isinstance(self.parameters, dict):
            raise ValueError("plugin parameters must be a JSON-schema object (dict)")
        if not callable(self.handler):
            raise ValueError("plugin handler must be callable")

    async def run(self, arguments: dict[str, Any], workspace: Path) -> str:
        """Invoke the handler, awaiting it when it is a coroutine function."""
        result = self.handler(arguments, workspace)
        if inspect.isawaitable(result):
            result = await result
        return result if isinstance(result, str) else str(result)


# Names of the six built-in worker tools. A plugin must not reuse one: the
# collision would silently swap the built-in handler for the plugin's, so it
# is rejected while loading instead of failing later on the first task.
_BUILTIN_TOOL_NAMES = frozenset(tool["name"] for tool in WORKER_TOOLS)


def tool_schema(plugin: ToolPlugin) -> dict[str, Any]:
    """Return the provider-facing tool schema for *plugin*."""
    return {
        "name": plugin.name,
        "description": plugin.description,
        "parameters": plugin.parameters,
    }


def build_worker_tools(plugins: Sequence[ToolPlugin] = ()) -> list[dict[str, Any]]:
    """Return the built-in tools followed by the plugin tool schemas.

    Raises :class:`ValueError` when a plugin reuses a built-in or another
    plugin's tool name, so the model can never dispatch to the wrong handler.
    """
    tools = list(WORKER_TOOLS)
    seen = {tool["name"] for tool in tools}
    for plugin in plugins:
        if plugin.name in seen:
            raise ValueError(
                f"duplicate plugin tool name {plugin.name!r} collides with an existing tool"
            )
        seen.add(plugin.name)
        tools.append(tool_schema(plugin))
    return tools


def _load_file_module(path: Path) -> Any:
    """Execute *path* as a throwaway module and return it."""
    resolved = path.resolve()
    module_name = f"_furrow_plugin_{abs(hash(str(resolved)))}"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ValueError(f"could not load plugin file {resolved}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    # Let the plugin import sibling modules from its own directory.
    sys.path.insert(0, str(resolved.parent))
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(module_name, None)
        raise
    finally:
        with contextlib.suppress(ValueError):
            sys.path.remove(str(resolved.parent))
    return module


def _entries(value: Any) -> list[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _coerce_plugin(entry: Any, source: str) -> ToolPlugin:
    if isinstance(entry, ToolPlugin):
        return entry
    if isinstance(entry, dict):
        missing = [key for key in ("name", "description", "parameters") if key not in entry]
        if missing:
            raise ValueError(
                f"{source}: plugin entry is missing {', '.join(missing)!r} key(s)"
            )
        handler = entry.get("handler") or entry.get("run")
        if not callable(handler):
            raise ValueError(
                f"{source}: plugin {entry['name']!r} needs a callable 'handler' or 'run'"
            )
        parameters = entry["parameters"]
        if not isinstance(parameters, dict):
            raise ValueError(
                f"{source}: plugin {entry['name']!r} parameters must be a dict"
            )
        return ToolPlugin(
            name=str(entry["name"]),
            description=str(entry["description"]),
            parameters=dict(parameters),
            handler=handler,
        )
    name = getattr(entry, "name", None)
    description = getattr(entry, "description", None)
    parameters = getattr(entry, "parameters", None)
    handler = getattr(entry, "handler", None) or getattr(entry, "run", None)
    if not (
        isinstance(name, str)
        and isinstance(description, str)
        and isinstance(parameters, dict)
        and callable(handler)
    ):
        raise ValueError(
            f"{source}: plugin object must expose name, description, parameters and "
            "a callable handler/run"
        )
    return ToolPlugin(
        name=name,
        description=description,
        parameters=dict(parameters),
        handler=handler,
    )


def _resolve_spec(spec: str) -> tuple[Any, str, str]:
    """Resolve *spec* to ``(module, attribute, original_spec)``."""
    if ":" in spec:
        module_name, _, attribute = spec.rpartition(":")
        if not module_name:
            raise ValueError(
                f"invalid plugin spec {spec!r}: expected 'module:attribute' "
                "or a path to a Python file"
            )
        candidate = Path(module_name)
        if candidate.suffix == ".py" and candidate.is_file():
            return _load_file_module(candidate), attribute or "PLUGINS", spec
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise ValueError(
                f"could not import plugin module {module_name!r} from {spec!r}: {exc}"
            ) from exc
        return module, attribute or "PLUGINS", spec

    candidate = Path(spec)
    if candidate.suffix == ".py" and candidate.is_file():
        return _load_file_module(candidate), "PLUGINS", spec
    try:
        module = importlib.import_module(spec)
    except ImportError as exc:
        if candidate.suffix == ".py":
            raise ValueError(f"plugin file not found: {spec!r}") from exc
        raise ValueError(
            f"could not import plugin module {spec!r}: {exc}"
        ) from exc
    return module, "PLUGINS", spec


def load_plugins(specs: Iterable[str]) -> list[ToolPlugin]:
    """Load every plugin named by *specs*.

    ``spec`` is either ``module:attribute`` (import *module* and read
    *attribute*), a dotted module name (reading its ``PLUGINS`` attribute), or
    a path to a ``.py`` file (also reading ``PLUGINS``). The attribute value
    may be a single plugin or a list/tuple of plugins.

    Raises :class:`ValueError` with a descriptive message when a spec cannot be
    loaded, an entry is malformed, two plugins share a tool name, or a plugin
    reuses a built-in tool name (checked here so a bad plugin fails at load
    time rather than when the first task runs).
    """
    plugins: list[ToolPlugin] = []
    seen: set[str] = set()
    for raw_spec in specs:
        spec = raw_spec.strip()
        if not spec:
            continue
        module, attribute, original = _resolve_spec(spec)
        if not hasattr(module, attribute):
            # A module that only defines ``TOOLS`` is accepted when the spec
            # did not name an attribute explicitly.
            if attribute == "PLUGINS" and hasattr(module, "TOOLS"):
                attribute = "TOOLS"
            else:
                raise ValueError(
                    f"plugin spec {original!r}: module {module.__name__!r} has no "
                    f"attribute {attribute!r}"
                )
        for entry in _entries(getattr(module, attribute)):
            plugin = _coerce_plugin(entry, original)
            if plugin.name in seen:
                raise ValueError(f"duplicate plugin tool name {plugin.name!r}")
            if plugin.name in _BUILTIN_TOOL_NAMES:
                raise ValueError(
                    f"plugin tool name {plugin.name!r} collides with a built-in tool"
                )
            seen.add(plugin.name)
            plugins.append(plugin)
    return plugins