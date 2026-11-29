from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from furrow.agents.base import BaseAgent
from furrow.config import Settings
from furrow.config import settings as global_settings
from furrow.logging import get_logger

logger = get_logger(__name__)


@dataclass
class ToolSpec:
    """Specification for a custom tool."""
    
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any]], Any]  # Sync or async handler


@dataclass
class AgentSpec:
    """Specification for a custom agent."""
    
    name: str
    description: str
    agent_class: type[BaseAgent]
    config: dict[str, Any] = field(default_factory=dict)


class Plugin(ABC):
    """Base class for Furrow plugins.
    
    Plugins can extend Furrow with:
    - Custom tools for the worker agent
    - Custom agents for specialized tasks
    - Event hooks for monitoring
    """
    
    name: str = "base"
    version: str = "1.0.0"
    description: str = ""
    
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings if settings is not None else global_settings
        self._tools: dict[str, ToolSpec] = {}
        self._agents: dict[str, AgentSpec] = {}
        self._event_hooks: dict[str, list[Callable]] = {}
    
    @abstractmethod
    def initialize(self) -> None:
        """Initialize the plugin. Called when the plugin is loaded."""
        pass
    
    def register_tool(self, tool: ToolSpec) -> None:
        """Register a custom tool."""
        if tool.name in self._tools:
            logger.warning("tool_overwrite", plugin=self.name, tool=tool.name)
        self._tools[tool.name] = tool
        logger.info("tool_registered", plugin=self.name, tool=tool.name)
    
    def register_agent(self, agent: AgentSpec) -> None:
        """Register a custom agent."""
        if agent.name in self._agents:
            logger.warning("agent_overwrite", plugin=self.name, agent=agent.name)
        self._agents[agent.name] = agent
        logger.info("agent_registered", plugin=self.name, agent=agent.name)
    
    def register_event_hook(self, event_type: str, hook: Callable) -> None:
        """Register an event hook."""
        if event_type not in self._event_hooks:
            self._event_hooks[event_type] = []
        self._event_hooks[event_type].append(hook)
        logger.info("event_hook_registered", plugin=self.name, event_type=event_type)
    
    def get_tools(self) -> dict[str, ToolSpec]:
        """Get all registered tools."""
        return dict(self._tools)
    
    def get_agents(self) -> dict[str, AgentSpec]:
        """Get all registered agents."""
        return dict(self._agents)
    
    def get_event_hooks(self, event_type: str) -> list[Callable]:
        """Get event hooks for a specific event type."""
        return list(self._event_hooks.get(event_type, []))
    
    async def execute_event_hooks(self, event_type: str, *args: Any, **kwargs: Any) -> None:
        """Execute all hooks for an event type."""
        hooks = self.get_event_hooks(event_type)
        for hook in hooks:
            try:
                if asyncio.iscoroutinefunction(hook):
                    await hook(*args, **kwargs)
                else:
                    hook(*args, **kwargs)
            except Exception as exc:
                logger.error(
                    "event_hook_error",
                    plugin=self.name,
                    event_type=event_type,
                    error=str(exc),
                )


class PluginManager:
    """Manages Furrow plugins."""
    
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings if settings is not None else global_settings
        self._plugins: dict[str, Plugin] = {}
        self._tools: dict[str, ToolSpec] = {}
        self._agents: dict[str, AgentSpec] = {}
        self._event_hooks: dict[str, list[Callable]] = {}
    
    def load_plugin(self, plugin: Plugin) -> None:
        """Load and initialize a plugin."""
        if plugin.name in self._plugins:
            logger.warning("plugin_already_loaded", plugin=plugin.name)
            return
        
        plugin.initialize()
        self._plugins[plugin.name] = plugin
        
        # Register tools
        for name, tool in plugin.get_tools().items():
            if name in self._tools:
                logger.warning(
                    "tool_conflict",
                    existing_plugin=self._tools[name],
                    new_plugin=plugin.name,
                    tool=name,
                )
            self._tools[name] = tool
        
        # Register agents
        for name, agent in plugin.get_agents().items():
            if name in self._agents:
                logger.warning(
                    "agent_conflict",
                    existing_plugin=self._agents[name],
                    new_plugin=plugin.name,
                    agent=name,
                )
            self._agents[name] = agent
        
        # Register event hooks
        for event_type, hooks in plugin._event_hooks.items():
            if event_type not in self._event_hooks:
                self._event_hooks[event_type] = []
            self._event_hooks[event_type].extend(hooks)
        
        logger.info("plugin_loaded", plugin=plugin.name, version=plugin.version)
    
    def unload_plugin(self, name: str) -> bool:
        """Unload a plugin by name."""
        if name not in self._plugins:
            return False
        
        plugin = self._plugins[name]
        
        # Remove tools
        for tool_name in plugin.get_tools():
            self._tools.pop(tool_name, None)
        
        # Remove agents
        for agent_name in plugin.get_agents():
            self._agents.pop(agent_name, None)
        
        # Remove event hooks
        for event_type, hooks in plugin._event_hooks.items():
            if event_type in self._event_hooks:
                for hook in hooks:
                    if hook in self._event_hooks[event_type]:
                        self._event_hooks[event_type].remove(hook)
        
        del self._plugins[name]
        logger.info("plugin_unloaded", plugin=name)
        return True
    
    def get_plugin(self, name: str) -> Plugin | None:
        """Get a plugin by name."""
        return self._plugins.get(name)
    
    def get_all_plugins(self) -> dict[str, Plugin]:
        """Get all loaded plugins."""
        return dict(self._plugins)
    
    def get_tool(self, name: str) -> ToolSpec | None:
        """Get a tool by name."""
        return self._tools.get(name)
    
    def get_all_tools(self) -> dict[str, ToolSpec]:
        """Get all registered tools."""
        return dict(self._tools)
    
    def get_agent_spec(self, name: str) -> AgentSpec | None:
        """Get an agent spec by name."""
        return self._agents.get(name)
    
    def get_all_agent_specs(self) -> dict[str, AgentSpec]:
        """Get all registered agent specs."""
        return dict(self._agents)
    
    def get_event_hooks(self, event_type: str) -> list[Callable]:
        """Get all event hooks for an event type."""
        return list(self._event_hooks.get(event_type, []))
    
    async def execute_event_hooks(self, event_type: str, *args: Any, **kwargs: Any) -> None:
        """Execute all event hooks for an event type across all plugins."""
        for plugin in self._plugins.values():
            await plugin.execute_event_hooks(event_type, *args, **kwargs)
    
    def create_agent(self, name: str, **kwargs: Any) -> BaseAgent | None:
        """Create an agent instance from a registered agent spec."""
        spec = self.get_agent_spec(name)
        if spec is None:
            return None
        
        try:
            return spec.agent_class(**kwargs, **spec.config)
        except Exception as exc:
            logger.error("agent_creation_failed", agent=name, error=str(exc))
            return None


# Global plugin manager instance
_plugin_manager: PluginManager | None = None


def get_plugin_manager(settings: Settings | None = None) -> PluginManager:
    """Get the global plugin manager instance."""
    global _plugin_manager
    if _plugin_manager is None:
        _plugin_manager = PluginManager(settings)
    return _plugin_manager


def load_plugin(plugin: Plugin) -> None:
    """Load a plugin into the global plugin manager."""
    get_plugin_manager().load_plugin(plugin)


def unload_plugin(name: str) -> bool:
    """Unload a plugin from the global plugin manager."""
    return get_plugin_manager().unload_plugin(name)


# Example plugin for demonstration
class ExamplePlugin(Plugin):
    """Example plugin showing how to create custom tools and agents."""
    
    name = "example"
    version = "1.0.0"
    description = "Example plugin with a custom tool"
    
    def initialize(self) -> None:
        # Register a custom tool
        self.register_tool(ToolSpec(
            name="echo",
            description="Echo back the input",
            parameters={
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "Message to echo"}
                },
                "required": ["message"],
            },
            handler=lambda args: f"Echo: {args['message']}",
        ))
        
        # Register an event hook
        self.register_event_hook("cycle_started", self._on_cycle_started)
    
    async def _on_cycle_started(self, cycle: int, **kwargs: Any) -> None:
        logger.info("example_plugin_cycle_started", cycle=cycle)


# Auto-load example plugin when module is imported
# load_plugin(ExamplePlugin())