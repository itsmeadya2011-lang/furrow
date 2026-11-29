"""Furrow - autonomous coding agent with an infinite parallel development loop."""

from furrow.config import Settings
from furrow.llm import LLMClient
from furrow.plugins import (
    AgentSpec,
    Plugin,
    PluginManager,
    ToolSpec,
    get_plugin_manager,
    load_plugin,
    unload_plugin,
)
from furrow.resources import (
    ResourceLimits,
    ResourceManager,
    ResourceMonitor,
    ResourceUsage,
    get_resource_manager,
    get_system_resources,
    resource_limit_context,
)

__all__ = [
    "AgentSpec",
    "LLMClient",
    "Plugin",
    "PluginManager",
    "ResourceLimits",
    "ResourceManager",
    "ResourceMonitor",
    "ResourceUsage",
    "Settings",
    "ToolSpec",
    "get_plugin_manager",
    "get_resource_manager",
    "get_system_resources",
    "load_plugin",
    "resource_limit_context",
    "unload_plugin",
]
