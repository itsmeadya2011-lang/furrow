"""Security helpers for Furrow.

This package holds the hardened command-guard subsystem, extracted from
:mod:`furrow.agents.worker` so it can be tested and evolved independently of
the worker's LLM tool-calling loop.
"""

from furrow.security.command_guard import (
    DENIED_COMMANDS,
    DENIED_PROGRAMS,
    is_command_denied,
    resolve_in_workspace,
)

__all__ = [
    "DENIED_COMMANDS",
    "DENIED_PROGRAMS",
    "is_command_denied",
    "resolve_in_workspace",
]
