"""Furrow - autonomous coding agent with an infinite parallel development loop."""

from __future__ import annotations

import importlib.metadata

from furrow.config import Settings
from furrow.llm import LLMClient

__all__ = ["LLMClient", "Settings"]

try:
    __version__ = importlib.metadata.version("furrow")
except Exception:  # pragma: no cover - package may not be installed via metadata
    __version__ = "0.1.0"
