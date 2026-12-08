"""Furrow - autonomous coding agent with an infinite parallel development loop."""

from importlib.metadata import version as _metadata_version

from furrow.config import Settings
from furrow.llm import LLMClient

__all__ = ["LLMClient", "Settings"]

try:  # pragma: no cover - package is always installed with its metadata
    __version__ = _metadata_version("furrow")
except Exception:  # pragma: no cover - fallback when metadata is unavailable
    __version__ = "0.1.0"
