"""Persistent run state for Furrow.

The orchestrator keeps its goal, tasks and cycle history in RAM, but that state
is lost on a crash or restart. This module provides a small, dependency-free
persistence layer that stores the run state as JSON on disk so progress survives
restarts.

Design notes:
  * Writes are atomic: the payload is written to a temporary file in the same
    directory, flushed and fsync'ed, then moved into place with ``os.replace``.
    A partially written state file can therefore never be observed.
  * Reading is forgiving: a missing or corrupt state file yields ``None``
    instead of raising, so a run can always start fresh.
  * Async I/O is used to avoid blocking the event loop during persistence.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import aiofiles

from pydantic import BaseModel, Field, ValidationError

from furrow.config import TaskModel, Usage
from furrow.logging import get_logger

logger = get_logger(__name__)

STATE_VERSION = 1

DEFAULT_STATE_RELATIVE_PATH = Path(".furrow/state.json")

# Maximum size of state file to prevent DoS (10MB)
MAX_STATE_FILE_SIZE = 10 * 1024 * 1024


def utcnow() -> str:
    """ISO-8601 UTC timestamp string, e.g. 2026-10-20T12:30:04.395123+00:00"""
    return datetime.now(timezone.utc).isoformat()


class HistoryEntry(BaseModel):
    """Summary of a single orchestration cycle."""

    cycle: int = 0
    goal: str = ""
    plan_rationale: str = ""
    task_summaries: list[str] = Field(default_factory=list)
    tests_passed: bool | None = None
    test_summary: str = ""
    timestamp: str = Field(default_factory=utcnow)
    usage: Usage = Field(default_factory=Usage)


class RunState(BaseModel):
    """Everything worth surviving a restart."""

    version: int = STATE_VERSION
    goal: str = ""
    original_goal: str = ""
    cycles: int = 0
    tasks: list[TaskModel] = Field(default_factory=list)
    history: list[HistoryEntry] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utcnow)
    usage: Usage = Field(default_factory=Usage)
    no_progress: int = 0
    prev_sig: str = ""
    tests_run: int = 0
    last_passed: bool | None = None
    last_skipped: bool = False
    last_summary: str = ""


def state_path_for(
    workspace: str | Path, relative: str | Path = DEFAULT_STATE_RELATIVE_PATH
) -> Path:
    """Absolute-ish path of the state file for a workspace: workspace / relative."""
    return Path(workspace) / Path(relative)


def _fsync_directory(directory: Path) -> None:
    """fsync the parent directory so a rename landing in it is durable.

    On POSIX, ``os.replace`` only makes the new directory entry visible; the
    data is not durable until the directory itself is fsynced. A crash right
    after :meth:`StateStore.save` could otherwise lose the state file even
    though the temporary payload was fsynced.

    Durability hardening must never make a save fail, so any filesystem that
    cannot fsync a directory (or any ``OSError`` while opening/fsyncing it) is
    logged at warning/debug level and swallowed. On non-POSIX platforms this
    is a no-op.
    """
    if os.name != "posix":
        return
    fd = -1
    try:
        try:
            fd = os.open(directory, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        except OSError as exc:
            logger.debug("Could not open directory %s for fsync: %s", directory, exc)
            return
        try:
            os.fsync(fd)
        except OSError as exc:
            logger.warning("Could not fsync directory %s: %s", directory, exc)
    finally:
        if fd >= 0:
            os.close(fd)


class StateStore:
    """Reads and writes a :class:`RunState` JSON document."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def exists(self) -> bool:
        """True when the state file is present on disk."""
        return self.path.is_file()

    async def load(self) -> RunState | None:
        """Return the saved RunState, or None when the file is missing or corrupt.

        A corrupt file must NOT raise - log a warning via the `logging` module and
        return None so a run can always start fresh instead of crashing.
        """
        if not self.path.is_file():
            return None
        
        # Check file size to prevent DoS
        try:
            file_size = self.path.stat().st_size
            if file_size > MAX_STATE_FILE_SIZE:
                logger.warning("State file too large: %s bytes (max %s)", file_size, MAX_STATE_FILE_SIZE)
                return None
        except OSError:
            pass
        
        try:
            async with aiofiles.open(self.path, encoding="utf-8") as f:
                raw = await f.read()
        except (OSError, UnicodeError) as exc:
            logger.warning("Could not read state file %s: %s", self.path, exc)
            return None
        try:
            state = RunState.model_validate_json(raw)
        except (ValidationError, ValueError, RecursionError) as exc:
            logger.warning("Ignoring corrupt state file %s: %s", self.path, exc)
            return None
        if state.version != STATE_VERSION:
            logger.warning(
                "Ignoring state file %s: version %s != expected %s",
                self.path,
                state.version,
                STATE_VERSION,
            )
            return None
        return state

    def load_sync(self) -> RunState | None:
        """Synchronous version of load for backward compatibility."""
        if not self.path.is_file():
            return None
        try:
            file_size = self.path.stat().st_size
            if file_size > MAX_STATE_FILE_SIZE:
                logger.warning("State file too large: %s bytes (max %s)", file_size, MAX_STATE_FILE_SIZE)
                return None
        except OSError:
            pass
        
        try:
            raw = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            logger.warning("Could not read state file %s: %s", self.path, exc)
            return None
        try:
            state = RunState.model_validate_json(raw)
        except (ValidationError, ValueError, RecursionError) as exc:
            logger.warning("Ignoring corrupt state file %s: %s", self.path, exc)
            return None
        if state.version != STATE_VERSION:
            logger.warning(
                "Ignoring state file %s: version %s != expected %s",
                self.path,
                state.version,
                STATE_VERSION,
            )
            return None
        return state

    async def save(self, state: RunState) -> None:
        """Serialize state to JSON and write it ATOMICALLY.

        The payload is written to a temporary file in the same directory, then
        flushed, fsync'ed and moved into place with ``os.replace``. If anything
        fails the temporary file is removed and the error is re-raised.
        
        Uses async I/O to avoid blocking the event loop.
        """
        state.updated_at = utcnow()
        payload = json.dumps(state.model_dump(mode="json"), indent=2)

        parent = self.path.parent
        # Run mkdir in thread pool to avoid blocking
        await asyncio.to_thread(parent.mkdir, parents=True, exist_ok=True)

        tmp_name: str | None = None
        try:
            # Write to temp file using async I/O
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                delete=False,
                dir=parent,
                prefix=f"{self.path.name}.",
                suffix=".tmp",
            ) as tmp:
                tmp_name = tmp.name
            
            async with aiofiles.open(tmp_name, "w", encoding="utf-8") as f:
                await f.write(payload)
                await f.write("\n")
                await f.flush()
            
            # fsync and replace in thread pool
            await asyncio.to_thread(self._sync_and_replace, tmp_name)
            tmp_name = None
            
            # fsync directory in thread pool
            await asyncio.to_thread(_fsync_directory, self.path.parent)
        finally:
            if tmp_name is not None:
                try:
                    await asyncio.to_thread(os.unlink, tmp_name)
                except OSError:  # pragma: no cover - best effort cleanup
                    logger.warning("Could not remove temporary file %s", tmp_name)

    def _sync_and_replace(self, tmp_name: str) -> None:
        """Sync temp file and atomically replace target. Runs in thread pool."""
        # Re-open to fsync
        with open(tmp_name, "r", encoding="utf-8") as f:
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, self.path)

    def save_sync(self, state: RunState) -> None:
        """Synchronous version of save for backward compatibility."""
        state.updated_at = utcnow()
        payload = json.dumps(state.model_dump(mode="json"), indent=2)

        parent = self.path.parent
        parent.mkdir(parents=True, exist_ok=True)

        tmp_name: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                delete=False,
                dir=parent,
                prefix=f"{self.path.name}.",
                suffix=".tmp",
            ) as tmp:
                tmp_name = tmp.name
                tmp.write(payload)
                tmp.write("\n")
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_name, self.path)
            tmp_name = None
            _fsync_directory(self.path.parent)
        finally:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:  # pragma: no cover - best effort cleanup
                    logger.warning("Could not remove temporary file %s", tmp_name)

    def clear(self) -> None:
        """Delete the state file if it exists; never raise when it is already missing."""
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:  # pragma: no cover - best effort cleanup
            logger.warning("Could not remove state file %s: %s", self.path, exc)
