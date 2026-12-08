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
  * History pruning: keeps only the last N cycles to prevent unbounded growth.
  * State backup: creates backup files before overwriting.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from furrow.config import TaskModel, Usage
from furrow.logging import get_logger

logger = get_logger(__name__)

STATE_VERSION = 1
MAX_HISTORY_ENTRIES = 100  # Maximum number of history entries to keep
MAX_BACKUP_FILES = 5  # Maximum number of backup files to keep

DEFAULT_STATE_RELATIVE_PATH = Path(".furrow/state.json")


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
    # Enhanced no-progress tracking
    cycles_without_task_completion: int = 0
    cycles_without_file_changes: int = 0
    prev_files_changed: list[str] = Field(default_factory=list)
    prev_test_summary: str = ""

    def prune_history(self, max_entries: int = MAX_HISTORY_ENTRIES) -> None:
        """Prune history to keep only the most recent entries."""
        if len(self.history) > max_entries:
            self.history = self.history[-max_entries:]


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

    def load(self) -> RunState | None:
        """Return the saved RunState, or None when the file is missing or corrupt.

        A corrupt file must NOT raise - log a warning via the `logging` module and
        return None so a run can start fresh instead of crashing.
        """
        if not self.path.is_file():
            return None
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

    def save(self, state: RunState) -> None:
        """Serialize state to JSON and write it ATOMICALLY.

        The payload is written to a temporary file in the same directory, then
        flushed, fsync'ed and moved into place with ``os.replace``. If anything
        fails the temporary file is removed and the error is re-raised.
        
        Also creates a backup of the previous state and prunes history.
        """
        state.updated_at = utcnow()
        # Prune history to prevent unbounded growth
        state.prune_history()
        payload = json.dumps(state.model_dump(mode="json"), indent=2)

        parent = self.path.parent
        parent.mkdir(parents=True, exist_ok=True)

        # Create backup of existing state file
        if self.path.exists():
            self._rotate_backups()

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

    def _rotate_backups(self) -> None:
        """Rotate backup files, keeping only the most recent ones."""
        try:
            # Create timestamped backup
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            backup_name = f"{self.path.name}.{timestamp}.bak"
            backup_path = self.path.parent / backup_name
            shutil.copy2(self.path, backup_path)
            
            # Clean up old backups
            backups = sorted(
                self.path.parent.glob(f"{self.path.name}.*.bak"),
                key=lambda p: p.stat().st_mtime,
                reverse=True
            )
            for old_backup in backups[MAX_BACKUP_FILES:]:
                try:
                    old_backup.unlink()
                except OSError:
                    pass
        except Exception as exc:
            logger.debug("Failed to rotate backups: %s", exc)

    def load_with_fallback(self) -> RunState | None:
        """Load state, falling back to backups if main file is corrupt."""
        state = self.load()
        if state is not None:
            return state
        
        # Try to load from backups
        backups = sorted(
            self.path.parent.glob(f"{self.path.name}.*.bak"),
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )
        for backup in backups:
            try:
                raw = backup.read_text(encoding="utf-8")
                state = RunState.model_validate_json(raw)
                if state.version == STATE_VERSION:
                    logger.info("Recovered state from backup: %s", backup)
                    return state
            except (ValidationError, ValueError, RecursionError, OSError, UnicodeError):
                continue
        return None

    def clear(self) -> None:
        """Delete the state file if it exists; never raise when it is already missing."""
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:  # pragma: no cover - best effort cleanup
            logger.warning("Could not remove state file %s: %s", self.path, exc)
