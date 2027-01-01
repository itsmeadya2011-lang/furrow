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
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field

from furrow.config import TaskModel, Usage
from furrow.logging import get_logger

logger = get_logger(__name__)

STATE_VERSION = 1

DEFAULT_STATE_RELATIVE_PATH = Path(".furrow/state.json")


# Migration steps keyed by the version they take you *from*. Each step upgrades
# a payload from version N to version N+1 and must set data["version"] to N+1.
# Real migrations belong in this table: add one entry per STATE_VERSION bump.
# Steps are only applied to payloads whose version is below the current
# STATE_VERSION, so with STATE_VERSION == 1 no step ever runs and migrate_state
# is a pure identity on disk.  The entry below is a placeholder demonstrating the
# mechanism; it only runs when STATE_VERSION is (e.g. monkeypatched to) 2.
def _migrate_v1_to_v2(data: dict) -> dict:
    """Placeholder migration from state version 1 to 2.

    Replace with real field renames / defaults when STATE_VERSION is bumped.
    """
    data = dict(data)
    data["version"] = 2
    return data


_STATE_MIGRATIONS: dict[int, Callable[[dict], dict]] = {
    1: _migrate_v1_to_v2,
}


def _validated_migration_version(previous: int, data: object) -> int:
    """Return the version produced by a migration, rejecting stalled results.

    A migration must return a dict whose ``version`` is an int greater than the
    version it was given. A stalled or malformed result would make
    :func:`migrate_state` spin forever or leave a payload that cannot be
    loaded, so it is rejected with a clear error instead.
    """
    if not isinstance(data, dict):
        raise ValueError(
            f"state migration from version {previous} returned a non-dict "
            f"payload (got {type(data).__name__})"
        )
    version = data.get("version")
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or version <= previous
    ):
        raise ValueError(
            f"state migration from version {previous} did not advance to "
            f"{previous + 1} (got version {version!r})"
        )
    return version


def migrate_state(data: dict) -> dict:
    """Upgrade a raw persisted payload from its stored version to STATE_VERSION.

    Applies registered migration steps in ascending version order, stopping once
    the payload reaches the current STATE_VERSION (read at call time, so a
    monkeypatched constant is honored). A payload already at the current
    version is returned unchanged - with the real STATE_VERSION == 1 this is
    identity. Unknown versions (no registered step) are left as-is so load()
    keeps rejecting unknown/forward versions.

    Raises:
        ValueError: if a migration returns a non-dict or a payload whose
            version does not advance, or if migrations cycle for too long.
    """
    data = dict(data)
    version = data.get("version")
    if not isinstance(version, int):
        return data
    current = STATE_VERSION
    step = version
    steps_applied = 0
    max_steps = len(_STATE_MIGRATIONS) + 2
    while step < current:
        migration = _STATE_MIGRATIONS.get(step)
        if migration is None:
            # No registered step can take this payload forward; leave it as-is so
            # the version check in load() rejects unknown/forward versions.
            return data
        logger.info("Migrating state from version %s to %s", step, step + 1)
        data = migration(data)
        steps_applied += 1
        if steps_applied > max_steps:
            raise ValueError(
                f"state migration exceeded {max_steps} steps while upgrading "
                f"from version {version} to {current}"
            )
        step = _validated_migration_version(step, data)
    return data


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
    stopped_reason: str = ""
    # Explicit hard error, persisted alongside the stopped reason so consumers
    # (CLI status/history JSON, scripts) do not have to infer it from a
    # prefix. Older state files omit it and default to None; the CLI still
    # falls back to inspecting ``stopped_reason``.
    error: str | None = None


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
            raw_data = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            logger.warning("Ignoring corrupt state file %s: %s", self.path, exc)
            return None
        if not isinstance(raw_data, dict):
            logger.warning(
                "Ignoring state file %s: top-level JSON is not an object",
                self.path,
            )
            return None
        try:
            migrated = migrate_state(raw_data)
            state = RunState.model_validate(migrated)
        except (ValueError, TypeError, AttributeError, RecursionError) as exc:
            logger.warning("Ignoring corrupt state file %s: %s", self.path, exc)
            return None
        except Exception as exc:
            # A broken migration (or unexpected validation failure) must not
            # crash the CLI; treat the state file as corrupt instead.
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
        """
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
