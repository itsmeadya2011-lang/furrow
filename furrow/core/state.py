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
  * Schema versions are handled explicitly (see ``_migrate_state_dict``):
    older payloads are migrated stepwise to ``STATE_VERSION`` before
    validation, while payloads from a newer version are refused.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from furrow.config import TaskModel, Usage
from furrow.logging import get_logger

logger = get_logger(__name__)

STATE_VERSION = 1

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


# ---------------------------------------------------------------------------
# State schema versioning
# ---------------------------------------------------------------------------
#
# ``STATE_VERSION`` has been 1 since this module was introduced, so there is
# no shipped pre-1 schema with different field names/shapes to convert.
# Fields added while the version stayed at 1 (e.g. ``usage``, ``no_progress``,
# ``prev_sig``, ``tests_run`` and the ``last_*`` fields) all carry pydantic
# defaults, so older v1 payloads missing them already validate. The 0 -> 1
# step below therefore only stamps the version: it exists so that
# pre-versioning payloads (``version`` missing) and explicit ``version: 0``
# payloads are migrated explicitly instead of relying on the ``version``
# field default / a version-mismatch rejection in ``load()``.
#
# When ``STATE_VERSION`` is bumped, add a ``_migrate_vN_to_vN+1`` step and
# register it in ``_STATE_MIGRATIONS`` keyed by its from-version. Each step
# receives the raw payload dict for exactly one version and must return the
# payload stamped with ``version == from_version + 1``; steps must not
# rewrite earlier steps. ``_migrate_state_dict`` chains them in order.


def _migrate_v0_to_v1(data: dict[str, Any]) -> dict[str, Any]:
    """Migrate a pre-versioning (v0) payload to v1 by stamping the version.

    No field conversion is needed (see the note above): fields that did not
    exist in the earliest payloads are filled from :class:`RunState`
    defaults during validation in ``load()``.
    """
    migrated = dict(data)
    migrated["version"] = 1
    return migrated


_STATE_MIGRATIONS: dict[int, Callable[[dict[str, Any]], dict[str, Any]]] = {
    0: _migrate_v0_to_v1,
}


def _migrate_state_dict(data: dict[str, Any], path: Path) -> dict[str, Any] | None:
    """Migrate a raw state payload to ``STATE_VERSION``, or refuse it.

    Returns the migrated payload dict, ready for ``RunState`` validation.
    Returns ``None`` (with a warning logged) when the payload must not be
    loaded: a non-integer or negative version, a version newer than
    ``STATE_VERSION``, or an older version with no registered migration
    step. A missing ``version`` field is treated as version 0
    (pre-versioning) and migrated like an explicit ``version: 0``.
    """
    if "version" not in data:
        logger.info(
            "State file %s has no version field; treating it as version 0 "
            "and migrating it to version %s",
            path,
            STATE_VERSION,
        )
        version: Any = 0
    else:
        version = data["version"]

    if isinstance(version, bool) or not isinstance(version, int):
        logger.warning(
            "Ignoring state file %s: version %r is not an integer",
            path,
            version,
        )
        return None
    if version > STATE_VERSION:
        logger.warning(
            "Ignoring state file %s: version %s is newer than the supported "
            "version %s; refusing to load state written by a newer Furrow",
            path,
            version,
            STATE_VERSION,
        )
        return None
    if version < 0:
        logger.warning(
            "Ignoring state file %s: version %s is negative and invalid",
            path,
            version,
        )
        return None

    while version < STATE_VERSION:
        migration = _STATE_MIGRATIONS.get(version)
        if migration is None:
            logger.warning(
                "Ignoring state file %s: no migration path from version %s "
                "to %s",
                path,
                version,
                STATE_VERSION,
            )
            return None
        data = migration(data)
        next_version = data.get("version")
        if (
            isinstance(next_version, bool)
            or not isinstance(next_version, int)
            or next_version != version + 1
        ):
            logger.warning(
                "Ignoring state file %s: migration from version %s produced "
                "version %r instead of %s",
                path,
                version,
                next_version,
                version + 1,
            )
            return None
        logger.info(
            "Migrated state file %s from version %s to %s",
            path,
            version,
            next_version,
        )
        version = next_version
    return data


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

        Version handling is explicit and happens on the raw payload, before
        pydantic validation (see ``_migrate_state_dict``): a missing
        ``version`` field or ``version: 0`` is migrated stepwise to
        ``STATE_VERSION``; ``version == STATE_VERSION`` loads as-is; a newer,
        non-integer or negative version (or an older version with no
        migration path) is logged and refused with ``None``.
        """
        if not self.path.is_file():
            return None
        try:
            raw = self.path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            logger.warning("Could not read state file %s: %s", self.path, exc)
            return None
        try:
            data = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            logger.warning("Ignoring corrupt state file %s: %s", self.path, exc)
            return None
        if not isinstance(data, dict):
            logger.warning(
                "Ignoring corrupt state file %s: expected a JSON object, got %s",
                self.path,
                type(data).__name__,
            )
            return None
        migrated = _migrate_state_dict(data, self.path)
        if migrated is None:
            return None
        try:
            state = RunState.model_validate(migrated)
        except (ValidationError, ValueError, RecursionError) as exc:
            logger.warning("Ignoring corrupt state file %s: %s", self.path, exc)
            return None
        # Defensive: migration stamps STATE_VERSION, but keep the explicit
        # version guard so a future migration bug cannot load a wrong-version
        # payload by silently passing validation.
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
