"""Durable append-only JSONL event log for Furrow runs."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import IO

from furrow.core.events import Event, EventType
from furrow.logging import get_logger

logger = get_logger(__name__)


class EventLog:
    def __init__(
        self,
        path: Path | str,
        *,
        max_bytes: int = 5 * 1024 * 1024,
        keep_lines: int = 2000,
    ) -> None:
        self._path = Path(path)
        self._max_bytes = max_bytes
        self._keep_lines = keep_lines
        self._enabled = True
        self._last_error: str | None = None
        self._file: IO[str] | None = None

    def _open(self) -> None:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._file = open(self._path, "a", encoding="utf-8")  # noqa: SIM115
        except OSError as exc:
            self._enabled = False
            self._last_error = str(exc)
            logger.warning("Could not open event log %s: %s", self._path, exc)
            self._file = None

    @property
    def path(self) -> Path:
        return self._path

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def record(self, event: Event) -> None:
        if not self._enabled:
            return
        try:
            try:
                if self._path.exists() and self._path.stat().st_size > 0:
                    with open(self._path, "rb") as f:
                        f.seek(-1, 2)
                        last = f.read(1)
                    if last != b"\n":
                        if self._file is None:
                            self._open()
                        if self._file is not None:
                            self._file.write("\n")
                            self._file.flush()
            except OSError:
                pass
            line = json.dumps(event.to_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
            if self._file is None:
                self._open()
                if self._file is None:
                    return
            self._file.write(line)
            self._file.flush()
            try:
                size = self._path.stat().st_size
            except OSError:
                size = 0
            if size > self._max_bytes:
                self._trim()
        except Exception as exc:
            self._enabled = False
            self._last_error = str(exc)
            logger.warning("Event log write failed for %s: %s", self._path, exc)
            try:
                if self._file is not None:
                    self._file.close()
            except Exception:
                pass
            self._file = None

    def _trim(self) -> None:
        try:
            with open(self._path, encoding="utf-8") as f:
                lines = f.readlines()
            keep = lines[-self._keep_lines:] if self._keep_lines > 0 else []
            parent = self._path.parent
            fd, tmp = tempfile.mkstemp(dir=parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.writelines(keep)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self._path)
            except Exception:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
            if self._file is not None:
                with contextlib.suppress(Exception):
                    self._file.close()
            self._file = open(self._path, "a", encoding="utf-8")  # noqa: SIM115
        except Exception as exc:
            logger.warning("Event log trim failed for %s: %s", self._path, exc)
            if self._file is None:
                with contextlib.suppress(OSError):
                    self._file = open(self._path, "a", encoding="utf-8")  # noqa: SIM115

    def read(self, limit: int | None = None) -> list[Event]:
        events = []
        try:
            if not self._path.exists():
                return []
            with open(self._path, encoding="utf-8") as f:
                for raw in f:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        obj = json.loads(raw)
                    except (ValueError, RecursionError):
                        continue
                    if not isinstance(obj, dict):
                        continue
                    ev = self._parse(obj)
                    if ev is not None:
                        events.append(ev)
        except OSError:
            return []
        if limit is not None:
            if limit <= 0:
                return []
            events = events[-limit:]
        return events

    @staticmethod
    def _parse(obj: dict) -> Event | None:
        try:
            et = EventType(obj["type"])
        except (KeyError, ValueError, TypeError):
            return None
        try:
            message = obj.get("message", "")
            data = obj.get("data", {})
            if not isinstance(data, dict):
                data = {}
            timestamp = obj.get("timestamp", "")
            ev = Event(
                type=et,
                message=message,
                data=data,
                timestamp=timestamp if timestamp else "",
            )
            return ev
        except Exception:
            return None

    def count(self) -> int:
        return len(self.read())

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.flush()
                self._file.close()
            except Exception:
                pass
            self._file = None

    def __enter__(self) -> EventLog:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
