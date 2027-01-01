from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path

import pytest

from furrow.config import TaskModel
from furrow.core.state import (
    STATE_VERSION,
    HistoryEntry,
    RunState,
    StateStore,
    migrate_state,
    state_path_for,
)


def _valid_v1_payload() -> dict:
    """A complete, valid state file from before the placeholder v2 migration."""
    return {
        "version": 1,
        "goal": "g",
        "original_goal": "g",
        "cycles": 0,
        "tasks": [],
        "history": [],
        "updated_at": "2026-01-01T00:00:00+00:00",
        "usage": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
    }


def _load_with_timeout(
    path: Path, timeout: float = 2.0
) -> tuple[bool, RunState | None]:
    """Run StateStore.load in a daemon thread so a regression fails fast.

    Returns (completed, result). If the load raises, the exception is re-raised
    in the calling test thread instead of being swallowed by the worker.
    """
    results: list[RunState | None] = []
    errors: list[Exception] = []

    def worker() -> None:
        try:
            results.append(StateStore(path).load())
        except Exception as exc:  # surfaced by the caller instead of swallowed
            errors.append(exc)

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        return False, None
    if errors:
        raise errors[0]
    return True, results[0]


def test_state_path_for_default_relative_path(tmp_path: Path) -> None:
    assert state_path_for(tmp_path) == tmp_path / ".furrow" / "state.json"


def test_state_path_for_custom_relative_path(tmp_path: Path) -> None:
    assert state_path_for(tmp_path, Path("custom.json")) == tmp_path / "custom.json"


def test_state_path_for_accepts_strings(tmp_path: Path) -> None:
    assert state_path_for(str(tmp_path), "custom.json") == tmp_path / "custom.json"


def test_store_starts_empty_and_saves_state(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "nested" / "dir" / "s.json")

    assert store.exists() is False
    assert store.load() is None

    store.save(RunState(goal="g"))

    assert store.exists() is True
    loaded = store.load()
    assert loaded is not None
    assert loaded.goal == "g"
    assert loaded.version == STATE_VERSION


def test_round_trip_tasks_and_history(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.json")
    task = TaskModel(
        id="t1",
        description="do the thing",
        files=["a.py", "b.py"],
        dependencies=["t0"],
        status="completed",
        result="all good",
    )
    entry = HistoryEntry(
        cycle=1,
        goal="ship it",
        plan_rationale="three steps",
        task_summaries=["t1: do the thing (completed)", "t2: do something else (pending)"],
        tests_passed=True,
        test_summary="12 passed",
    )
    state = RunState(
        goal="ship it",
        original_goal="ship it",
        cycles=1,
        tasks=[task],
        history=[entry],
    )
    store.save(state)

    loaded = store.load()
    assert loaded is not None
    assert len(loaded.tasks) == 1
    assert loaded.tasks[0] == task
    assert loaded.tasks[0].id == "t1"
    assert loaded.tasks[0].description == "do the thing"
    assert loaded.tasks[0].files == ["a.py", "b.py"]
    assert loaded.tasks[0].dependencies == ["t0"]
    assert loaded.tasks[0].status == "completed"
    assert loaded.tasks[0].result == "all good"

    assert len(loaded.history) == 1
    assert loaded.history[0] == entry
    assert loaded.history[0].cycle == 1
    assert loaded.history[0].tests_passed is True
    expected_summaries = [
        "t1: do the thing (completed)",
        "t2: do something else (pending)",
    ]
    assert loaded.history[0].task_summaries == expected_summaries


def test_save_leaves_no_stray_files(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    store = StateStore(state_dir / "s.json")

    store.save(RunState(goal="g"))

    assert sorted(p.name for p in state_dir.iterdir()) == ["s.json"]


def test_load_returns_none_for_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text("not json {{{", encoding="utf-8")
    store = StateStore(path)

    assert store.load() is None


def test_load_returns_none_for_non_utf8_file(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_bytes(b"\xff\xfe\x00")
    store = StateStore(path)

    assert store.load() is None


def test_clear_removes_file_and_is_idempotent(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.json")
    store.save(RunState(goal="g"))
    assert store.exists() is True

    store.clear()
    assert store.exists() is False

    store.clear()
    assert store.exists() is False


def test_save_updates_updated_at(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.json")
    state = RunState(goal="g")
    before = state.updated_at

    store.save(state)

    after = state.updated_at
    assert after >= before
    assert datetime.fromisoformat(after).tzinfo is not None

    loaded = store.load()
    assert loaded is not None
    assert loaded.updated_at == after
    assert datetime.fromisoformat(loaded.updated_at) >= datetime.fromisoformat(before)


def test_no_progress_and_prev_sig_roundtrip(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.json")
    state = RunState(goal="g", no_progress=4, prev_sig="abc|def")
    store.save(state)
    loaded = store.load()
    assert loaded is not None
    assert loaded.no_progress == 4
    assert loaded.prev_sig == "abc|def"


def test_legacy_state_without_new_keys_loads(tmp_path: Path) -> None:
    path = tmp_path / "legacy.json"
    legacy = {
        "version": 1,
        "goal": "g",
        "original_goal": "g",
        "cycles": 0,
        "tasks": [],
        "history": [],
        "updated_at": "2026-01-01T00:00:00+00:00",
        "usage": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")
    store = StateStore(path)
    loaded = store.load()
    assert loaded is not None
    assert loaded.no_progress == 0
    assert loaded.prev_sig == ""


def test_tests_run_round_trips_through_save_and_load(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.json")
    state = RunState(goal="g", tests_run=7)
    store.save(state)
    loaded = store.load()
    assert loaded is not None
    assert loaded.tests_run == 7


def test_legacy_state_without_tests_run_loads_with_the_default_zero(tmp_path: Path) -> None:
    path = tmp_path / "legacy.json"
    legacy = {
        "version": 1,
        "goal": "g",
        "original_goal": "g",
        "cycles": 0,
        "tasks": [],
        "history": [],
        "updated_at": "2026-01-01T00:00:00+00:00",
        "usage": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")
    store = StateStore(path)
    loaded = store.load()
    assert loaded is not None
    assert loaded.tests_run == 0


def test_stopped_reason_round_trips_and_defaults_to_empty(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.json")
    state = RunState(goal="g", stopped_reason="plan rejected: duplicate task ids: dup")
    store.save(state)
    loaded = store.load()
    assert loaded is not None
    assert loaded.stopped_reason == "plan rejected: duplicate task ids: dup"

    # A legacy state without the key loads with the default empty string.
    legacy = {
        "version": 1,
        "goal": "g",
        "original_goal": "g",
        "cycles": 0,
        "tasks": [],
        "history": [],
        "updated_at": "2026-01-01T00:00:00+00:00",
        "usage": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
    }
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = StateStore(path).load()
    assert loaded is not None
    assert loaded.stopped_reason == ""


def test_load_returns_none_for_valid_json_of_the_wrong_shape(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text("[]", encoding="utf-8")
    store = StateStore(path)

    assert store.load() is None


def test_load_deeply_nested_json_returns_none(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    # Create a deeply nested JSON array that exceeds the recursion limit so
    # model_validate_json raises (caught by load) instead of returning the wrong
    # shape.  N=5000 parses fine on Python 3.13 and only passed by accident via
    # the top-level-array shape check; N=10000 reliably triggers the path.
    deep_json = "[" * 10000 + "]" * 10000
    path.write_text(deep_json, encoding="utf-8")
    store = StateStore(path)

    assert store.load() is None


def test_save_fsyncs_the_parent_directory(tmp_path: Path, monkeypatch) -> None:
    import furrow.core.state as state_module

    real_open = state_module.os.open
    real_fsync = state_module.os.fsync
    real_close = state_module.os.close
    real_fstat = state_module.os.fstat

    opened_paths: list = []
    fsynced_fds: list = []

    def recording_open(path, flags, *args, **kwargs):
        opened_paths.append(Path(path))
        return real_open(path, flags, *args, **kwargs)

    def recording_fsync(fd):
        fsynced_fds.append(fd)
        return real_fsync(fd)

    monkeypatch.setattr(state_module.os, "open", recording_open)
    monkeypatch.setattr(state_module.os, "fsync", recording_fsync)
    monkeypatch.setattr(state_module.os, "close", real_close)
    monkeypatch.setattr(state_module.os, "fstat", real_fstat)

    store = StateStore(tmp_path / "s.json")
    store.save(RunState(goal="g"))

    # At least two fsync calls happened: the temp file and the parent directory.
    # (The fd numbers may coincide because the temp file is closed before the
    # directory is opened, so we count calls rather than distinct fds.)
    assert len(fsynced_fds) >= 2
    # The parent directory must have been opened (for fsync) during the save.
    assert tmp_path in opened_paths


def test_save_survives_directory_fsync_failure(tmp_path: Path, monkeypatch) -> None:
    import stat as stat_module

    import furrow.core.state as state_module

    real_fsync = state_module.os.fsync
    real_fstat = state_module.os.fstat

    def failing_fsync(fd):
        # Raise only for the directory fd (not a regular file), simulating a
        # filesystem that cannot fsync a directory. Durability hardening must
        # never make a save fail.
        try:
            mode = real_fstat(fd).st_mode
        except OSError:
            mode = 0
        if not stat_module.S_ISREG(mode):
            raise OSError("fsync not supported on directory")
        return real_fsync(fd)

    monkeypatch.setattr(state_module.os, "fsync", failing_fsync)

    store = StateStore(tmp_path / "s.json")
    state = RunState(goal="survives")

    # Must not raise despite the directory fsync failing.
    store.save(state)

    loaded = store.load()
    assert loaded is not None
    assert loaded.goal == "survives"



def test_load_correct_version_loads(tmp_path: Path) -> None:
    store = StateStore(tmp_path / "s.json")
    store.save(RunState(goal="g"))
    loaded = store.load()
    assert loaded is not None
    assert loaded.goal == "g"


def test_load_wrong_version_returns_none(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    data = {"version": 999, "goal": "g"}
    path.write_text(json.dumps(data), encoding="utf-8")
    store = StateStore(path)
    assert store.load() is None


def test_load_missing_version_defaults_to_state_version(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    data = {"goal": "g"}
    path.write_text(json.dumps(data), encoding="utf-8")
    store = StateStore(path)
    loaded = store.load()
    assert loaded is not None
    assert loaded.version == STATE_VERSION


def test_migrate_state_is_identity_at_current_version() -> None:
    # With the real STATE_VERSION == 1 no migration step runs, so a v1 payload
    # is returned unchanged (a copy, never mutated in place).
    data = {"version": 1, "goal": "g"}
    result = migrate_state(data)
    assert result == data
    assert data["version"] == 1


def test_load_migrates_v1_to_monkeypatched_version_2(tmp_path: Path, monkeypatch) -> None:
    import furrow.core.state as state_module

    # Simulate a future STATE_VERSION bump to 2. migrate_state reads the
    # constant at call time, so the patched value is honored and only steps
    # below it (here the registered 1 -> 2 step) are applied.
    monkeypatch.setattr(state_module, "STATE_VERSION", 2)

    path = tmp_path / "s.json"
    v1 = {
        "version": 1,
        "goal": "g",
        "original_goal": "g",
        "cycles": 0,
        "tasks": [],
        "history": [],
        "updated_at": "2026-01-01T00:00:00+00:00",
        "usage": {"input_tokens": 0, "output_tokens": 0, "calls": 0},
    }
    path.write_text(json.dumps(v1), encoding="utf-8")
    store = StateStore(path)
    loaded = store.load()
    assert loaded is not None
    assert loaded.version == 2
    assert loaded.goal == "g"


def test_migrate_state_advances_valid_migration(monkeypatch) -> None:
    import furrow.core.state as state_module

    monkeypatch.setattr(state_module, "STATE_VERSION", 2)
    data = {"version": 1, "goal": "g"}

    assert migrate_state(data) == {"version": 2, "goal": "g"}
    # The caller's payload is never mutated in place.
    assert data == {"version": 1, "goal": "g"}


def test_load_rejects_non_advancing_migration(tmp_path: Path, monkeypatch) -> None:
    import furrow.core.state as state_module

    monkeypatch.setattr(state_module, "STATE_VERSION", 2)

    def stuck_migration(data: dict) -> dict:
        # Returns the payload untouched: its version is still 1.
        return data

    monkeypatch.setitem(state_module._STATE_MIGRATIONS, 1, stuck_migration)

    path = tmp_path / "s.json"
    path.write_text(json.dumps(_valid_v1_payload()), encoding="utf-8")

    completed, loaded = _load_with_timeout(path)
    assert completed, "StateStore.load() hung on a non-advancing migration"
    assert loaded is None

    with pytest.raises(ValueError, match="did not advance"):
        state_module.migrate_state(_valid_v1_payload())


def test_load_rejects_migration_returning_non_dict(
    tmp_path: Path, monkeypatch
) -> None:
    import furrow.core.state as state_module

    monkeypatch.setattr(state_module, "STATE_VERSION", 2)

    def bad_migration(data: dict) -> object:
        return ["not", "a", "dict"]

    monkeypatch.setitem(state_module._STATE_MIGRATIONS, 1, bad_migration)

    path = tmp_path / "s.json"
    path.write_text(json.dumps(_valid_v1_payload()), encoding="utf-8")

    assert StateStore(path).load() is None
    with pytest.raises(ValueError, match="non-dict"):
        state_module.migrate_state(_valid_v1_payload())


def test_load_rejects_migration_raising_unexpected_exception(
    tmp_path: Path, monkeypatch
) -> None:
    import furrow.core.state as state_module

    monkeypatch.setattr(state_module, "STATE_VERSION", 2)

    def broken_migration(data: dict) -> dict:
        raise RuntimeError("migration bug")

    monkeypatch.setitem(state_module._STATE_MIGRATIONS, 1, broken_migration)

    path = tmp_path / "s.json"
    path.write_text(json.dumps(_valid_v1_payload()), encoding="utf-8")

    assert StateStore(path).load() is None


def test_load_unknown_future_version_returns_none(tmp_path: Path) -> None:
    # A genuinely forward/unknown version (9999 with current STATE_VERSION == 1)
    # has no migration path and must still be rejected exactly as today.
    path = tmp_path / "s.json"
    data = {"version": 9999, "goal": "g"}
    path.write_text(json.dumps(data), encoding="utf-8")
    store = StateStore(path)
    assert store.load() is None
