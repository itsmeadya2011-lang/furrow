from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from furrow.config import TaskModel
from furrow.core.state import (
    STATE_VERSION,
    HistoryEntry,
    RunState,
    StateStore,
    state_path_for,
)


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


def test_save_removes_stale_temp_files_and_preserves_other_files(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    store = StateStore(state_dir / "s.json")
    # Simulate a crash between fsync and os.replace in a previous save():
    # a leftover from NamedTemporaryFile(prefix="s.json.", suffix=".tmp").
    stale = state_dir / "s.json.abc12345.tmp"
    stale.write_text("partial payload", encoding="utf-8")
    unrelated = state_dir / "keep.txt"
    unrelated.write_text("keep me", encoding="utf-8")
    other_temp = state_dir / "other.json.abc12345.tmp"
    other_temp.write_text("not this store's temp", encoding="utf-8")
    backup = state_dir / "s.json.bak"
    backup.write_text("not a temp file", encoding="utf-8")

    store.save(RunState(goal="g"))

    assert stale.exists() is False
    assert unrelated.read_text(encoding="utf-8") == "keep me"
    assert other_temp.exists() is True
    assert backup.exists() is True
    # The real state file itself is preserved and loadable after cleanup.
    loaded = store.load()
    assert loaded is not None
    assert loaded.goal == "g"


def test_load_removes_stale_temp_files_and_preserves_state(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    store = StateStore(state_dir / "s.json")
    store.save(RunState(goal="g"))
    stale = state_dir / "s.json.deadbeef.tmp"
    stale.write_text("partial payload", encoding="utf-8")
    unrelated = state_dir / "keep.txt"
    unrelated.write_text("keep me", encoding="utf-8")

    loaded = store.load()

    assert stale.exists() is False
    assert unrelated.exists() is True
    assert store.exists() is True
    assert loaded is not None
    assert loaded.goal == "g"


def test_load_without_state_file_removes_stale_temp_files(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    store = StateStore(state_dir / "s.json")
    stale = state_dir / "s.json.abc12345.tmp"
    stale.write_text("partial payload", encoding="utf-8")

    assert store.load() is None
    assert stale.exists() is False


def test_load_with_missing_directory_returns_none_and_creates_nothing(
    tmp_path: Path,
) -> None:
    missing_dir = tmp_path / "nope"
    store = StateStore(missing_dir / "s.json")

    assert store.load() is None
    assert missing_dir.exists() is False


def test_stale_cleanup_failure_does_not_fail_save_or_load(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    store = StateStore(state_dir / "s.json")
    # A directory matching the temp pattern cannot be unlinked as a file;
    # cleanup must swallow that OSError instead of failing save/load.
    undeletable = state_dir / "s.json.abc12345.tmp"
    undeletable.mkdir()

    store.save(RunState(goal="g"))

    loaded = store.load()
    assert loaded is not None
    assert loaded.goal == "g"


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


def test_load_returns_none_for_valid_json_of_the_wrong_shape(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    path.write_text("[]", encoding="utf-8")
    store = StateStore(path)

    assert store.load() is None


def test_load_deeply_nested_json_returns_none(tmp_path: Path) -> None:
    path = tmp_path / "s.json"
    # Create a deeply nested JSON array that triggers RecursionError
    deep_json = "[" * 5000 + "]" * 5000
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
