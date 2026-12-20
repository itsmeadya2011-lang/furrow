"""Tests for the shared process-tree kill helper."""

from __future__ import annotations

import os
import signal

import pytest

from furrow.core.processes import kill_process_tree


class FakeProc:
    def __init__(
        self,
        *,
        kill_error: BaseException | None = None,
        wait_error: BaseException | None = None,
    ) -> None:
        self.pid = 4242
        self.killed = False
        self.waited = False
        self.wait_calls = 0
        self.kill_error = kill_error
        self.wait_error = wait_error

    def kill(self) -> None:
        self.killed = True
        if self.kill_error is not None:
            raise self.kill_error

    async def wait(self) -> int:
        self.waited = True
        self.wait_calls += 1
        if self.wait_error is not None:
            raise self.wait_error
        return 0


def _fail_group(*args: object, **kwargs: object) -> None:
    raise AssertionError("process group should not be touched")


@pytest.mark.asyncio
async def test_kill_process_tree_fallback_kills_and_reaps(monkeypatch):
    """Without a new session the direct child is killed and reaped."""
    proc = FakeProc()
    monkeypatch.setattr(os, "getpgid", _fail_group)
    monkeypatch.setattr(os, "killpg", _fail_group)

    await kill_process_tree(proc, new_session=False)

    assert proc.killed is True
    assert proc.waited is True
    assert proc.wait_calls == 1


@pytest.mark.asyncio
async def test_kill_process_tree_fallback_tolerates_missing_process():
    """A process that is already gone is not an error."""
    proc = FakeProc(kill_error=ProcessLookupError(), wait_error=ProcessLookupError())

    await kill_process_tree(proc, new_session=False)

    assert proc.killed is True
    assert proc.waited is True


@pytest.mark.skipif(os.name != "posix", reason="process groups require POSIX")
@pytest.mark.asyncio
async def test_kill_process_tree_group_kill_signals_group_and_reaps(monkeypatch):
    """With a new session the whole process group is killed and the child reaped."""
    proc = FakeProc()
    calls: dict[str, object] = {}

    def fake_getpgid(pid: int) -> int:
        return 999

    def fake_killpg(pgid: int, sig: int) -> None:
        calls["pgid"] = pgid
        calls["sig"] = sig

    monkeypatch.setattr(os, "getpgid", fake_getpgid)
    monkeypatch.setattr(os, "killpg", fake_killpg)

    await kill_process_tree(proc, new_session=True)

    assert calls == {"pgid": 999, "sig": signal.SIGKILL}
    assert proc.waited is True
    assert proc.wait_calls == 1


@pytest.mark.skipif(os.name != "posix", reason="process groups require POSIX")
@pytest.mark.asyncio
async def test_kill_process_tree_group_kill_failure_falls_back(monkeypatch):
    """When the group cannot be signalled, the direct child is killed."""
    proc = FakeProc()

    def fake_getpgid(pid: int) -> int:
        return 999

    def fake_killpg(pgid: int, sig: int) -> None:
        raise OSError("no such process")

    monkeypatch.setattr(os, "getpgid", fake_getpgid)
    monkeypatch.setattr(os, "killpg", fake_killpg)

    await kill_process_tree(proc, new_session=True)

    assert proc.killed is True
    assert proc.waited is True