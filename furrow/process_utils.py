from __future__ import annotations

import asyncio
import contextlib
import os
import signal


async def _wait_for_exit(
    proc: asyncio.subprocess.Process,
    wait_timeout: float | None,
    suppress_all_wait: bool,
) -> None:
    if wait_timeout is not None:
        with contextlib.suppress(asyncio.TimeoutError, ProcessLookupError):
            await asyncio.wait_for(proc.wait(), timeout=wait_timeout)
        return
    if suppress_all_wait:
        with contextlib.suppress(Exception):
            await proc.wait()
    else:
        with contextlib.suppress(ProcessLookupError, OSError):
            await proc.wait()


async def kill_process_tree(
    proc: asyncio.subprocess.Process,
    *,
    new_session: bool,
    wait_timeout: float | None,
    suppress_all_wait: bool = False,
) -> None:
    """Kill *proc* and any grandchildren it spawned."""
    if new_session and os.name == "posix":
        try:
            pgid = os.getpgid(proc.pid)
        except (OSError, AttributeError):
            pgid = None
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (OSError, AttributeError):
                pass
            else:
                await _wait_for_exit(proc, wait_timeout, suppress_all_wait)
                return
    # Fallback: no process group available (or killing it failed).
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()
    await _wait_for_exit(proc, None, suppress_all_wait)
