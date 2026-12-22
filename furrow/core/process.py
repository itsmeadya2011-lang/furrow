"""Shared process management utilities.

Provides a single implementation of killing a subprocess together with its
entire process tree, used by both the worker and the tester.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal


async def kill_process_tree(
    proc: asyncio.subprocess.Process, new_session: bool = True
) -> None:
    """Kill *proc* together with every process it spawned.

    On POSIX, when *new_session* is true, the process runs in its own
    session/process group, so the whole group is killed with SIGKILL.
    Otherwise falls back to killing the direct child only. The killed child
    is reaped so it does not linger as a zombie.
    """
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
                with contextlib.suppress(asyncio.TimeoutError, ProcessLookupError):
                    await asyncio.wait_for(proc.wait(), timeout=5.0)
                return
    # Fallback: no process group available (or killing it failed).
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()
    # Reap the killed child so it does not linger as a zombie.
    with contextlib.suppress(ProcessLookupError, OSError):
        await proc.wait()
