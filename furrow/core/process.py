"""Shared process management utilities.

This module deduplicates process-termination logic that was previously
implemented separately in :mod:`furrow.agents.worker` and
:mod:`furrow.agents.tester`.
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

    On POSIX, when *new_session* is true the process was started in its own
    session/process group, so the whole group is killed with ``SIGKILL`` to
    avoid leaking orphaned children. A fallback to killing the direct child
    only is used when the process group is unavailable.

    The killed child is reaped so it does not linger as a zombie.
    Never raises.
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
