"""Shared process management utilities.

The worker and the tester both spawn external commands and need to kill the
entire process tree (children and grandchildren) when a command times out or a
run is cancelled.  This logic lived in two places (:class:`furrow.agents.worker.WorkerAgent`
and :class:`furrow.agents.tester.TesterAgent`) and is now centralized here.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal


async def kill_process_tree(
    proc: asyncio.subprocess.Process,
    *,
    new_session: bool = False,
) -> None:
    """Kill *proc* together with every process it spawned.

    On POSIX, when the process was started with ``start_new_session=True`` it is
    the leader of its own process group, so ``killpg`` delivers the signal to
    the whole tree.  When that is not available (or the process group can no
    longer be signalled) the direct child is killed as a fallback.  The child is
    always reaped so it does not linger as a zombie.

    The function never raises: every failure is logged-suppressed so a timeout
    or cancellation path cannot mask the original reason the process was being
    stopped.
    """
    if new_session and os.name == "posix":
        pgid: int | None = None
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
