"""Process-tree termination helpers shared by the agents.

Both the worker and the tester run subprocesses in their own session/process
group on POSIX so that a timeout or cancellation can kill the whole tree
instead of leaking grandchildren.  Keep this logic in one place so the two
agents cannot drift apart.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal


async def kill_process_tree(proc: asyncio.subprocess.Process, new_session: bool) -> None:
    """Kill a timed-out command together with every process it spawned.

    When the process was started with ``new_session`` it owns its process
    group, so the whole group is killed with SIGKILL and the direct child is
    awaited (reaped) for up to five seconds.  Otherwise there is no group to
    signal and the direct child is killed and reaped; a process that already
    exited is not an error.
    """
    if new_session:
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