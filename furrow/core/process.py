from __future__ import annotations

import asyncio
import contextlib
import os
import signal


async def kill_process_tree(
    proc: asyncio.subprocess.Process,
    *,
    new_session: bool = True,
    wait_timeout: float = 5.0,
) -> None:
    """Kill a process and its entire process tree.

    Args:
        proc: The process to kill.
        new_session: Whether the process was started in a new session (with
            its own process group). If True and on POSIX, attempts to kill
            the entire process group. Defaults to True for backward
            compatibility.
        wait_timeout: Timeout in seconds to wait for the process to exit after
            sending the kill signal. Only used when killing the process group.
            Defaults to 5.0 seconds.
    """
    # Try process-group kill on POSIX when the process was started in a new session.
    if new_session and os.name == "posix":
        try:
            pgid = os.getpgid(proc.pid)
        except (OSError, AttributeError):
            pgid = None
        if pgid is not None:
            try:
                own_pgid = os.getpgid(0)
            except (OSError, AttributeError):
                own_pgid = None
            # Never signal our own process group: if the child's group is
            # ours, the child was not started in a new session, and killpg
            # would SIGKILL Furrow itself. Likewise, skip the group kill
            # when our own group cannot be determined. Either way, fall
            # through to killing only the direct child below.
            if own_pgid is not None and pgid != own_pgid:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (OSError, AttributeError):
                    pass
                else:
                    with contextlib.suppress(asyncio.TimeoutError, ProcessLookupError):
                        await asyncio.wait_for(proc.wait(), timeout=wait_timeout)
                    return

    # Fallback: no process group available (or killing it failed).
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()

    # Reap the killed child so it does not linger as a zombie.
    with contextlib.suppress(ProcessLookupError, OSError):
        await proc.wait()


__all__ = ["kill_process_tree"]
