"""Shared utilities for Furrow.

Common functionality that is used across multiple modules to avoid duplication.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from typing import Any


async def kill_process_tree(proc: asyncio.subprocess.Process, new_session: bool = True) -> None:
    """Kill a process and all its children.

    On POSIX systems, when ``new_session`` is True (the default), the process
    was started in its own process group (via ``start_new_session=True``),
    so we can kill the entire process group with a single ``SIGKILL``.
    This ensures that any children or grandchildren spawned by the process
    are also terminated.

    On non-POSIX platforms, or when ``new_session`` is False, we fall back
    to killing only the direct child process.

    This function never raises; all errors are suppressed.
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