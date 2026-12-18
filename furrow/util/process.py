"""Shared process utilities for Furrow.

Provides common subprocess execution and process management functions
used by both the worker and tester agents.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import signal
from pathlib import Path
from typing import Any

# Maximum number of characters returned by subprocess output.
MAX_OUTPUT_CHARS: int = 20000


async def _kill_process_tree(proc: asyncio.subprocess.Process, new_session: bool) -> None:
    """Kill a timed-out command together with every process it spawned."""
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


async def _run_subprocess_impl(
    cwd: Path,
    timeout: float,
    new_session: bool,
    *args: str,
    stdin: Any = asyncio.subprocess.DEVNULL,
) -> tuple[int | None, str, bool]:
    """Internal implementation shared by run_subprocess and run_subprocess_exec."""
    spawn_kwargs: dict[str, Any] = {"start_new_session": True} if new_session else {}

    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            cwd=str(cwd),
            stdin=stdin,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **spawn_kwargs,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return None, f"error: {type(exc).__name__}: {exc}", False

    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        timed_out = False
    except asyncio.TimeoutError:
        await _kill_process_tree(proc, new_session)
        timed_out = True
        stdout = b""
        stderr = f"Command timed out after {timeout:g}s.".encode()

    out = stdout.decode("utf-8", errors="replace")
    err = stderr.decode("utf-8", errors="replace")
    combined = out + "\n[stderr]\n" + err if err.strip() else out

    if len(combined) > MAX_OUTPUT_CHARS:
        combined = "[... output truncated ...]\n" + combined[-MAX_OUTPUT_CHARS:]

    returncode = proc.returncode if proc.returncode is not None else 0
    if returncode != 0:
        combined += f"\n[exit status {returncode}]"

    return returncode, combined, timed_out


async def run_subprocess(
    command: str,
    cwd: Path,
    timeout: float,
    stdin: Any = asyncio.subprocess.DEVNULL,
) -> tuple[int | None, str, bool]:
    """Run a shell command and return (returncode, output, timed_out).

    Args:
        command: The command to run (passed to /bin/sh -c on POSIX).
        cwd: Working directory for the command.
        timeout: Maximum time to wait for the command to complete.
        stdin: stdin handle (default: DEVNULL).

    Returns:
        A tuple of (returncode, output, timed_out) where returncode is None
        if the process could not be started.
    """
    # On POSIX the command runs in its own session/process group so that a
    # timeout can kill the whole tree (children and grandchildren included)
    # instead of leaking orphans. On other platforms we fall back to
    # killing the direct child only.
    new_session = os.name == "posix"

    if os.name == "posix":
        return await _run_subprocess_impl(cwd, timeout, new_session, "/bin/sh", "-c", command, stdin=stdin)
    else:
        parts = shlex.split(command)
        if not parts:
            return None, "error: empty command", False
        return await _run_subprocess_impl(cwd, timeout, new_session, *parts, stdin=stdin)


async def run_subprocess_exec(
    args: list[str],
    cwd: Path,
    timeout: float,
    stdin: Any = asyncio.subprocess.DEVNULL,
) -> tuple[int | None, str, bool]:
    """Run a command given as an argument list and return (returncode, output, timed_out).

    Args:
        args: The command and its arguments as a list.
        cwd: Working directory for the command.
        timeout: Maximum time to wait for the command to complete.
        stdin: stdin handle (default: DEVNULL).

    Returns:
        A tuple of (returncode, output, timed_out) where returncode is None
        if the process could not be started.
    """
    # On POSIX the command runs in its own session/process group so that a
    # timeout can kill the whole tree (children and grandchildren included)
    # instead of leaking orphans. On other platforms we fall back to
    # killing the direct child only.
    new_session = os.name == "posix"

    if not args:
        return None, "error: empty command", False
    return await _run_subprocess_impl(cwd, timeout, new_session, *args, stdin=stdin)
