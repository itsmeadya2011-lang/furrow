"""Shared process management utilities for Furrow.

This module consolidates process creation and termination logic that was
previously duplicated between the worker agent and tester agent.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from asyncio import subprocess


async def create_subprocess(
    *args: str,
    cwd: str | os.PathLike[str] | None = None,
    new_session: bool = False,
    stdin: Any = asyncio.subprocess.DEVNULL,
    stdout: Any = asyncio.subprocess.PIPE,
    stderr: Any = asyncio.subprocess.PIPE,
    **spawn_kwargs: Any,
) -> "subprocess.Process":
    """Create a subprocess with consistent defaults and session handling.

    On POSIX, using `start_new_session=True` ensures the process gets its own
    process group, allowing reliable tree termination on timeout.

    Args:
        *args: Command and arguments (shell=False style)
        cwd: Working directory
        new_session: Whether to start a new session (POSIX only)
        stdin: stdin handle
        stdout: stdout handle
        stderr: stderr handle
        **spawn_kwargs: Additional kwargs passed to create_subprocess_exec

    Returns:
        The created process
    """
    spawn_opts: dict[str, Any] = {}
    if new_session and os.name == "posix":
        spawn_opts["start_new_session"] = True
    spawn_opts.update(spawn_kwargs)

    return await asyncio.create_subprocess_exec(
        *args,
        cwd=cwd,
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
        **spawn_opts,
    )


async def create_subprocess_shell(
    command: str,
    cwd: str | os.PathLike[str] | None = None,
    new_session: bool = False,
    stdin: Any = asyncio.subprocess.DEVNULL,
    stdout: Any = asyncio.subprocess.PIPE,
    stderr: Any = asyncio.subprocess.PIPE,
    **spawn_kwargs: Any,
) -> "subprocess.Process":
    """Create a subprocess using shell (POSIX only).

    On POSIX, the command runs via `/bin/sh -c` with its own session.
    On non-POSIX, this falls back to splitting the command (less safe).

    Args:
        command: Full shell command string
        cwd: Working directory
        new_session: Whether to start a new session (POSIX only)
        stdin: stdin handle
        stdout: stdout handle
        stderr: stderr handle
        **spawn_kwargs: Additional kwargs passed to create_subprocess_exec

    Returns:
        The created process
    """
    if os.name == "posix":
        spawn_opts: dict[str, Any] = {}
        if new_session:
            spawn_opts["start_new_session"] = True
        spawn_opts.update(spawn_kwargs)

        return await asyncio.create_subprocess_exec(
            "/bin/sh",
            "-c",
            command,
            cwd=cwd,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            **spawn_opts,
        )
    else:
        # Fallback: split the command (not safe for complex shell features)
        import shlex
        parts = shlex.split(command)
        if not parts:
            raise ValueError("empty command")
        return await create_subprocess(
            *parts, cwd=cwd, new_session=False, stdin=stdin, stdout=stdout, stderr=stderr, **spawn_kwargs
        )


async def wait_for_output(
    proc: "subprocess.Process",
    timeout: float,
    new_session: bool = False,
) -> tuple[bytes, bytes, int, bool]:
    """Wait for process output with timeout and automatic tree termination.

    Args:
        proc: The process to wait for
        timeout: Timeout in seconds
        new_session: Whether the process was started with a new session (POSIX)

    Returns:
        Tuple of (stdout, stderr, returncode, timed_out)
    """
    timed_out = False
    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        timed_out = True
        await kill_process_tree(proc, new_session)
        return b"", b"", 1, True

    returncode = proc.returncode if proc.returncode is not None else 0
    return stdout, stderr, returncode, timed_out


async def kill_process_tree(proc: "subprocess.Process", new_session: bool) -> None:
    """Kill a process and all its children.

    On POSIX with a new session, this kills the entire process group.
    Otherwise, it falls back to killing the direct child only.

    Args:
        proc: The process to kill
        new_session: Whether the process was started with a new session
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

    # Fallback: no process group available (or killing it failed)
    with contextlib.suppress(ProcessLookupError, OSError):
        proc.kill()
    # Reap the killed child so it does not linger as a zombie.
    with contextlib.suppress(ProcessLookupError, OSError):
        await proc.wait()