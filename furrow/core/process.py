"""Shared process execution utilities for Furrow.

This module provides common subprocess handling functionality used by both
the worker agent (for run_command tool) and the tester agent (for running
test commands). It centralizes process group management, timeouts, and
output handling.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import sys
from typing import Any


async def run_command(
    command: str,
    cwd: str,
    timeout: float,
    *,
    shell: bool = True,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run a command and return (returncode, stdout, stderr).

    On POSIX, the command runs in its own session/process group so that
    a timeout can kill the whole tree (children and grandchildren included).
    On other platforms, we fall back to killing the direct child only.

    Args:
        command: The command to execute.
        cwd: Working directory for the command.
        timeout: Timeout in seconds.
        shell: Whether to run through shell (default True for worker commands).
        env: Optional environment variables to add/override.

    Returns:
        Tuple of (returncode, stdout, stderr).
    """
    if shell:
        return await _run_shell_command(command, cwd, timeout, env)
    return await _run_exec_command(command, cwd, timeout, env)


async def _run_shell_command(
    command: str,
    cwd: str,
    timeout: float,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run a command through /bin/sh -c on POSIX, or split on Windows."""
    new_session = os.name == "posix"
    spawn_kwargs: dict[str, Any] = {"start_new_session": True} if new_session else {}

    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    try:
        if os.name == "posix":
            proc = await asyncio.create_subprocess_exec(
                "/bin/sh",
                "-c",
                command,
                cwd=cwd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=merged_env,
                **spawn_kwargs,
            )
        else:
            # On Windows, split the command and run directly
            import shlex

            parts = shlex.split(command)
            if not parts:
                return 1, "", "error: empty command"
            proc = await asyncio.create_subprocess_exec(
                *parts,
                cwd=cwd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=merged_env,
                **spawn_kwargs,
            )
    except (OSError, ValueError, RuntimeError) as exc:
        return 1, "", f"error: {type(exc).__name__}: {exc}"

    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        await kill_process_tree(proc, new_session)
        return 1, "", f"command timed out after {timeout:g}s"
    except (OSError, ValueError, RuntimeError) as exc:
        await kill_process_tree(proc, new_session)
        return 1, "", f"error: {type(exc).__name__}: {exc}"

    out = stdout.decode("utf-8", errors="replace")
    err = stderr.decode("utf-8", errors="replace")
    return proc.returncode if proc.returncode is not None else 0, out, err


async def _run_exec_command(
    command: str,
    cwd: str,
    timeout: float,
    env: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    """Run a command directly (without shell) by splitting into parts."""
    import shlex

    parts = shlex.split(command)
    if not parts:
        return 1, "", "error: empty command"

    new_session = os.name == "posix"
    spawn_kwargs: dict[str, Any] = {"start_new_session": True} if new_session else {}

    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)

    try:
        proc = await asyncio.create_subprocess_exec(
            *parts,
            cwd=cwd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=merged_env,
            **spawn_kwargs,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        return 1, "", f"error: {type(exc).__name__}: {exc}"

    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        await kill_process_tree(proc, new_session)
        return 1, "", f"command timed out after {timeout:g}s"
    except (OSError, ValueError, RuntimeError) as exc:
        await kill_process_tree(proc, new_session)
        return 1, "", f"error: {type(exc).__name__}: {exc}"

    out = stdout.decode("utf-8", errors="replace")
    err = stderr.decode("utf-8", errors="replace")
    return proc.returncode if proc.returncode is not None else 0, out, err


async def kill_process_tree(
    proc: asyncio.subprocess.Process, new_session: bool
) -> None:
    """Kill a timed-out command together with every process it spawned.

    Args:
        proc: The subprocess to kill.
        new_session: Whether the process was started in a new session.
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


def truncate_output(output: str, limit: int = 20000) -> str:
    """Truncate output to a maximum length, keeping the tail.

    Args:
        output: The output string to truncate.
        limit: Maximum length to keep.

    Returns:
        Truncated output with a prefix indicator if truncated.
    """
    if len(output) <= limit:
        return output
    return "[... output truncated ...]\n" + output[-limit:]


def format_output(
    stdout: str, stderr: str, returncode: int, *, combine: bool = True
) -> str:
    """Format command output for display.

    Args:
        stdout: Standard output.
        stderr: Standard error.
        returncode: Process return code.
        combine: Whether to combine stdout and stderr.

    Returns:
        Formatted output string.
    """
    if combine:
        combined = stdout + "\n[stderr]\n" + stderr if stderr.strip() else stdout
    else:
        combined = stdout
        if stderr:
            combined += "\n[stderr]\n" + stderr

    if returncode is not None and returncode != 0:
        combined += f"\n[exit status {returncode}]"
    return combined