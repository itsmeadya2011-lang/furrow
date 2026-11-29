"""Common process execution utilities for Furrow.

This module provides utilities for running shell commands with proper
process group management, timeouts, and output handling.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import shlex
import signal
from pathlib import Path
from typing import Any


async def run_command(
    command: str,
    workspace: str | os.PathLike[str],
    *,
    timeout: float = 300.0,
    check_denied: bool = True,
) -> tuple[int, str, str]:
    """Run a shell command with timeout and process group management.

    Args:
        command: The shell command to execute.
        workspace: Working directory for the command.
        timeout: Maximum execution time in seconds.
        check_denied: Whether to check the command against security policy.

    Returns:
        A tuple of (returncode, stdout, stderr).
    """
    if check_denied:
        from furrow.security import is_command_denied
        if is_command_denied(command, Path(workspace)):
            return 1, "", "error: command denied"

    try:
        shlex.split(command)
    except ValueError:
        return 1, "", "error: could not parse command"

    new_session = os.name == "posix"
    spawn_kwargs: dict[str, Any] = {"start_new_session": True} if new_session else {}

    try:
        if os.name == "posix":
            proc = await asyncio.create_subprocess_exec(
                "/bin/sh", "-c", command,
                cwd=str(workspace),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **spawn_kwargs,
            )
        else:
            parts = shlex.split(command)
            if not parts:
                return 1, "", "error: empty command"
            proc = await asyncio.create_subprocess_exec(
                *parts,
                cwd=str(workspace),
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **spawn_kwargs,
            )
    except (OSError, ValueError, RuntimeError) as exc:
        return 1, "", f"error: {exc}"

    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        await _kill_process_tree(proc, new_session)
        return 1, "", f"command timed out after {timeout:g}s"

    out = stdout.decode("utf-8", errors="replace")
    err = stderr.decode("utf-8", errors="replace")
    return proc.returncode if proc.returncode is not None else 0, out, err


async def run_command_with_output(
    command: str,
    workspace: str | os.PathLike[str],
    *,
    timeout: float = 300.0,
    max_output: int = 20000,
    check_denied: bool = True,
) -> tuple[int, str]:
    """Run a command and return combined output with exit status.

    Args:
        command: The shell command to execute.
        workspace: Working directory for the command.
        timeout: Maximum execution time in seconds.
        max_output: Maximum characters of combined output to return.
        check_denied: Whether to check the command against security policy.

    Returns:
        A tuple of (returncode, combined_output).
    """
    returncode, stdout, stderr = await run_command(
        command, workspace, timeout=timeout, check_denied=check_denied
    )
    combined = stdout + "\n[stderr]\n" + stderr if stderr.strip() else stdout
    if len(combined) > max_output:
        combined = "[... output truncated ...]\n" + combined[-max_output:]
    if returncode != 0:
        combined += f"\n[exit status {returncode}]"
    return returncode, combined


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


async def run_test_command(
    cmd: list[str],
    workspace: str | os.PathLike[str],
    *,
    timeout: float = 600.0,
) -> tuple[int, bytes, bytes, bool]:
    """Run a test command with proper process group management.

    Args:
        cmd: The command and arguments as a list.
        workspace: Working directory for the command.
        timeout: Maximum execution time in seconds.

    Returns:
        A tuple of (returncode, stdout_bytes, stderr_bytes, timed_out).
    """
    new_session = os.name == "posix"
    spawn_kwargs: dict[str, Any] = {"start_new_session": True} if new_session else {}

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(workspace),
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **spawn_kwargs,
        )
    except Exception as exc:
        # Spawn failed - distinguishable from tests running and failing
        return 1, b"", f"{type(exc).__name__}: {exc}".encode(), False

    try:
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        returncode = proc.returncode if proc.returncode is not None else 0
        return returncode, stdout, stderr, False
    except asyncio.TimeoutError:
        await _kill_process_tree(proc, new_session)
        return 1, b"", f"Test command timed out after {timeout:g}s.".encode(), True