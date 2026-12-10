"""Git utilities for Furrow.

Provides helpers for checkpointing the workspace state via git commits.
"""

from __future__ import annotations

import asyncio
import subprocess
from pathlib import Path
from typing import Final

from furrow.logging import get_logger

logger = get_logger(__name__)

# Maximum time to wait for a git command to complete
_GIT_TIMEOUT: Final[float] = 30.0


class GitError(Exception):
    """Raised when a git operation fails."""

    pass


def _run_git(workspace: Path, *args: str, timeout: float = _GIT_TIMEOUT) -> str:
    """Run a git command in the workspace and return its stdout.

    Raises GitError if the command fails or times out.
    """
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=workspace,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise GitError(f"git command timed out: {exc}") from exc
    except OSError as exc:
        raise GitError(f"failed to run git: {exc}") from exc

    if result.returncode != 0:
        stderr = result.stderr.strip()
        raise GitError(f"git {' '.join(args)} failed: {stderr or 'unknown error'}")

    return result.stdout.strip()


def is_git_repo(workspace: Path) -> bool:
    """Check if the workspace is a git repository."""
    try:
        _run_git(workspace, "rev-parse", "--git-dir")
        return True
    except GitError:
        return False


def has_uncommitted_changes(workspace: Path) -> bool:
    """Check if there are uncommitted changes in the workspace."""
    try:
        status = _run_git(workspace, "status", "--porcelain")
        return bool(status.strip())
    except GitError:
        return False


def get_current_branch(workspace: Path) -> str | None:
    """Get the name of the current branch, or None if not available."""
    try:
        return _run_git(workspace, "branch", "--show-current")
    except GitError:
        return None


def commit_all(workspace: Path, message: str) -> str | None:
    """Stage all changes and commit with the given message.

    Returns the commit hash on success, None if there was nothing to commit
    or if the commit failed.
    """
    if not is_git_repo(workspace):
        logger.debug("Not a git repository, skipping commit")
        return None

    if not has_uncommitted_changes(workspace):
        logger.debug("No uncommitted changes, skipping commit")
        return None

    try:
        _run_git(workspace, "add", "-A")
        _run_git(workspace, "commit", "-m", message)
        # Get the commit hash
        commit_hash = _run_git(workspace, "rev-parse", "HEAD")
        logger.info("Committed changes: %s", commit_hash[:8])
        return commit_hash
    except GitError as exc:
        logger.warning("Failed to commit changes: %s", exc)
        return None


def get_recent_commits(workspace: Path, count: int = 5) -> list[dict[str, str]]:
    """Get recent commits as a list of dicts with hash, subject, and author."""
    if not is_git_repo(workspace):
        return []

    try:
        output = _run_git(
            workspace,
            "log",
            f"-{count}",
            "--pretty=format:%H|%s|%an|%ad",
            "--date=short",
        )
    except GitError:
        return []

    commits = []
    for line in output.splitlines():
        parts = line.split("|", 3)
        if len(parts) == 4:
            commits.append(
                {
                    "hash": parts[0],
                    "subject": parts[1],
                    "author": parts[2],
                    "date": parts[3],
                }
            )
    return commits


def get_diff(workspace: Path, since: str = "HEAD~1") -> str:
    """Get the diff since the given commit-ish."""
    if not is_git_repo(workspace):
        return ""

    try:
        return _run_git(workspace, "diff", since, "--", ".")
    except GitError:
        return ""


async def async_commit_all(workspace: Path, message: str) -> str | None:
    """Async version of commit_all for use in the orchestrator loop."""
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, commit_all, workspace, message)