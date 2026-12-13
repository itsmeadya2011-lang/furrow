from __future__ import annotations

import os
import re
from pathlib import Path

# Environment variable names matching this pattern (case-insensitive) are
# considered secrets and are stripped from subprocess environments.
_SENSITIVE_ENV_RE = re.compile(r"KEY|SECRET|TOKEN|PASSWORD|PASSWD", re.IGNORECASE)

# Path components that are always denied, wherever they appear relative to
# the workspace.
_DENIED_COMPONENTS = frozenset({".git", ".furrow"})


def scrubbed_env() -> dict[str, str]:
    """Return a copy of ``os.environ`` without secret-looking variables.

    A variable is dropped when its name contains (case-insensitively) any of
    ``KEY``, ``SECRET``, ``TOKEN``, ``PASSWORD`` or ``PASSWD``.
    """
    return {
        name: value
        for name, value in os.environ.items()
        if not _SENSITIVE_ENV_RE.search(name)
    }


def is_denied_path(workspace: Path | str, resolved: Path | str) -> bool:
    """Report whether *resolved* is a denied path inside *workspace*.

    The check runs on the components of *resolved* relative to *workspace*:
    a path is denied when any relative component is exactly ``.git`` or
    ``.furrow``, or when its basename (lower-cased) starts with ``.env``
    unless the basename is exactly ``.env.example``. ``.gitignore`` is
    allowed because it is neither the ``.git`` component nor an ``.env*``
    basename.
    """
    base = Path(workspace).resolve()
    path = Path(resolved)
    if not path.is_absolute():
        path = base / path
    try:
        candidate = path.resolve()
    except (OSError, RuntimeError):
        candidate = path
    try:
        parts = candidate.relative_to(base).parts
    except ValueError:
        # Outside the workspace: fall back to the full component list so a
        # token such as ``$HOME/.env`` or ``../.env`` is still denied.
        parts = candidate.parts
    if not parts:
        return False
    if any(part in _DENIED_COMPONENTS for part in parts):
        return True
    basename = parts[-1].lower()
    return basename.startswith(".env") and basename != ".env.example"
