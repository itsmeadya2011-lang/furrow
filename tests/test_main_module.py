"""Tests for ``python -m furrow`` (``furrow/__main__.py``).

Everything here is offline and fast: the subprocess only asks for ``--help``.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# Repository root, so ``python -m furrow`` finds the package whether or not
# it is installed in the environment running the tests.
REPO_ROOT = Path(__file__).resolve().parent.parent


def test_python_m_furrow_help_lists_commands() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "furrow", "--help"],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0
    output = result.stdout + result.stderr
    for command in ("start", "status", "web"):
        assert command in output


def test_importing_main_module_does_not_run_cli() -> None:
    """Importing ``furrow.__main__`` must not invoke the CLI.

    If the ``if __name__ == "__main__":`` guard were missing, the import
    would run the click group against pytest's argv and raise SystemExit.
    """
    import furrow.__main__ as main_module
    from furrow.cli.main import main

    assert callable(main_module.main)
    assert main_module.main is main
