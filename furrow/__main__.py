"""Support ``python -m furrow`` with the same behaviour as the ``furrow`` script.

This mirrors the console-script entry point declared in ``pyproject.toml``
(``furrow = "furrow.cli.main:main"``): the Click command is invoked and its
outcome becomes the process exit code. Click raises ``SystemExit`` itself
for ``--help`` and usage errors, and the run commands call ``sys.exit(1)``
for a FAILED run, so wrapping the call in ``sys.exit(...)`` preserves every
exit code exactly as the installed ``furrow`` command does.
"""

from __future__ import annotations

import sys

from furrow.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
