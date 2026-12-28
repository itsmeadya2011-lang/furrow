"""Entry point for ``python -m furrow``.

Delegates to the Click CLI defined in :mod:`furrow.cli.main`.
"""

from __future__ import annotations

from furrow.cli.main import main

if __name__ == "__main__":
    main()
