"""Entry point for ``python -m furrow``.

Delegates to the same click group as the ``furrow`` console script
(``furrow.cli.main:main``).
"""

from furrow.cli.main import main

if __name__ == "__main__":
    main()
