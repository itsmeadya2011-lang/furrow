# Contributing to Furrow

## Prerequisites

- Python >= 3.10

## Setup

Install in editable mode with dev dependencies:

```bash
pip install -e ".[dev]"
```

## Verify your changes

Run the repository's own checks before submitting a pull request:

```bash
python -m pytest -q
python -m ruff check .
python -m mypy furrow
```

## Tests

All tests run offline and do not require API keys. New behavior should be accompanied by tests.

## Pull requests

- Keep changes focused and minimal.
- Add tests alongside behavior changes.
- Follow existing code style (ruff/mypy must pass).
