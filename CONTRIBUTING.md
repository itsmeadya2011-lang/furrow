# Contributing to Furrow

## Development setup

Install the package in editable mode with development dependencies:

```bash
pip install -e ".[dev]"
```

## Running tests

```bash
python -m pytest -q
```

## Linting and formatting

```bash
python -m ruff check .
python -m ruff format --check .
```

## Type checking

```bash
python -m mypy furrow
python -m mypy tests
```

## Code style

- Linting/formatting is handled by `ruff`.
- Line length: 100.
- Target Python version: 3.10 (`py310`).

## Submitting a pull request

1. Fork the repository and create a feature branch from the default branch.
2. Make your changes, keeping commits focused and well-described.
3. Ensure tests, lint, and type checks pass locally.
4. Open a pull request describing what changed and why.
5. Address any review feedback before merging.
