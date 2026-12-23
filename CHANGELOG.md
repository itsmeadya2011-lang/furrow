# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added

- CI enforces formatting (`ruff format --check`) and type-checks the test suite (`mypy tests`) in addition to lint and `mypy furrow`.
- Added `LICENSE`, `.env.example`, `CONTRIBUTING.md`, and this changelog.

### Changed

- Pinned `asyncio_default_fixture_loop_scope = "fixture-scope"` to remove a pytest-asyncio deprecation warning.

## [0.1.0] - Initial release

### Added

- Autonomous coding agent with a plan-execute-test loop.
- Parallel task execution.
- Hardened command guard.
- Atomic state persistence.
- Fail-safe loop.
- Plan validation.
- Cost accounting.
- Web UI.
- Worker plugins.
- Offline test suite.
