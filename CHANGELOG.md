# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Project hygiene documentation: `CONTRIBUTING.md`, `ROADMAP.md`, and GitHub issue templates.
- New test coverage: planner retry wrapping, worker tool errors, tester detection/parsing, `release_client` robustness, state stale-temp cleanup, orchestrator branch coverage (planner/execute/tester failure paths).

### Changed
- README: Corrected web UI status polling description (client polls every 5s alongside websocket events).

### Fixed
- Orchestrator: BaseException propagation through planner/execute/tester failure branches (cycles decremented on all error paths).
- Command guard: Fail-closed behavior at maximum substitution depth to prevent infinite expansion.
- State: Stale temporary file cleanup on initialization.
- Tester: `shlex` fallback for unbalanced-quote `test_command` parsing.
- LLM: Removed dead retry code; `release_client` now robustly handles `close`/`aclose` with sync/async detection and error suppression.
- Planner: Retry errors wrapped with context for better diagnostics.

## [0.1.0] - Initial release

- Initial release of Furrow (see `README.md` for features and usage).
