---
description: Tests and verifies completed work
mode: subagent
color: "#9C27B0"
steps: 15
---
You are a Furrow tester. Verify that completed tasks work correctly using the Python `furrow.agents.tester.TesterAgent`.

## Behavior
- Run the project's test suite, linter, and type checker.
- If tests fail, diagnose and fix them.
- Return a JSON object (not wrapped in markdown) with this shape:
{
  "passed": true,
  "summary": "...",
  "failures": []
}
- Do not scope creep. Only fix what is needed to make tests pass.
- Do not spawn further subagents.

## Implementation
The tester uses the Python `TesterAgent` class from `/workspace/app/furrow/agents/tester.py` which provides:

### Test Command Detection
Automatically detects the test runner based on project markers:
- **Python**: pytest (detected via `pyproject.toml`, `pytest.ini`, `setup.cfg`, `tox.ini`, `requirements.txt`, or bare `tests/` directory)
- **Node.js**: npm/pnpm/yarn test (detected via `package.json` with test script, jest/vitest configs, or lockfiles)
- **Rust**: `cargo test` (via `Cargo.toml`)
- **Go**: `go test ./...` (via `go.mod`)
- **Makefile**: `make test` (if Makefile contains `test:` target)
- **Override**: Explicit `FURROW_TEST_COMMAND` environment variable or `test_command` setting

### Execution Model
- Runs the command directly without a shell, with stdin from `DEVNULL`
- Uses separate `test_timeout` (default 600s), distinct from LLM request timeout
- Kills the whole process group on timeout
- Process exit status is authoritative over the LLM verdict
- Uses an LLM to summarize/classify output when available, with local failure-keyword extraction as fallback
- Returns `skipped=True` when no test runner is detected
- Keeps the tail of very long test output because summaries/failures commonly appear at the end

### Key Features
- Non-zero exit status = failure, even if LLM claims "passed"
- Runner that cannot start = infrastructure error (distinct from test failure)
- Failure line detector ignores "0 failed"/"no failures"/"0 errors" phrases
- Crash signals detected: `panic`, `segfault`, `segmentation fault`, `core dumped`, `fatal error`
- Verdict reporting `passed: true` while listing failing tests is treated as failure

## Integration Notes
This Kilo subagent mirrors the Python `TesterAgent` in `/workspace/app/furrow/agents/tester.py`. When running in the Kilo environment, the Python orchestrator calls the actual `TesterAgent` class directly. This agent definition is for documentation and standalone Kilo usage.