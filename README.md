# Furrow

Furrow is an autonomous coding agent that plans, implements, and tests changes to a codebase through an iterative loop. It coordinates a planner, a worker (which edits files using real tool calls), and a tester to move toward a goal while persisting state and optionally streaming progress via a web UI.

## Features

- Plans tasks with dependency tracking and parallel execution
- Worker actually implements code using file and command tools
- Project-aware test detection (pytest, npm/pnpm/yarn, cargo, go)
- Event-driven progress with a console UI and FastAPI web interface (readable event log with timestamps, status header, and per-task panels)
- Append-only JSONL event log (`.furrow/events.jsonl`) with auto-trim, readable via `furrow log` and `GET /api/log?limit=N`
- Finished work is not redone: a task that already completed is skipped when the next plan describes the same work
- Retried tasks report the union of files changed across attempts, so files touched by an earlier failed attempt are not lost when a retry succeeds
- Bounded event queues: a subscriber that stops draining loses its oldest events, never the newest ones
- Atomic state persistence with resume support
- Fail-safe cycle loop: a planner, execution, tester or state-save failure is reported as an ERROR event instead of crashing the run
- Plan validation: plans with duplicate task ids or dependency cycles are rejected before any task runs (ERROR event, `plan rejected: ...` stopped reason) instead of blocking tasks silently and possibly reporting success
- Hardened provider calls: transient HTTP errors (status codes on the response) and provider connection/timeout errors are retried, and a malformed provider response raises a clear error
- Offline test suite with no API keys required
- Estimated USD cost per LLM call/cycle/run tracked, displayed by the CLI and web UI, and overridable via `FURROW_MODEL_PRICING`
- Robust against malformed model output and pathological inputs: deeply nested JSON is reported as a normal parse error instead of crashing, file I/O is explicitly UTF-8, and the web server reaps its background drain task
- The worker's `list_files` tool skips generated and vendored directories (`.git`, `__pycache__`, `node_modules`, virtualenvs, build output, editor metadata, and the local `.furrow` state) so a listing is not buried under thousands of non-source files, and it reports when a listing was truncated; `read_file` reports the file's total size when it truncates a large file; `search` returns regex matches as `path:line: text` and `delete_file` removes a file, both sandboxed to the workspace
- Extensible worker tools: plugins add custom tools to the worker without forking it (`furrow/plugins.py`), loaded with `--plugin module:attr` or `--plugin path/to/plugin.py`; each plugin handler receives the tool arguments and the workspace path and returns a string result
- Per-role model routing: the planner, worker and tester can use different providers (and models) in a single run, via `--planner-provider` / `--worker-provider` / `--tester-provider` or the matching `FURROW_*_PROVIDER` environment variables; an unset role falls back to `FURROW_PROVIDER`

## Security

The worker's command execution is hardened: commands run through `/bin/sh -c` so ordinary shell constructs (`cd dir && pytest`, pipes, variable assignments, redirections) work. Commands are normalized (lowercased, whitespace collapsed, home variables canonicalised), split into segments on `;`, `&&`, `||`, a lone `&`, `|`, and newlines, and every segment and every command substitution (`$(...)`, backticks) or process substitution (`<(...)`, `>(...)`) is checked. Nested substitutions and `shell -c` scripts are followed up to 10 levels deep, and at/after that depth any command still containing a non-empty unchecked substitution or `shell -c` script is denied outright (fail-closed) — even if harmless — so deep nesting such as `echo $(echo $(echo $(echo $(rm -rf /))))` cannot bypass the guard. The destructive-command guard is token-aware: it parses each segment into program and argument tokens, so reordered flags (`rm -r -f /`, `chmod 777 -R /`), the `--` option terminator, and programs hidden behind wrappers such as `sudo`, `env`, `command`, `doas`, `nohup`, `exec`, `timeout` (its DURATION operand is skipped), `nice`, `stdbuf`, `time` or `xargs` are still denied, including wrapper option flags and their attached/separate values such as `sudo -n`, `timeout -s KILL 5 ...` and `xargs -I{} ...`. The write-path check resolves the effective program the same way, so `tee` behind a wrapper cannot write outside the workspace. `cp`/`install` destinations (the last operand, or the `-t`/`--target-directory` value when given) and every `mv` operand (sources are deleted too) must also resolve inside the workspace. Destructive programs by name (`busybox`, `toybox`, `mkfs*`, `dd`, `fdisk`, `parted`, `shutdown`, `reboot`, `poweroff`, `halt`, `init`) and destructive patterns (`rm -rf /` in all spellings including `rm -rf "$HOME"`, `rm -fr /`, `rm -rf /*`, `chmod -R 777 /`, the fork bomb, `> /dev/sda`) are denied. A force push is blocked only when the segment is a real `git push` invocation: the effective program must be `git` and the subcommand `push` (git global options are skipped), and then `--force`/`--force-with-lease`/`-f` or a `+ref`/`HEAD:+ref` refspec is denied, so a command that merely contains the words `git` and `push` next to `-f` is not a false positive. `find` is denied when it uses destructive actions (`-delete`, `-exec`, `-execdir`, `-ok`, `-okdir`) before a `--` terminator, while plain read-only `find` stays allowed; `xargs` is denied when its effective command (the program after xargs options) is a destructive or path-writing program (`rm`, `chmod`, `mv`, `cp`, `install`, `tee`, `truncate`, `dd`, `mkfs*`, `fdisk`, `parted`, `shutdown`, `reboot`, `poweroff`, `halt`, `init`, `eval`, `source`), while benign uses such as `xargs grep` or `xargs pytest` stay allowed (xargs reads its arguments from stdin, so a destructive effective command cannot be made safe by omitting targets); and `busybox`/`toybox` are denied outright because their first argument is an applet that would otherwise bypass every path and token check. Workspace-scoped writes are allowed while writes that resolve outside the workspace are denied: any redirection or `tee` target whose path resolves outside the workspace (absolute paths, `..` traversal, `~` and `$HOME` targets) is denied; `>|` clobber redirections and `>&file` combined-output redirections are covered too (fd-duplication targets like `2>&1`, `>&2`, `>&-` are not file writes and stay allowed), a redirection target that still contains an unexpanded variable or backtick command substitution is denied, and redirections inside the workspace are allowed. `/dev/null`, `/dev/stdout` and `/dev/stderr` are allowed as redirect/`tee` targets because they discard output rather than writing a real file. Commands run in their own process group so a timeout kills the whole tree. Worker tool paths are resolved (including symlinks) before use, so a symlink inside the workspace cannot be used to read or write outside it. The worker's tools treat their arguments defensively as well: a tool argument value that is not an object is reported back as an `error: invalid tool arguments` tool result instead of failing the whole task. `run_command` executes arbitrary shell commands and is NOT a filesystem or network sandbox: the guard is a best-effort denylist, not a security boundary. Ordinary development commands continue to work.

Shell interpreters and directory changes are inspected too: a `bash -c '<script>'` (also `sh -c`, `zsh -lc`, ...) has its script argument checked with the same rules, so `bash -c 'rm -rf /'` is denied; `eval` and `source` are denied outright, as are interpreter inline-code flags (`python -c`, `perl`/`ruby`/`lua -e` including clusters such as `perl -ne`, `node -e`/`--eval`/`-p`/`--print`, `php -r`) — use `write_file` plus a script file instead, while `python3 script.py` and `python3 -m pytest` stay allowed; and a `cd` is allowed only when its target resolves inside the workspace, so `cd / && echo x > etc/passwd` is denied (a bare `cd`, `cd -`, and targets containing a shell expansion are rejected because they cannot be resolved statically).

## Install

Install in editable mode with dev dependencies:

```bash
pip install -e ".[dev]"
```

## Usage

- **CLI**: `furrow --version` prints the package version (`0.1.0`). Commands: `furrow start "<goal>"`, `furrow status`, `furrow history`, `furrow log`, `furrow reset`, `furrow doctor`, `furrow resume`, `furrow web` — each is documented below.

### `furrow start "<goal>"`
Start (or resume) a run for the specified goal.

```bash
furrow start "Add JWT auth to the API"
```

Options:
- `--model` — override the LLM model (planner, worker, and tester models too); accepted by `furrow start` and `furrow resume`
- `--planner-model` — override the planner's LLM model only; takes precedence over `--model` for that role; accepted by `furrow start` and `furrow resume`
- `--worker-model` — override the worker's LLM model only; takes precedence over `--model` for that role; accepted by `furrow start` and `furrow resume`
- `--tester-model` — override the tester's LLM model only; takes precedence over `--model` for that role; accepted by `furrow start` and `furrow resume`
- `--planner-provider PROVIDER` — use `PROVIDER` (`anthropic`, `openai` or `ollama`) for the planner role only; overrides `FURROW_PROVIDER` for that role; accepted by `furrow start` and `furrow resume`
- `--worker-provider PROVIDER` — use `PROVIDER` for the worker role only; overrides `FURROW_PROVIDER` for that role; accepted by `furrow start` and `furrow resume`
- `--tester-provider PROVIDER` — use `PROVIDER` for the tester role only; overrides `FURROW_PROVIDER` for that role; accepted by `furrow start` and `furrow resume`
- `--max-cycles N` — maximum number of cycles (0 = unlimited; negative values are rejected)
- `--workspace PATH` — project directory to work in
- `--resume` — resume the persisted run instead of starting fresh
- `--max-parallel-tasks N` — maximum concurrent worker tasks per wave (>= 1); accepted by `furrow start` and `furrow resume`
- `--max-worker-iterations N` — maximum tool-call iterations per worker task (>= 1); accepted by `furrow start` and `furrow resume`
- `--max-retries N` — retries for transient LLM errors (>= 0); accepted by `furrow start` and `furrow resume`
- `--max-task-retries N` — retries for a failed task before it is marked failed (>= 0); accepted by `furrow start` and `furrow resume`
- `--request-timeout S` — LLM request timeout in seconds (> 0); accepted by `furrow start` and `furrow resume`
- `--command-timeout S` — worker `run_command` timeout in seconds (> 0); accepted by `furrow start` and `furrow resume`
- `--test-timeout S` — test command timeout in seconds (> 0); accepted by `furrow start` and `furrow resume`
- `--max-tokens N` — max tokens per LLM response (>= 1); accepted by `furrow start` and `furrow resume`
- `--max-cost N` — maximum total USD the run may spend before it stops with "cost budget exceeded" (> 0; unset = unlimited); accepted by `furrow start` and `furrow resume`
- `--test-command CMD` — explicit test command to run instead of auto-detection (blank/empty means auto-detect); overrides `FURROW_TEST_COMMAND`; accepted by `furrow start` and `furrow resume`
- `--json` — print the run result as a single JSON object on stdout instead of the human-readable summary; accepted by `furrow start` and `furrow resume`

If `goal` is omitted, Furrow will prompt for it.

The command exits with status `1` when the run ends `FAILED` (tests ran and did not pass) or when a hard error occurs (planner/execution/tester failure or a rejected plan) — even when no tests ran — and with status `0` for `PASSED` (all tests passed), `SKIPPED` (no test runner detected) and `NOT RUN` (no tests were executed). When the run reported an error, the summary also prints an `Error:` line.

Add `--json` to print the run's `RunResult` as a single JSON object on stdout instead of the human-readable summary. Human/progress output is suppressed so stdout is pure JSON, and exit codes are unchanged: `1` when the run ends `FAILED` (tests ran and did not pass) or with a hard error, `0` for `PASSED`, `SKIPPED` and `NOT RUN`. The object has the `RunResult` fields `passed`, `cycles`, `tasks_completed`, `tasks_failed`, `tasks_blocked`, `tests_run`, `summary`, `stopped_reason`, `skipped`, `error`, `usage`, and `files_changed`. For example: `furrow start "Add JWT auth" --json | jq '.stopped_reason'`.

### `furrow status`
Show the persisted state of the last run for a workspace.

```bash
furrow status
furrow status --workspace /path/to/project
furrow status --json --workspace /path/to/project
```

Add `--json` to print the persisted run state as a single JSON object (with a `state` key, `null` when there is no run) instead of the human-readable summary, for scripts and CI.

The status command shows the original goal, current goal, cycle count, last update time, token usage (if any), the last test summary (when a test ran), and per-task entries including which files each task changed, if any; it also shows each task's attempts and error when present. The run summary includes completed/failed/blocked task counts, LLM usage, files changed, and a result line: `Result: PASSED - all tests passed.`, `Result: FAILED - tests did not pass.`, `Result: SKIPPED - no test runner detected.`, or `Result: NOT RUN - no tests were executed.` when a run completed without executing any tests. When a persisted run ended with a hard error, an explicit `Error: <reason>` line is also shown.

### `furrow history`
Show the cycle history of a persisted run, newest cycles first.

```bash
furrow history
furrow history --workspace /path/to/project
furrow history --workspace /path/to/project --limit 3
furrow history --json --workspace /path/to/project
```

Options: `--workspace PATH`, `--limit N` (default 10), `--json`. With `--json`, prints a single JSON object `{"state": <RunState>}` (or `{"state": null}` when there is no readable state).

### `furrow reset`
Delete the persisted run state (`.furrow/state.json`) so the next `furrow start` begins fresh instead of resuming the previous run. It is idempotent: running it when there is no saved state succeeds without error.

```bash
furrow reset
furrow reset --workspace /path/to/project
```

### `furrow doctor`

Print a read-only diagnostic report and check Furrow's configuration without running a model or a test suite:

```bash
furrow doctor
furrow doctor --workspace /path/to/project
furrow doctor --json
```

It reports the Furrow version, the workspace (existence and writability), the persisted state file (existence, corruption, cycle count and last result), whether every provider in use has an API key (never printing the key itself), the test command detected for the project, and the effective settings. It exits with status `1` when it finds a problem — a missing or non-directory workspace, an unwritable workspace, a corrupt or unwritable state file, or a missing API key for a key-based provider — and `0` when everything is fine. Use `--json` for a machine-readable report with a top-level `ok` flag and a `problems` array; the report never contains secret values.

### `furrow resume`
Continue the persisted run.

```bash
furrow resume
furrow resume --workspace /path/to/project --max-cycles 5
```

The exit codes are the same as for `furrow start`: `1` when the resumed run ends `FAILED`, `0` for `PASSED`, `SKIPPED` and `NOT RUN`. Add `--json` to print the run's `RunResult` as a single JSON object on stdout instead of the human-readable summary (human/progress output suppressed, exit codes unchanged); the fields are the `RunResult` fields listed for `furrow start`. For example: `furrow resume --json | jq '.stopped_reason'`.

### `furrow web`
Serve the web UI and stream orchestrator events.

```bash
furrow web
furrow web --host 127.0.0.1 --port 8000
```

The default web UI is available at [http://127.0.0.1:8000](http://127.0.0.1:8000). If the server cannot start, the command reports a friendly error and exits with status 1. This covers a `SystemExit` raised by uvicorn's bind-failure path as well as ordinary exceptions, so the documented `Furrow failed: ...` message is printed instead of a traceback. The status header (goal, cycle, state, stopped reason, usage) is bound correctly and is refreshed by status fetches triggered by websocket events (task started, task finished, done) plus a single fetch on page load; the client does not poll on a timer. The run summary is appended to the event log only when it changes.

A task status comes from the LLM-planned task, so it is untrusted input: the UI maps it through a fixed set of known statuses (`pending`, `running`, `completed`, `failed`, `blocked`, `skipped`) with an `unknown` fallback before it is used in a CSS class name, and the status text itself is still written with `textContent`.

The web API refuses to start a second run while one is already in progress — both through `POST /api/start` and through the websocket. A resumed run always continues the saved run with its original goal (a goal supplied alongside `resume` is ignored), and resuming without saved state returns an error instead of starting a foreign run. `GET /api/status` also returns the run `error` field (`null` when there is none), which is populated when a run raised or was cancelled.

`POST /api/stop` cancels the run that is currently active — whether it was started
with `POST /api/start` or with the `WS /ws` endpoint — and returns `200
{"stopped": true}` when a run was actually cancelled. When no run is in flight it
returns `200 {"stopped": false, "error": "no run in progress"}`. The web UI's Stop
button calls this endpoint.

The page also renders the persisted cycle history (newest first, last 10 by default) under the task panels, refreshes when a run finishes, and clears when a new run starts; `GET /api/history?limit=N` returns `history` (newest first, capped 1-100, default 10), `count` (total cycles) and `exists`.

The Start/Resume bar also has two tuning inputs: Max cycles (0 = unlimited, a whole number >= 0) and Max parallel tasks (a whole number >= 1). Leaving either empty means "use the configured defaults"; empty values are sent to the API as `null` tuning overrides, which the API maps to `max_cycles` / `max_parallel_tasks`. A non-integer or out-of-range value (including a decimal or a parallel-task count below 1) is refused in the browser: an error line is appended to the event log and neither Start nor Resume connects, so a typo never launches a run with silently ignored settings. Both Start and Resume send both overrides; Resume keeps sending an empty goal so the server resolves the saved goal. The `POST /api/start` body and the websocket message also accept `max_cost_usd` (a per-run spend budget, > 0) even though the current UI has no control for it.

### `furrow log`
Show the persisted Furrow event log (append-only JSONL at `.furrow/events.jsonl`, next to `state.json`).

```bash
furrow log
furrow log --workspace /path/to/project
furrow log --limit 50
furrow log --json
```

Options: `--workspace PATH`, `--limit N` (default 20, >= 1), `--json`.

Text output is newest-first, prefixed by a header: `Furrow event log: <path> (showing all M)` when all events fit, or `Furrow event log: <path> (showing newest N of M)` otherwise. When no log file exists it prints `No furrow run log found at <path>.` and exits 0 (the file is NOT created). When the file exists but is empty it prints `No events recorded in <path>.`. Each event is printed as `  <timestamp>  <TYPE>  <message>` plus a compact JSON line of its data when present.

With `--json`, prints a single JSON object `{"log": <path>, "exists": bool, "count": <total>, "events": [<event>, ...]}` with events newest-first (capped at `--limit`). Web runs also write the same log; `GET /api/log?limit=N` returns the same JSON shape, newest-first.

The log is append-only JSONL written to `<state dir>/events.jsonl` (normally `.furrow/events.jsonl`), auto-trimmed (default 5 MiB / keep newest 2000 lines). Read-only commands never create the file.

### Plugins

Workers can be extended with custom tools without forking Furrow. A plugin is a Python file (or a dotted module attribute) that defines one or more `furrow.plugins.ToolPlugin` objects. The handler receives the tool arguments and the workspace path and returns a string that is sent back to the model as the tool result:

```python
# my_plugin.py
from pathlib import Path

from furrow.plugins import ToolPlugin


def count_lines(arguments, workspace):
    path = Path(workspace) / arguments["path"]
    return str(len(path.read_text(encoding="utf-8").splitlines()))


PLUGINS = [
    ToolPlugin(
        name="count_lines",
        description="Count the lines in a workspace file.",
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
        handler=count_lines,
    ),
]
```

Pass one or more plugins with `--plugin` (repeatable). A spec is a path to a `.py` file or a dotted `module:attribute` (the attribute defaults to `PLUGINS`, and a module may instead export `TOOLS`):

```bash
furrow start "Count lines in the CLI" --plugin ./my_plugin.py
furrow resume --plugin ./my_plugin.py
```

Plugins run inside the Furrow process with the user's privileges, outside the shell-command sandbox, so only load plugins you wrote or otherwise trust. A plugin tool name cannot collide with a built-in tool or another plugin; duplicates are rejected at load time.

## Configuration

Furrow reads environment variables with the `FURROW_` prefix (and a `.env` file if present). Available settings:

| Variable | Default | Description |
| --- | --- | --- |
| `FURROW_PROVIDER` | `anthropic` | LLM provider: `anthropic`, `openai`, or `ollama` |
| `FURROW_MODEL` | `claude-sonnet-4-20250514` | Default model for completions/chat |
| `FURROW_PLANNER_MODEL` | `claude-3-5-haiku-20241022` | Model for the planner |
| `FURROW_WORKER_MODEL` | `claude-3-5-sonnet-20241022` | Model for the worker |
| `FURROW_TESTER_MODEL` | `claude-3-5-sonnet-20241022` | Model for the tester |
| `FURROW_PLANNER_PROVIDER` | (none) | Provider for the planner role; overrides `FURROW_PROVIDER` when set |
| `FURROW_WORKER_PROVIDER` | (none) | Provider for the worker role; overrides `FURROW_PROVIDER` when set |
| `FURROW_TESTER_PROVIDER` | (none) | Provider for the tester role; overrides `FURROW_PROVIDER` when set |
| `FURROW_ANTHROPIC_API_KEY` | (none) | Anthropic API key |
| `FURROW_OPENAI_API_KEY` | (none) | OpenAI API key |
| `FURROW_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama OpenAI-compatible base URL |
| `FURROW_MAX_PARALLEL_TASKS` | `5` | Maximum concurrent worker tasks per wave |
| `FURROW_MAX_CYCLES` | `0` | Maximum cycles to run (0 = unlimited) |
| `FURROW_MAX_WORKER_ITERATIONS` | `12` | Maximum tool-call iterations per worker task |
| `FURROW_MAX_RETRIES` | `3` | Retry attempts for transient LLM errors |
| `FURROW_MAX_TASK_RETRIES` | `1` | Times a failed task is retried before it is marked failed |
| `FURROW_LOG_LEVEL` | `INFO` | Logging level used by the CLI (honoured at startup) |
| `FURROW_REQUEST_TIMEOUT` | `120.0` | Request timeout in seconds |
| `FURROW_COMMAND_TIMEOUT` | `300.0` | Timeout in seconds for a worker `run_command` |
| `FURROW_TEST_TIMEOUT` | `600.0` | Timeout in seconds for the test command |
| `FURROW_MAX_TOKENS` | `4096` | Max tokens for LLM completions |
| `FURROW_MAX_COST_USD` | (none) | Maximum total USD the run may spend before stopping (> 0; unset = unlimited) |
| `FURROW_TEST_COMMAND` | (none) | Explicit test command run instead of auto-detection; blank/empty values mean auto-detect |
| `FURROW_STATE_FILE` | `.furrow/state.json` | State file path (relative to workspace) |
| `FURROW_WORKSPACE` | current directory | Working directory for the agent |
| `FURROW_MODEL_PRICING` | (built-in table) | JSON object mapping model ids to `{"input_per_million": ..., "output_per_million": ...}` prices |

A `.env` file is read automatically via pydantic-settings.

The numeric settings are validated: `max_parallel_tasks` >= 1, `max_cycles` >= 0 (0 still means unlimited), `max_retries` >= 0, `max_task_retries` >= 0, `max_worker_iterations` >= 1, `max_tokens` >= 1, `max_cost_usd` > 0 (unset means unlimited), and `request_timeout`, `command_timeout` and `test_timeout` must be greater than 0. An out-of-range value is rejected when the settings are built for a run, and `--max-cycles` rejects a negative value and `--max-cost` rejects zero or a negative value at the command line.

### Model routing

By default every role uses the global `FURROW_PROVIDER` and its own model (`FURROW_PLANNER_MODEL`, `FURROW_WORKER_MODEL`, `FURROW_TESTER_MODEL`). Each role can instead be pinned to a different provider with `--planner-provider` / `--worker-provider` / `--tester-provider` or `FURROW_PLANNER_PROVIDER` / `FURROW_WORKER_PROVIDER` / `FURROW_TESTER_PROVIDER`:

```bash
furrow start "Add JWT auth" \
  --planner-provider openai --planner-model gpt-4.1 \
  --worker-provider anthropic --worker-model claude-sonnet-4-20250514 \
  --tester-provider ollama --tester-model llama3
```

A role whose provider is unset, or equal to `FURROW_PROVIDER`, uses the global provider, so existing single-provider setups behave exactly as before. The API accepts the same overrides on `POST /api/start` and the first `WS /ws` message. A flag wins over the matching environment variable, and a per-role provider applies to that role only.

## How the loop works

1. **Plan** — The planner creates a `Plan` with tasks, each task specifying `id`, `description`, `files`, and `dependencies`.
2. **Execute** — Tasks run in dependency waves. The orchestrator respects `max_parallel_tasks` and marks tasks as pending/running/completed/failed/blocked. A failed task is retried with the same worker up to `max_task_retries` times; only when the retries are exhausted is it marked failed (and its dependents blocked). A plan merge preserves a task's terminal status for reporting — a task that failed with an exhausted retry budget stays failed, a blocked task stays blocked — and preserves its attempt counter; the retry budget is enforced within a cycle, not across cycles. A task that already completed is not run again when the new plan describes the same work (the same description and the same files): it is skipped, no attempt is consumed, its status stays `completed`, and a log event records the skip. A task which enters a cycle already `failed` with an exhausted retry budget is not executed again, a task blocked in a cycle blocks its dependents, and only outcomes from the current plan affect dependency checks. When the planner re-plans the same task id with a different description or different files, the task counts as new work: its status is reset to `pending` and it is executed again. A merge never wipes a result or an error that was already recorded for a task. A worker that exhausts its iteration budget without solving the task is also marked failed — running out of iterations is never reported as success. Commands run by the worker and tester are executed with timeouts from `command_timeout` and `test_timeout` respectively; when a command times out, its whole process group is killed so no orphan processes are left behind. The worker executes commands via `/bin/sh -c` with a hardened guard (segments, command substitutions, denied programs/patterns, force-pushes, and workspace-scoped redirections). The worker's tools validate their arguments: a `write_file` call missing `content` or with non-string `content` is rejected with an `error:` tool result, a non-zero command exit status is appended as `[exit status N]`, and a model response truncated by the token limit is treated as a failure. Worker and tester subprocesses run with stdin set to `DEVNULL`. The tester treats the exit status as ground truth (non-zero exit is failure even if the LLM reports passed; a verdict claiming `passed: true` while listing failing tests is treated as a failure; a runner that cannot start is an infrastructure error; `test_timeout` controls the test suite; "0 failed"/"no failures" are not misread as failures). The no-progress guard counter and the current plan signature are persisted in run state and restored on resume, so a resumed run does not restart the guard from zero; the guard is evaluated before the state is written, so the persisted counter is the current one instead of lagging the live one by a cycle (and the persisted signature is the current cycle's). The state file is written exactly once per completed cycle, with a single `STATE_SAVED` event. Tasks blocked by failed dependencies remain blocked and are reported separately. A task's reported `files_changed` is the union across its attempts, so files changed by an earlier failed attempt are still reported when a retry succeeds. `RunResult` includes `tasks_blocked` and `tests_run`. `Settings` adds `command_timeout` (default 300s) and `test_timeout` (default 600s).
3. **Test** — `TEST_STARTED` is emitted before the test command starts. The tester detects the appropriate test command for the project (pytest, npm/pnpm/yarn, cargo, go) and returns a `TestResult`. When no test runner is detectable, the result is `skipped` and the run is reported as `SKIPPED` rather than passed.
4. **Repeat** — If tests fail, the goal is amended with failure details to guide the next cycle. `max_cycles` controls termination (0 = unlimited). The worker uses a real tool-calling loop with `read_file`, `write_file`, `list_files`, and `run_command` to actually modify files in the sandboxed workspace, plus any plugin tools supplied with `--plugin` (see Plugins above).

The loop is fail-safe: a planner error, an execution error, a tester error or a state-save error no longer crashes the run. A planner, execution or tester error emits an ERROR event, sets a stopped reason (`planner failed: ...`, `execute failed: ...`, `tester failed: ...`) and ends the loop cleanly with a normal run result; a state-save error emits an ERROR event with the path that could not be written and the run keeps going. Cancellation (`asyncio.CancelledError`) still propagates. An exception raised while handling a worker's result is converted into a task failure that consumes one attempt — it used to be swallowed by `asyncio.gather(..., return_exceptions=True)` — so a task is never left in an inconsistent state.

## LLM token accounting

The LLM client records input/output tokens and call counts for every completion, and the orchestrator accumulates them per cycle and per run. Usage is persisted in the run state file and printed by the CLI in the run summary and in `furrow status`. Estimated USD cost is tracked alongside tokens using a built-in price snapshot, displayed by the CLI and web UI, and overridable via `FURROW_MODEL_PRICING`. Non-finite, negative, or malformed token and price values are coerced to zero and never poison cost or usage accounting. When `max_cost_usd` (or `--max-cost` / `FURROW_MAX_COST_USD`) is set, the orchestrator stops before starting another cycle or dependency wave once the accumulated cost reaches the cap, persists the progress and the reason `cost budget exceeded` in the run state, and reports `stopped: cost budget exceeded` in the summary; a resume whose persisted cost is already at/over the cap starts no work.

Provider responses are parsed defensively: an Anthropic text block is read through attribute access, so a block without `type` or `text` is skipped instead of raising; a `tool_use` block missing `id` or `name` is skipped, and a non-object `input` becomes `{}`. An OpenAI-compatible choice without `finish_reason` yields `stop_reason=None`, and non-string message content does not crash the client. Malformed usage token values are coerced/clamped with the same tolerant counting as `furrow/costs.py` (`float()` conversion, errors/non-finite -> 0, clamped at 0, truncated to int) instead of failing the call, deeply nested tool-argument JSON (`RecursionError`) becomes `{}`, an OpenAI tool call missing a non-empty string `id`/`name` is skipped, and an Anthropic response missing `stop_reason` yields `stop_reason=None`.

The provider clients (Anthropic, OpenAI, Ollama) are created lazily and released when a run ends: `LLMClient.aclose()` closes the ones that were created and leaves the client usable afterwards. The CLI releases the client when a run ends — including when the run raises — and the web server releases it when a run finishes, errors or is cancelled, so a long-running server no longer leaks a client per run.

## State & resume

State is persisted atomically at the end of every completed cycle to `<workspace>/.furrow/state.json`; after the atomic `os.replace`, the parent directory is fsynced on POSIX, so the rename itself is durable rather than only the temporary payload. A directory fsync that fails is logged and never fails the save. A cycle that ends early (a planner error, or a plan with no tasks) is not persisted, so the saved cycle count can lag the reported one by one. Each completed cycle writes the state exactly once, after the no-progress guard has been evaluated, so the saved `no_progress` counter and plan signature are the current ones. A `STATE_SAVED` event is emitted only when the state file was actually written; a failed write is reported as an ERROR event with the path that could not be written instead. The state file also carries the number of test-suite executions (`tests_run`); it counts only actual test-suite executions, so a run that detects no test runner (skipped) does not increment it. It is restored on resume, so `RunResult.tests_run` counts the whole run and not only the cycles since the resume. LLM token and cost usage is accumulated per cycle and per run; usage from a cycle that ends in an error is still recorded, because the orchestrator accumulates the client's usage before it stops. Use `furrow resume` or `furrow start --resume` to continue a previous run. Corrupt state files (including a state file that is not valid UTF-8) are ignored and the run starts fresh. On resume, the persisted state file is loaded exactly once, so restored values cannot be overwritten by a second read. Orchestrator resume also restores the persisted last test verdict (`last_passed`/`last_skipped`). A hard error is also persisted explicitly in the state's `error` field; `furrow status` still inspects the prefixed `stopped_reason` for older state files that predate that field.

## Development

```bash
cd /workspace/app
python -m pytest -q           # run the full offline test suite
python -m ruff check .        # linting
python -m mypy furrow         # type checking
```

All tests run offline and do not require API keys.