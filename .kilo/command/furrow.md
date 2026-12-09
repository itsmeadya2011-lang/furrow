---
description: Start the infinite Furrow development loop
agent: furrow
subtask: false
---
Start the Furrow development loop with the goal from $ARGUMENTS.
If no goal is provided, ask the user for one before starting.

## Options (via environment variables)
- `FURROW_MAX_CYCLES` — Maximum cycles (0 = unlimited)
- `FURROW_MAX_PARALLEL_TASKS` — Concurrent worker tasks per wave (default: 5)
- `FURROW_MAX_WORKER_ITERATIONS` — Tool-call iterations per task (default: 12)
- `FURROW_MAX_TASK_RETRIES` — Retry failed tasks (default: 1)
- `FURROW_PROVIDER` — LLM provider: anthropic, openai, ollama
- `FURROW_MODEL` — Default model
- `FURROW_PLANNER_MODEL` — Planner model
- `FURROW_WORKER_MODEL` — Worker model
- `FURROW_TESTER_MODEL` — Tester model

## Features
- Automatic test detection (pytest, npm/pnpm/yarn, cargo, go, make)
- `patch_file` tool for efficient partial edits
- Web UI at `furrow web` (default http://127.0.0.1:8000)
- State persistence to `.furrow/state.json` for resume
- LLM usage and cost tracking
