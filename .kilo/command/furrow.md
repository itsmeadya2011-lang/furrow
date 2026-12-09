---
description: Start the infinite Furrow development loop
agent: furrow
subtask: false
---
Start the Furrow development loop with the goal from $ARGUMENTS.
If no goal is provided, ask the user for one before starting.

## Options
- `--max-cycles <n>`: Maximum number of cycles (0 = unlimited). Default: from config.
- `--model <model>`: Override the LLM model for this run.
- `--workspace <path>`: Project directory the agent works in.
- `--resume`: Resume the persisted run instead of starting fresh.
- `--web`: Open the web UI at http://127.0.0.1:8000 instead of running in the terminal.

## Examples
```
/furrow "Build a REST API with authentication"
/furrow --max-cycles 5 "Add unit tests for the auth module"
/furrow --resume
/furrow --web "Build a todo app with React"
```
