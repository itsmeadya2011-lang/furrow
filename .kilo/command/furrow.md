---
description: Start the infinite Furrow development loop
agent: furrow
subtask: false
---
Start the Furrow development loop with the goal from $ARGUMENTS.

If no goal is provided, ask the user for one before starting.

## Options
- `--resume` - Resume from the last saved state in `.furrow/state.json`
- `--max-cycles N` - Limit the number of cycles (0 = unlimited)
- `--workspace PATH` - Set the workspace directory (default: current directory)

## Examples
```
/furrow "Build a REST API with authentication"
/furrow --resume
/furrow --max-cycles 5 "Add unit tests for the auth module"
```

## Under the Hood
This command invokes the Python `furrow.cli.main` entry point which creates an `Orchestrator` and runs the development loop. The same functionality is available via the CLI:
```bash
furrow start "Build a REST API with authentication"
furrow resume
furrow status
furrow reset
furrow web
```