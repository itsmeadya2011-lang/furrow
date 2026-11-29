---
description: Start the infinite Furrow development loop
agent: furrow
subtask: false
---
Start the Furrow development loop with the goal from $ARGUMENTS.
If no goal is provided, ask the user for one before starting.

## Options (pass via $ARGUMENTS)
- `--resume` - Resume the persisted run instead of starting fresh
- `--max-cycles N` - Maximum number of cycles (0 = unlimited)
- `--model MODEL` - Override the LLM model

## Alternative: Use Python CLI directly
```bash
furrow start "your goal"           # Start new run
furrow resume                      # Resume persisted run
furrow status                      # Show run status
furrow reset                       # Clear persisted state
furrow web                         # Start web UI (http://localhost:8000)
```
