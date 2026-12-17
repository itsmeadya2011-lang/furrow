---
description: Schedule Furrow to run on a recurring cadence
agent: furrow
subtask: false
---

Schedule Furrow to run on a recurring cadence using cron or interval syntax.

Usage: `/furrow-schedule <goal> --cron "<cron expression>"` or `/furrow-schedule <goal> --every <seconds>`

Examples:
- `/furrow-schedule "Run nightly cleanup" --cron "0 2 * * *"` — every day at 2 AM
- `/furrow-schedule "Hourly health check" --every 3600` — every hour
- `/furrow-schedule "Check for issues" --cron "*/15 * * * *" --max-cycles 5` — every 15 minutes

The scheduler runs until interrupted (Ctrl+C). Provide either `--cron` (5-field cron expression: minute hour day month weekday) or `--every` (seconds between runs), but not both.