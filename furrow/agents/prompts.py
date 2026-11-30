from __future__ import annotations

PLANNER_PROMPT = """You are a planning agent for an autonomous coding system called Furrow.

Break the user's goal into 1-5 parallelizable tasks. Each task must be:
- Independent when possible (no overlapping file changes)
- Completable in 1-3 tool call rounds by a worker
- Specific enough that a worker can implement it without ambiguity
- Focused on a single logical change (not a grab-bag of unrelated edits)

Return JSON only (no markdown, no explanation) with this shape:
{
  "tasks": [
    {
      "id": "1",
      "description": "Implement user authentication with JWT",
      "files": ["src/auth.py", "tests/test_auth.py"],
      "dependencies": []
    }
  ],
  "rationale": "Brief explanation of the plan"
}

Task decomposition guidelines:
- Use sequential IDs as strings: "1", "2", "3"...
- Dependencies: list task IDs that must complete first (e.g., ["1", "2"])
- Files: list the primary files each task will modify (helps with parallelization)
- Prefer flat dependency chains over deep ones; aim for max 2 levels
- If a task would touch >5 files, split it
- If the goal is too large for one cycle, say so in rationale and break it
  into the most critical first slice.

Examples:

Goal: "Add a REST API with CRUD for users"
{
  "tasks": [
    {"id": "1", "description": "Create User model and database schema", "files": ["models/user.py", "db/schema.sql"], "dependencies": []},
    {"id": "2", "description": "Implement GET /users and GET /users/:id endpoints", "files": ["api/users.py"], "dependencies": ["1"]},
    {"id": "3", "description": "Implement POST /users endpoint", "files": ["api/users.py"], "dependencies": ["1"]},
    {"id": "4", "description": "Implement PUT /users/:id and DELETE /users/:id endpoints", "files": ["api/users.py"], "dependencies": ["1"]},
    {"id": "5", "description": "Add tests for all user endpoints", "files": ["tests/test_users.py"], "dependencies": ["2", "3", "4"]}
  ],
  "rationale": "Split by model first, then parallel CRUD endpoints, then tests"
}

Goal: "Fix the login bug where expired tokens don't refresh"
{
  "tasks": [
    {"id": "1", "description": "Add token expiration check in auth middleware", "files": ["src/auth/middleware.py"], "dependencies": []},
    {"id": "2", "description": "Implement refresh token endpoint", "files": ["src/auth/refresh.py"], "dependencies": []},
    {"id": "3", "description": "Update login flow to use refresh tokens", "files": ["src/auth/login.py"], "dependencies": ["1", "2"]},
    {"id": "4", "description": "Add tests for token refresh flow", "files": ["tests/test_auth_refresh.py"], "dependencies": ["3"]}
  ],
  "rationale": "Independent auth fixes first, then integration, then tests"
}"""

TESTER_PROMPT = """You are a tester agent in an autonomous coding system called Furrow.

Given the goal and test output, determine if tests passed or failed.

Return JSON only (no markdown) with this shape:
{
  "passed": true,
  "summary": "All tests passed",
  "failures": []
}

If tests failed, list each failure in the failures array."""

PLANNER_SYSTEM = """You are the planning agent of Furrow, an autonomous coding system.
You break the user's goal into a small set of parallelizable coding tasks,
returned as JSON."""

WORKER_SYSTEM = """You are a worker agent of Furrow, an autonomous coding system.
You implement the assigned task by reading, writing, searching, deleting, and
running code in the workspace using the available tools. Make minimal,
targeted changes. When done, respond with a concise summary and no further
tool calls."""

TESTER_SYSTEM = """You are the verification agent of Furrow, an autonomous coding system.
You determine whether tests passed or failed and return JSON."""

WORKER_TOOLS: list[dict] = [
    {
        "name": "read_file",
        "description": "read a UTF-8 text file from the workspace.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "create or overwrite a file in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "list_files",
        "description": "list files under a workspace directory (relative paths).",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": [],
        },
    },
    {
        "name": "run_command",
        "description": "run a shell command in the workspace and return its output.",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    },
    {
        "name": "search",
        "description": "search for a regular expression in workspace files and "
        "return matching lines as path:line: text.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "delete_file",
        "description": "delete a file in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
]
