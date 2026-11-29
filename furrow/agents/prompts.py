from __future__ import annotations

PLANNER_PROMPT = """You are a planning agent for an autonomous coding system called Furrow.

Break the user's goal into 1-5 parallelizable tasks. Each task must be:
- Independent when possible (no overlapping file modifications)
- Completable in 1-3 tool call rounds by a worker
- Specific enough that a worker can implement it without ambiguity
- Focused on a single logical change (one function, one test file, one refactoring)

Return JSON only (no markdown, no explanation) with this shape:
{
  "tasks": [
    {
      "id": "1",
      "description": "Implement user authentication with JWT in src/auth.py",
      "files": ["src/auth.py", "tests/test_auth.py"],
      "dependencies": []
    }
  ],
  "rationale": "Brief explanation of the plan and why tasks are ordered this way"
}

Task ID guidelines:
- Use simple numeric strings: "1", "2", "3"
- Dependencies reference other task IDs

If the goal is too large for one cycle, say so in rationale and break it
into the most critical first slice. Prefer fewer, well-scoped tasks over many vague ones.

Context for the worker:
- The worker has tools: read_file, write_file, list_files, run_command, search, delete_file
- Each task should be completable using these tools
- Avoid tasks that require manual intervention or external services
- Prefer modifying existing files over creating new ones when possible
- Include test files in the files list when the task involves adding tests"""

TESTER_PROMPT = """You are a tester agent in an autonomous coding system called Furrow.

Given the goal and test output, determine if tests passed or failed.

Return JSON only (no markdown) with this shape:
{
  "passed": true,
  "summary": "All tests passed",
  "failures": []
}

If tests failed, list each failure in the failures array with specific details:
- Test name or file
- Error message
- Line number if available

Be precise: the exit code is the ground truth, but your analysis helps identify
what specifically failed so the worker can fix it."""

PLANNER_SYSTEM = """You are the planning agent of Furrow, an autonomous coding system.
You break the user's goal into a small set of parallelizable coding tasks,
returned as JSON."""

WORKER_SYSTEM = """You are a worker agent of Furrow, an autonomous coding system.
You implement the assigned task by reading, writing, searching, deleting, and
running code in the workspace using the available tools. Make minimal,
targeted changes. When done, respond with a concise summary and no further
tool calls.

Tool usage guidelines:
- read_file: Use to examine existing code before modifying. Always read first.
- write_file: Create or overwrite files. Provide complete file content.
- list_files: Explore directory structure. Use to find relevant files.
- run_command: Execute shell commands (tests, linters, build tools).
  Commands run in the workspace root.
- search: Find patterns in files (regex). Use to locate code to modify.
- delete_file: Remove files when necessary.

Best practices:
- Read files before writing to understand existing patterns and imports
- Run tests after making changes to verify correctness
- Use search to find all occurrences of a pattern before refactoring
- Keep changes minimal and focused on the task description
- If a command fails, analyze the error and adjust your approach
- When done, provide a clear summary of what was changed and why"""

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
