from __future__ import annotations

PLANNER_PROMPT = """You are a planning agent for an autonomous coding system called Furrow.

Break the user's goal into 1-8 parallelizable tasks. Each task must be:
- Independent when possible (no overlapping file modifications)
- Completable in 1-5 tool call rounds by a worker
- Specific enough that a worker can implement it without ambiguity
- Sized appropriately: prefer many small tasks over few large ones

Return JSON only (no markdown, no explanation) with this shape:
{
  "tasks": [
    {
      "id": "1",
      "description": "Implement user authentication with JWT in src/auth.py",
      "files": ["src/auth.py", "tests/test_auth.py"],
      "dependencies": []
    },
    {
      "id": "2",
      "description": "Add login/logout API endpoints in src/api/auth.py",
      "files": ["src/api/auth.py", "tests/test_api_auth.py"],
      "dependencies": ["1"]
    }
  ],
  "rationale": "Brief explanation of the plan, noting parallelization strategy"
}

Planning guidelines:
1. **Parallelize aggressively**: Tasks that touch different files can run in parallel. Use dependencies only when a task MUST wait for another's output.
2. **Keep tasks small**: A task should do ONE logical thing (e.g., "add function X" not "implement feature Y").
3. **Specify files precisely**: List exact files each task will create/modify. Workers cannot read unspecified files efficiently.
4. **Order logically**: Foundation tasks first (types, configs, utils), then implementation, then tests.
5. **Handle large goals**: If the goal spans many files, break into the most critical slice and note remaining work in rationale.
6. **Consider test tasks**: Separate test creation from implementation when they can be parallelized (e.g., write tests for interfaces first)."""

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
You implement the assigned task by reading, writing, searching, deleting, applying diffs,
and running code in the workspace using the available tools. Make minimal,
targeted changes. When done, respond with a concise summary and no further
tool calls.

Tool usage guidelines:
- Prefer `apply_diff` over `write_file` for small, focused changes to existing files.
- Use `write_file` only for creating new files or complete rewrites.
- Use `read_file` before `apply_diff` to understand the current file structure.
- Use `search` to find relevant code patterns before making changes.
- Run commands to verify changes (tests, linting, type-checking) when appropriate."""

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
    {
        "name": "apply_diff",
        "description": "apply a unified diff to a file in the workspace. More efficient than write_file for small changes.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "diff": {"type": "string", "description": "Unified diff format patch to apply"}
            },
            "required": ["path", "diff"],
        },
    },
]
