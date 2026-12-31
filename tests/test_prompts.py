"""Tests for furrow.agents.prompts: system prompts, user prompts, and tool schemas."""

from __future__ import annotations

from furrow.agents.prompts import (
    PLANNER_PROMPT,
    PLANNER_SYSTEM,
    TESTER_PROMPT,
    TESTER_SYSTEM,
    WORKER_SYSTEM,
    WORKER_TOOLS,
)

EXPECTED_TOOL_NAMES = {
    "read_file",
    "write_file",
    "list_files",
    "search",
    "delete_file",
    "run_command",
    "move_file",
}


def _tool_by_name(name: str) -> dict:
    for tool in WORKER_TOOLS:
        if tool["name"] == name:
            return tool
    raise AssertionError(f"tool {name!r} not found in WORKER_TOOLS")


def test_prompts_are_non_empty_strings():
    assert isinstance(PLANNER_PROMPT, str) and PLANNER_PROMPT
    assert isinstance(PLANNER_SYSTEM, str) and PLANNER_SYSTEM
    assert isinstance(TESTER_PROMPT, str) and TESTER_PROMPT
    assert isinstance(TESTER_SYSTEM, str) and TESTER_SYSTEM
    assert isinstance(WORKER_SYSTEM, str) and WORKER_SYSTEM


def test_worker_tools_is_a_list_of_seven_tools():
    assert isinstance(WORKER_TOOLS, list)
    assert len(WORKER_TOOLS) == 7

    names = [tool["name"] for tool in WORKER_TOOLS]
    assert set(names) == EXPECTED_TOOL_NAMES
    assert len(names) == len(set(names))  # no duplicate names

    for tool in WORKER_TOOLS:
        assert isinstance(tool, dict)
        assert isinstance(tool["name"], str) and tool["name"]
        assert isinstance(tool["description"], str) and tool["description"]

        parameters = tool["parameters"]
        assert isinstance(parameters, dict)
        assert parameters["type"] == "object"
        assert isinstance(parameters["properties"], dict)
        assert isinstance(parameters["required"], list)


def test_write_file_schema_requires_path_and_content():
    write_file = _tool_by_name("write_file")
    required = write_file["parameters"]["required"]
    assert "path" in required
    assert "content" in required

    properties = write_file["parameters"]["properties"]
    assert "content" in properties
    assert properties["content"]["type"] == "string"


def test_planner_prompt_contains_json_contract_markers():
    for marker in ("id", "description", "files", "dependencies", "rationale"):
        assert marker in PLANNER_PROMPT


def test_tester_prompt_contains_json_contract_markers():
    for marker in ("passed", "failures", "summary"):
        assert marker in TESTER_PROMPT


def test_worker_system_mentions_tools_or_tool_loop():
    text = WORKER_SYSTEM.lower()
    assert "tool" in text
