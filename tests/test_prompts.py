"""Tests for furrow.agents.prompts — the system prompts and tool schemas."""

from __future__ import annotations

import pytest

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
    "run_command",
    "search",
    "delete_file",
}


def test_planner_prompt_is_non_empty_string() -> None:
    assert isinstance(PLANNER_PROMPT, str)
    assert PLANNER_PROMPT.strip()


def test_planner_system_is_non_empty_string() -> None:
    assert isinstance(PLANNER_SYSTEM, str)
    assert PLANNER_SYSTEM.strip()


def test_tester_prompt_is_non_empty_string() -> None:
    assert isinstance(TESTER_PROMPT, str)
    assert TESTER_PROMPT.strip()


def test_tester_system_is_non_empty_string() -> None:
    assert isinstance(TESTER_SYSTEM, str)
    assert TESTER_SYSTEM.strip()


def test_worker_system_is_non_empty_string() -> None:
    assert isinstance(WORKER_SYSTEM, str)
    assert WORKER_SYSTEM.strip()


def test_worker_tools_is_list_of_six() -> None:
    assert isinstance(WORKER_TOOLS, list)
    assert len(WORKER_TOOLS) == 6


def test_worker_tools_have_expected_names() -> None:
    names = {tool["name"] for tool in WORKER_TOOLS}
    assert names == EXPECTED_TOOL_NAMES


def test_worker_tools_have_required_fields() -> None:
    for tool in WORKER_TOOLS:
        assert isinstance(tool, dict)
        assert isinstance(tool["name"], str) and tool["name"].strip()
        assert isinstance(tool["description"], str) and tool["description"].strip()
        params = tool["parameters"]
        assert isinstance(params, dict)
        assert params.get("type") == "object"
        assert "properties" in params
        assert isinstance(params["properties"], dict)


def test_worker_tools_names_match_expected_set() -> None:
    """Each tool name is unique and matches the expected set exactly."""
    names = [tool["name"] for tool in WORKER_TOOLS]
    assert len(names) == len(set(names)), "duplicate tool names"
    assert set(names) == EXPECTED_TOOL_NAMES


def test_read_file_tool_schema() -> None:
    tool = next(t for t in WORKER_TOOLS if t["name"] == "read_file")
    assert "path" in tool["parameters"]["properties"]
    assert tool["parameters"]["required"] == ["path"]


def test_write_file_tool_schema() -> None:
    tool = next(t for t in WORKER_TOOLS if t["name"] == "write_file")
    props = tool["parameters"]["properties"]
    assert "path" in props and "content" in props
    assert set(tool["parameters"]["required"]) == {"path", "content"}


def test_list_files_tool_schema() -> None:
    tool = next(t for t in WORKER_TOOLS if t["name"] == "list_files")
    assert "path" in tool["parameters"]["properties"]
    assert tool["parameters"].get("required", []) == []


def test_run_command_tool_schema() -> None:
    tool = next(t for t in WORKER_TOOLS if t["name"] == "run_command")
    props = tool["parameters"]["properties"]
    assert "command" in props
    assert tool["parameters"]["required"] == ["command"]


def test_search_tool_schema() -> None:
    tool = next(t for t in WORKER_TOOLS if t["name"] == "search")
    props = tool["parameters"]["properties"]
    assert "pattern" in props and "path" in props
    assert tool["parameters"]["required"] == ["pattern"]


def test_delete_file_tool_schema() -> None:
    tool = next(t for t in WORKER_TOOLS if t["name"] == "delete_file")
    props = tool["parameters"]["properties"]
    assert "path" in props
    assert tool["parameters"]["required"] == ["path"]


def test_planner_prompt_mentions_json() -> None:
    assert "JSON" in PLANNER_PROMPT


def test_tester_prompt_mentions_passed() -> None:
    assert "passed" in TESTER_PROMPT.lower()


def test_worker_system_mentions_tools() -> None:
    assert "tool" in WORKER_SYSTEM.lower()
