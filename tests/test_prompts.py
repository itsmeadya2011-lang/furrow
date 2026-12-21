"""Tests for furrow.agents.prompts.

Covers the prompt templates (PLANNER_PROMPT, WORKER_SYSTEM, TESTER_SYSTEM)
and the WORKER_TOOLS schema definitions.
"""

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
    "run_command",
    "search",
    "delete_file",
}


def test_planner_prompt_is_non_empty():
    assert isinstance(PLANNER_PROMPT, str)
    assert PLANNER_PROMPT.strip()


def test_planner_system_is_non_empty():
    assert isinstance(PLANNER_SYSTEM, str)
    assert PLANNER_SYSTEM.strip()


def test_tester_prompt_is_non_empty():
    assert isinstance(TESTER_PROMPT, str)
    assert TESTER_PROMPT.strip()


def test_tester_system_is_non_empty():
    assert isinstance(TESTER_SYSTEM, str)
    assert TESTER_SYSTEM.strip()


def test_worker_system_is_non_empty():
    assert isinstance(WORKER_SYSTEM, str)
    assert WORKER_SYSTEM.strip()


def test_worker_tools_is_list_of_six():
    assert isinstance(WORKER_TOOLS, list)
    assert len(WORKER_TOOLS) == 6


def test_worker_tools_have_expected_names():
    names = {tool["name"] for tool in WORKER_TOOLS}
    assert names == EXPECTED_TOOL_NAMES


def test_each_worker_tool_has_required_fields():
    for tool in WORKER_TOOLS:
        assert isinstance(tool, dict)
        assert "name" in tool and isinstance(tool["name"], str)
        assert "description" in tool and isinstance(tool["description"], str)
        assert "parameters" in tool and isinstance(tool["parameters"], dict)
        assert tool["parameters"].get("type") == "object"
        assert "properties" in tool["parameters"]


def test_read_file_tool_schema():
    tool = next(t for t in WORKER_TOOLS if t["name"] == "read_file")
    props = tool["parameters"]["properties"]
    assert "path" in props
    assert props["path"]["type"] == "string"
    assert tool["parameters"]["required"] == ["path"]


def test_write_file_tool_schema():
    tool = next(t for t in WORKER_TOOLS if t["name"] == "write_file")
    props = tool["parameters"]["properties"]
    assert "path" in props
    assert "content" in props
    assert set(tool["parameters"]["required"]) == {"path", "content"}


def test_list_files_tool_schema():
    tool = next(t for t in WORKER_TOOLS if t["name"] == "list_files")
    props = tool["parameters"]["properties"]
    assert "path" in props
    assert tool["parameters"]["required"] == []


def test_run_command_tool_schema():
    tool = next(t for t in WORKER_TOOLS if t["name"] == "run_command")
    props = tool["parameters"]["properties"]
    assert "command" in props
    assert tool["parameters"]["required"] == ["command"]


def test_search_tool_schema():
    tool = next(t for t in WORKER_TOOLS if t["name"] == "search")
    props = tool["parameters"]["properties"]
    assert "pattern" in props
    assert "path" in props
    assert tool["parameters"]["required"] == ["pattern"]


def test_delete_file_tool_schema():
    tool = next(t for t in WORKER_TOOLS if t["name"] == "delete_file")
    props = tool["parameters"]["properties"]
    assert "path" in props
    assert tool["parameters"]["required"] == ["path"]
