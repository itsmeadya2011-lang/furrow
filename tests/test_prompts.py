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


def test_planner_prompt_is_non_empty_string():
    assert isinstance(PLANNER_PROMPT, str)
    assert PLANNER_PROMPT.strip()


def test_tester_prompt_is_non_empty_string():
    assert isinstance(TESTER_PROMPT, str)
    assert TESTER_PROMPT.strip()


def test_planner_system_is_non_empty_string():
    assert isinstance(PLANNER_SYSTEM, str)
    assert PLANNER_SYSTEM.strip()


def test_worker_system_is_non_empty_string():
    assert isinstance(WORKER_SYSTEM, str)
    assert WORKER_SYSTEM.strip()


def test_tester_system_is_non_empty_string():
    assert isinstance(TESTER_SYSTEM, str)
    assert TESTER_SYSTEM.strip()


def test_planner_prompt_mentions_planning():
    lowered = PLANNER_PROMPT.lower()
    assert "planning" in lowered or "plan" in lowered
    assert "tasks" in lowered
    assert "rationale" in lowered


def test_planner_prompt_requests_json():
    assert "json" in PLANNER_PROMPT.lower()


def test_tester_prompt_mentions_testing():
    lowered = TESTER_PROMPT.lower()
    assert "test" in lowered
    assert "passed" in lowered
    assert "failures" in lowered


def test_tester_prompt_requests_json():
    assert "json" in TESTER_PROMPT.lower()


def test_worker_system_mentions_available_tools():
    lowered = WORKER_SYSTEM.lower()
    assert "available tools" in lowered
    assert "reading" in lowered and "writing" in lowered


def test_tester_system_mentions_verification_and_json():
    lowered = TESTER_SYSTEM.lower()
    assert "verification" in lowered
    assert "json" in lowered


def test_planner_system_mentions_planning_and_json():
    lowered = PLANNER_SYSTEM.lower()
    assert "planning" in lowered
    assert "json" in lowered


def test_worker_tools_are_well_formed():
    assert isinstance(WORKER_TOOLS, list)
    assert len(WORKER_TOOLS) == len(EXPECTED_TOOL_NAMES)
    names = [tool["name"] for tool in WORKER_TOOLS]
    assert set(names) == EXPECTED_TOOL_NAMES
    for tool in WORKER_TOOLS:
        assert isinstance(tool, dict)
        assert isinstance(tool["name"], str) and tool["name"].strip()
        assert isinstance(tool["description"], str) and tool["description"].strip()
        assert isinstance(tool["parameters"], dict)
        assert tool["parameters"]["type"] == "object"
        assert "properties" in tool["parameters"]
        assert "required" in tool["parameters"]


def test_worker_tool_names_match_expected():
    names = sorted(tool["name"] for tool in WORKER_TOOLS)
    assert names == sorted(EXPECTED_TOOL_NAMES)
