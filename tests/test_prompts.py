"""Tests for furrow.agents.prompts."""

from furrow.agents.prompts import (
    PLANNER_PROMPT,
    PLANNER_SYSTEM,
    TESTER_PROMPT,
    TESTER_SYSTEM,
    WORKER_SYSTEM,
    WORKER_TOOLS,
)


def test_planner_prompt_contains_json_shape():
    assert '"tasks"' in PLANNER_PROMPT
    assert '"id"' in PLANNER_PROMPT
    assert '"description"' in PLANNER_PROMPT
    assert '"files"' in PLANNER_PROMPT
    assert '"dependencies"' in PLANNER_PROMPT
    assert '"rationale"' in PLANNER_PROMPT


def test_planner_system_is_nonempty():
    assert PLANNER_SYSTEM.strip()


def test_tester_prompt_contains_json_shape():
    assert '"passed"' in TESTER_PROMPT
    assert '"summary"' in TESTER_PROMPT
    assert '"failures"' in TESTER_PROMPT


def test_tester_system_is_nonempty():
    assert TESTER_SYSTEM.strip()


def test_worker_system_is_nonempty():
    assert WORKER_SYSTEM.strip()


def test_worker_tools_have_all_six():
    names = [t["name"] for t in WORKER_TOOLS]
    assert sorted(names) == [
        "delete_file",
        "list_files",
        "read_file",
        "run_command",
        "search",
        "write_file",
    ]
    assert len(WORKER_TOOLS) == 6


def test_worker_tools_have_required_schema():
    for tool in WORKER_TOOLS:
        assert "name" in tool
        assert "description" in tool
        assert "parameters" in tool
        p = tool["parameters"]
        assert p["type"] == "object"
        assert "properties" in p
        assert "required" in p
