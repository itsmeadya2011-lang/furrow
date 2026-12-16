from __future__ import annotations

from furrow.agents.prompts import (
    PLANNER_PROMPT,
    PLANNER_SYSTEM,
    TESTER_PROMPT,
    TESTER_SYSTEM,
    WORKER_SYSTEM,
    WORKER_TOOLS,
)


def test_worker_tools_has_six_tools():
    assert len(WORKER_TOOLS) == 6
    names = {tool["name"] for tool in WORKER_TOOLS}
    assert names == {
        "read_file",
        "write_file",
        "list_files",
        "search",
        "delete_file",
        "run_command",
    }


def test_worker_tools_have_required_fields():
    for tool in WORKER_TOOLS:
        assert "name" in tool
        assert "description" in tool
        assert "parameters" in tool
        assert isinstance(tool["name"], str)
        assert isinstance(tool["description"], str)
        assert isinstance(tool["parameters"], dict)
        assert tool["parameters"].get("type") == "object"


def test_system_prompts_are_non_empty():
    for prompt in (PLANNER_SYSTEM, WORKER_SYSTEM, TESTER_SYSTEM):
        assert isinstance(prompt, str)
        assert prompt.strip()


def test_planner_prompt_mentions_json():
    assert "JSON" in PLANNER_PROMPT or "json" in PLANNER_PROMPT


def test_tester_prompt_mentions_json():
    assert "JSON" in TESTER_PROMPT or "json" in TESTER_PROMPT


def test_worker_prompt_mentions_tools():
    assert "tool" in WORKER_SYSTEM.lower() or "read_file" in WORKER_SYSTEM
