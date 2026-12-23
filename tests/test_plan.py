"""Tests for the `furrow plan` command (plan-only mode)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from furrow.cli.main import main
from furrow.config import Plan, TaskModel


class FakePlannerAgent:
    """Stand-in for the real planner: returns a configured plan."""

    plan_result: Plan | None = None
    error: BaseException | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    async def plan(self, goal: str, context: str = "") -> Plan:
        if FakePlannerAgent.error is not None:
            raise FakePlannerAgent.error
        assert FakePlannerAgent.plan_result is not None
        return FakePlannerAgent.plan_result


@pytest.fixture
def fake_planner(monkeypatch: pytest.MonkeyPatch) -> type[FakePlannerAgent]:
    FakePlannerAgent.plan_result = None
    FakePlannerAgent.error = None
    monkeypatch.setattr("furrow.cli.main.PlannerAgent", FakePlannerAgent)

    async def _noop_release(client: Any) -> None:
        return None

    monkeypatch.setattr("furrow.cli.main.release_client", _noop_release)
    return FakePlannerAgent


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_plan_prints_tasks_and_exits_0(
    runner: CliRunner, fake_planner: type[FakePlannerAgent]
) -> None:
    FakePlannerAgent.plan_result = Plan(
        tasks=[
            TaskModel(id="1", description="do a", files=["a.py"]),
            TaskModel(id="2", description="do b", dependencies=["1"]),
        ],
        rationale="two steps",
    )

    result = runner.invoke(main, ["plan", "build a thing"])

    assert result.exit_code == 0
    assert "Plan" in result.output
    assert "do a" in result.output
    assert "depends on: 1" in result.output
    assert "Plan is executable." in result.output


def test_plan_json_output_is_valid_json(
    runner: CliRunner, fake_planner: type[FakePlannerAgent]
) -> None:
    FakePlannerAgent.plan_result = Plan(
        tasks=[TaskModel(id="1", description="do a")],
        rationale="one step",
    )

    result = runner.invoke(main, ["plan", "build a thing", "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["goal"] == "build a thing"
    assert payload["valid"] is True
    assert payload["problem"] is None
    assert [t["id"] for t in payload["tasks"]] == ["1"]


def test_plan_rejects_dependency_cycle(
    runner: CliRunner, fake_planner: type[FakePlannerAgent]
) -> None:
    FakePlannerAgent.plan_result = Plan(
        tasks=[
            TaskModel(id="1", description="a", dependencies=["2"]),
            TaskModel(id="2", description="b", dependencies=["1"]),
        ],
        rationale="cycle",
    )

    result = runner.invoke(main, ["plan", "build a thing", "--json"])

    assert result.exit_code == 1
    payload = json.loads(result.output)
    assert payload["valid"] is False
    assert payload["problem"] is not None
    assert "dependency cycle" in payload["problem"]


def test_plan_rejects_duplicate_ids(
    runner: CliRunner, fake_planner: type[FakePlannerAgent]
) -> None:
    FakePlannerAgent.plan_result = Plan(
        tasks=[
            TaskModel(id="1", description="a"),
            TaskModel(id="1", description="b"),
        ],
        rationale="dup",
    )

    result = runner.invoke(main, ["plan", "build a thing"])

    assert result.exit_code == 1
    assert "Plan rejected" in result.output
    assert "duplicate task ids" in result.output


def test_plan_prompts_for_goal(
    runner: CliRunner, fake_planner: type[FakePlannerAgent]
) -> None:
    FakePlannerAgent.plan_result = Plan(tasks=[], rationale="none")

    result = runner.invoke(main, ["plan"], input="build a thing\n")

    assert "Enter your goal for Furrow" in result.output


def test_plan_blank_goal_exits_with_error(
    runner: CliRunner, fake_planner: type[FakePlannerAgent]
) -> None:
    result = runner.invoke(main, ["plan", "   "])

    assert result.exit_code == 1
    assert "Goal cannot be empty." in result.output


def test_plan_reports_planning_failure(
    runner: CliRunner, fake_planner: type[FakePlannerAgent]
) -> None:
    FakePlannerAgent.error = RuntimeError("boom")

    result = runner.invoke(main, ["plan", "build a thing"])

    assert result.exit_code == 1
    assert "Furrow failed:" in result.output
    assert "boom" in result.output


def test_plan_uses_workspace_settings(
    runner: CliRunner, fake_planner: type[FakePlannerAgent], tmp_path: Path
) -> None:
    FakePlannerAgent.plan_result = Plan(tasks=[], rationale="none")

    result = runner.invoke(main, ["plan", "build a thing", "--workspace", str(tmp_path)])

    assert result.exit_code == 0


def test_plan_model_propagates(
    runner: CliRunner, fake_planner: type[FakePlannerAgent]
) -> None:
    FakePlannerAgent.plan_result = Plan(tasks=[], rationale="none")

    result = runner.invoke(main, ["plan", "build a thing", "--model", "test-model"])

    assert result.exit_code == 0
