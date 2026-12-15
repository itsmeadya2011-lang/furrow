from __future__ import annotations

from pathlib import Path

import pytest

from furrow.config import (
    Plan,
    Provider,
    RunResult,
    Settings,
    TaskModel,
    TaskStatus,
    TestResult,
    WorkerResult,
)
from furrow.costs import ModelPricing


def test_task_model_defaults():
    t = TaskModel(id="1", description="d")
    assert t.status == "pending"
    assert t.attempts == 0
    assert t.error is None
    assert t.files == []
    assert t.dependencies == []
    assert t.result is None
    assert t.started_at is None
    assert t.finished_at is None


def test_task_status_enum():
    assert TaskStatus.PENDING == "pending"
    assert TaskStatus.RUNNING == "running"
    assert TaskStatus.COMPLETED == "completed"
    assert TaskStatus.FAILED == "failed"
    assert TaskStatus.BLOCKED == "blocked"
    assert TaskStatus.SKIPPED == "skipped"


def test_worker_result_defaults():
    w = WorkerResult()
    assert w.summary == ""
    assert w.success is True
    assert w.files_changed == []
    assert w.error is None
    assert w.iterations == 0


def test_run_result_defaults():
    r = RunResult()
    assert r.passed is False
    assert r.cycles == 0
    assert r.tasks_completed == 0
    assert r.tasks_failed == 0
    assert r.summary == ""
    assert r.stopped_reason == ""
    assert r.skipped is False


def test_plan_and_test_result_still_work():
    p = Plan(tasks=[TaskModel(id="1", description="do thing")], rationale="ok")
    assert p.tasks[0].description == "do thing"
    assert p.rationale == "ok"

    tr = TestResult(passed=True, summary="ok", failures=[])
    assert tr.passed is True
    assert tr.summary == "ok"
    assert tr.failures == []


def test_settings_state_path_absolute_workspace():
    s = Settings()
    assert s.state_path(Path("/tmp/ws")) == Path("/tmp/ws/.furrow/state.json")


def test_settings_state_path_custom_state_file():
    s = Settings(state_file=Path("custom/state.json"))
    assert s.state_path(Path("/tmp/ws")) == Path("/tmp/ws/custom/state.json")


def test_settings_state_path_no_argument_uses_workspace():
    s = Settings(workspace=Path("/my/workspace"))
    assert s.state_path() == Path("/my/workspace/.furrow/state.json")


def test_test_result_not_collected_by_pytest():
    assert TestResult.__test__ is False
    assert set(TestResult.model_fields) == {"passed", "summary", "failures", "skipped"}


def test_skipped_defaults():
    tr = TestResult(passed=True, summary="ok")
    assert tr.skipped is False
    r = RunResult()
    assert r.skipped is False


def test_skipped_can_be_set():
    tr = TestResult(passed=True, summary="ok", skipped=True)
    assert tr.skipped is True
    r = RunResult(passed=True, skipped=True)
    assert r.skipped is True


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FURROW_MAX_CYCLES", "7")
    s = Settings(_env_file=None)
    assert s.max_cycles == 7


def test_settings_provider_default():
    s = Settings()
    assert s.provider == Provider.ANTHROPIC


def test_run_result_new_defaults():
    r = RunResult()
    assert r.tasks_blocked == 0
    assert r.tests_run == 0


def test_settings_new_timeouts_defaults():
    s = Settings()
    assert s.command_timeout == 300.0
    assert s.test_timeout == 600.0


def test_runstate_has_tests_run_field_defaulting_to_zero():
    from furrow.core.state import RunState

    state = RunState()
    assert state.tests_run == 0


def test_unknown_status_normalized_and_plan_parsing_succeeds():
    from furrow.agents.parsing import parse_plan

    data = {
        "rationale": "r",
        "tasks": [{"id": "t1", "description": "d", "status": "UNKNOWN"}],
    }
    plan = parse_plan(__import__("json").dumps(data))
    assert plan.tasks[0].status == "pending"


def test_null_status_becomes_pending():
    t = TaskModel(id="1", description="d", status=None)
    assert t.status == "pending"


def test_non_string_status_becomes_pending():
    t = TaskModel(id="1", description="d", status=123)
    assert t.status == "pending"


def test_null_status_in_plan_becomes_pending():
    import json

    from furrow.agents.parsing import parse_plan

    data = {"rationale": "r", "tasks": [{"id": "t1", "description": "d", "status": None}]}
    plan = parse_plan(json.dumps(data))
    assert plan.tasks[0].status == "pending"


def test_numeric_settings_reject_invalid_values():
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Settings(max_parallel_tasks=0)
    with pytest.raises(ValidationError):
        Settings(max_worker_iterations=0)
    with pytest.raises(ValidationError):
        Settings(max_tokens=0)
    with pytest.raises(ValidationError):
        Settings(request_timeout=0)
    with pytest.raises(ValidationError):
        Settings(command_timeout=0)
    with pytest.raises(ValidationError):
        Settings(test_timeout=0)
    with pytest.raises(ValidationError):
        Settings(max_cycles=-1)
    with pytest.raises(ValidationError):
        Settings(max_retries=-1)
    with pytest.raises(ValidationError):
        Settings(max_task_retries=-1)


def test_numeric_settings_allow_valid_bounds():
    s = Settings(
        max_parallel_tasks=1,
        max_cycles=0,
        max_retries=0,
        max_task_retries=0,
        max_worker_iterations=1,
        max_tokens=1,
        request_timeout=0.001,
        command_timeout=0.001,
        test_timeout=0.001,
    )
    assert s.max_cycles == 0
    assert s.max_retries == 0
    assert s.max_task_retries == 0


def test_usage_cost_usd_defaults_to_zero():
    from furrow.config import Usage

    u = Usage()
    assert u.cost_usd == 0.0
    assert u.total_tokens == 0


def test_usage_add_accumulates_cost_usd():
    from furrow.config import Usage

    a = Usage(input_tokens=10, output_tokens=5, calls=2, cost_usd=0.25)
    b = Usage(input_tokens=3, output_tokens=7, calls=1, cost_usd=0.75)
    result = a.add(b)
    assert result is a
    assert a.cost_usd == 1.0
    assert a.input_tokens == 13
    assert a.output_tokens == 12
    assert a.calls == 3
    assert a.total_tokens == 25


def test_settings_model_pricing_defaults_to_empty(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("FURROW_MODEL_PRICING", raising=False)
    s = Settings(_env_file=None)
    assert s.model_pricing == {}
    assert s.pricing_overrides() == {}


def test_settings_accepts_model_pricing_as_a_dict():
    s = Settings(
        model_pricing={
            "my-model": ModelPricing(input_per_million=1.0, output_per_million=2.0)
        }
    )
    assert s.model_pricing["my-model"].input_per_million == 1.0
    assert s.model_pricing["my-model"].output_per_million == 2.0
    assert s.pricing_overrides() == {
        "my-model": ModelPricing(input_per_million=1.0, output_per_million=2.0)
    }


def test_settings_accepts_model_pricing_as_a_plain_dict():
    s = Settings(
        model_pricing={"my-model": {"input_per_million": 1.0, "output_per_million": 2.0}}
    )
    assert s.model_pricing["my-model"].input_per_million == 1.0
    assert s.model_pricing["my-model"].output_per_million == 2.0


def test_settings_reads_model_pricing_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(
        "FURROW_MODEL_PRICING",
        '{"my-model":{"input_per_million":1.0,"output_per_million":2.0}}',
    )
    s = Settings(_env_file=None)
    assert s.model_pricing["my-model"].input_per_million == 1.0
    assert s.model_pricing["my-model"].output_per_million == 2.0
    assert s.pricing_overrides() == {
        "my-model": ModelPricing(input_per_million=1.0, output_per_million=2.0)
    }


def test_pricing_overrides_returns_a_copy():
    s = Settings(
        model_pricing={
            "my-model": ModelPricing(input_per_million=1.0, output_per_million=2.0)
        }
    )
    overrides = s.pricing_overrides()
    overrides["my-model"] = ModelPricing(input_per_million=9.0, output_per_million=9.0)
    assert s.model_pricing["my-model"].input_per_million == 1.0


def test_settings_test_command_default_none():
    s = Settings()
    assert s.test_command is None


def test_settings_test_command_explicit_value():
    s = Settings(test_command="pytest -x")
    assert s.test_command == "pytest -x"


def test_settings_test_command_env_override(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FURROW_TEST_COMMAND", "pytest --cov")
    s = Settings(_env_file=None)
    assert s.test_command == "pytest --cov"


def test_settings_test_command_whitespace_becomes_none():
    assert Settings(test_command="   ").test_command is None


def test_settings_test_command_empty_becomes_none():
    assert Settings(test_command="").test_command is None


def test_settings_test_command_non_blank_preserved_verbatim():
    assert Settings(test_command="pytest -q").test_command == "pytest -q"


def test_usage_coerces_non_finite_negative_and_strings_to_zero() -> None:
    from furrow.config import Usage

    u = Usage(
        input_tokens=float("inf"),
        output_tokens=float("nan"),
        calls=-5,
        cost_usd="abc",
    )
    assert u.input_tokens == 0
    assert u.output_tokens == 0
    assert u.calls == 0
    assert u.cost_usd == 0.0


def test_usage_truncates_fractional_int_fields() -> None:
    from furrow.config import Usage

    u = Usage(input_tokens=2.9, output_tokens=3.1, calls=1.9)
    assert u.input_tokens == 2
    assert u.output_tokens == 3
    assert u.calls == 1


def test_usage_negative_cost_usd_clamped_to_zero() -> None:
    from furrow.config import Usage

    u = Usage(cost_usd=-5.0)
    assert u.cost_usd == 0.0


def test_usage_add_coerces_inf_operand() -> None:
    from furrow.config import Usage

    a = Usage(input_tokens=10, cost_usd=0.5)
    b = Usage(input_tokens=float("inf"), cost_usd=float("nan"))
    result = a.add(b)
    assert result is a
    assert a.input_tokens == 10
    assert a.cost_usd == 0.5


def test_usage_negative_tokens_still_constructs_estimate_zero() -> None:
    from furrow.config import Usage
    from furrow.costs import estimate_cost

    u = Usage(input_tokens=-1000, output_tokens=-500, calls=1)
    assert estimate_cost("gpt-4o", u) == 0.0


def test_task_model_truncates_id():
    from furrow.config import MAX_TASK_ID_CHARS, TaskModel

    long_id = "x" * (MAX_TASK_ID_CHARS + 50)
    t = TaskModel(id=long_id, description="d")
    assert len(t.id) == MAX_TASK_ID_CHARS
    assert t.id == "x" * MAX_TASK_ID_CHARS


def test_task_model_truncates_description():
    from furrow.config import MAX_TASK_DESCRIPTION_CHARS, TaskModel

    long_desc = "y" * (MAX_TASK_DESCRIPTION_CHARS + 100)
    t = TaskModel(id="1", description=long_desc)
    assert len(t.description) == MAX_TASK_DESCRIPTION_CHARS
    assert t.description == "y" * MAX_TASK_DESCRIPTION_CHARS


def test_task_model_truncates_result_and_error():
    from furrow.config import MAX_TASK_RESULT_CHARS, MAX_TASK_ERROR_CHARS, TaskModel

    long_result = "r" * (MAX_TASK_RESULT_CHARS + 100)
    long_error = "e" * (MAX_TASK_ERROR_CHARS + 100)
    t = TaskModel(id="1", description="d", result=long_result, error=long_error)
    assert len(t.result) == MAX_TASK_RESULT_CHARS
    assert len(t.error) == MAX_TASK_ERROR_CHARS


def test_task_model_caps_files_and_truncates_paths():
    from furrow.config import MAX_TASK_FILES, MAX_TASK_PATH_CHARS, TaskModel

    long_path = "a/" + "b/" * 200 + "file.py"  # > 1000 chars
    files = [f"file{i}.py" for i in range(MAX_TASK_FILES + 20)]
    files[0] = long_path
    t = TaskModel(id="1", description="d", files=files)
    assert len(t.files) == MAX_TASK_FILES
    assert len(t.files[0]) == MAX_TASK_PATH_CHARS


def test_task_model_drops_non_string_files():
    from furrow.config import MAX_TASK_FILES, TaskModel

    files = ["valid.py", 123, None, {"bad": "dict"}, "also_valid.py"]
    t = TaskModel(id="1", description="d", files=files)
    assert t.files == ["valid.py", "also_valid.py"]
    assert len(t.files) == 2


def test_task_model_caps_dependencies():
    from furrow.config import MAX_TASK_DEPENDENCIES, TaskModel

    deps = [f"t{i}" for i in range(MAX_TASK_DEPENDENCIES + 10)]
    t = TaskModel(id="1", description="d", dependencies=deps)
    assert len(t.dependencies) == MAX_TASK_DEPENDENCIES


def test_task_model_caps_files_changed():
    from furrow.config import MAX_TASK_FILES_CHANGED, TaskModel

    files = [f"changed{i}.py" for i in range(MAX_TASK_FILES_CHANGED + 10)]
    t = TaskModel(id="1", description="d", files_changed=files)
    assert len(t.files_changed) == MAX_TASK_FILES_CHANGED


def test_task_model_clamps_negative_attempts():
    from furrow.config import TaskModel

    t = TaskModel(id="1", description="d", attempts=-5)
    assert t.attempts == 0


def test_task_model_unknown_status_logs_warning(caplog):
    import logging
    from furrow.config import TaskModel

    with caplog.at_level(logging.WARNING, logger="furrow.config"):
        t = TaskModel(id="1", description="d", status="UNKNOWN_STATUS")
    assert t.status == "pending"
    assert any("Unknown task status" in r.message for r in caplog.records)


def test_task_model_non_string_status_logs_warning(caplog):
    import logging
    from furrow.config import TaskModel

    with caplog.at_level(logging.WARNING, logger="furrow.config"):
        t = TaskModel(id="1", description="d", status=123)
    assert t.status == "pending"
    assert any("not a string" in r.message for r in caplog.records)

