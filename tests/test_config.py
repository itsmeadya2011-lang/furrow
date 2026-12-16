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


def _clear_api_key_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "FURROW_ANTHROPIC_API_KEY",
        "FURROW_OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)


def test_settings_constructs_without_api_key(monkeypatch: pytest.MonkeyPatch):
    # Construction (incl. the import-time global) must not require a key:
    # non-live uses (CLI help/status, web, tests) rely on this.
    _clear_api_key_env(monkeypatch)
    s = Settings(_env_file=None)
    assert s.provider == Provider.ANTHROPIC
    assert s.anthropic_api_key is None


def test_require_api_key_missing_raises(monkeypatch: pytest.MonkeyPatch):
    _clear_api_key_env(monkeypatch)
    s = Settings(_env_file=None, provider=Provider.ANTHROPIC)
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY is not set"):
        s.require_api_key()

    s_openai = Settings(_env_file=None, provider=Provider.OPENAI)
    with pytest.raises(ValueError, match="OPENAI_API_KEY is not set"):
        s_openai.require_api_key()


def test_require_api_key_field_wins_over_env(monkeypatch: pytest.MonkeyPatch):
    _clear_api_key_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    s = Settings(
        _env_file=None, provider=Provider.ANTHROPIC, anthropic_api_key="field-key"
    )
    assert s.require_api_key() == "field-key"


def test_require_api_key_falls_back_to_bare_env(monkeypatch: pytest.MonkeyPatch):
    _clear_api_key_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "env-openai-key")
    s = Settings(_env_file=None, provider=Provider.OPENAI)
    assert s.require_api_key() == "env-openai-key"


def test_require_api_key_blank_field_falls_through_to_env(
    monkeypatch: pytest.MonkeyPatch,
):
    _clear_api_key_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key")
    s = Settings(
        _env_file=None, provider=Provider.ANTHROPIC, anthropic_api_key="   "
    )
    assert s.require_api_key() == "env-key"


def test_require_api_key_blank_counts_as_missing(monkeypatch: pytest.MonkeyPatch):
    _clear_api_key_env(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "  ")
    s = Settings(
        _env_file=None, provider=Provider.OPENAI, openai_api_key=""
    )
    with pytest.raises(ValueError, match="OPENAI_API_KEY is not set"):
        s.require_api_key()


def test_require_api_key_wrong_provider_key_does_not_satisfy(
    monkeypatch: pytest.MonkeyPatch,
):
    _clear_api_key_env(monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-anthropic-key")
    s = Settings(
        _env_file=None,
        provider=Provider.OPENAI,
        anthropic_api_key="field-anthropic-key",
    )
    with pytest.raises(ValueError, match="OPENAI_API_KEY is not set"):
        s.require_api_key()


def test_require_api_key_ollama_needs_no_key(monkeypatch: pytest.MonkeyPatch):
    _clear_api_key_env(monkeypatch)
    s = Settings(_env_file=None, provider=Provider.OLLAMA)
    assert s.require_api_key() is None


def test_require_api_key_explicit_provider_argument(
    monkeypatch: pytest.MonkeyPatch,
):
    # LLMClient's per-provider properties resolve their own provider's key.
    _clear_api_key_env(monkeypatch)
    s = Settings(
        _env_file=None, provider=Provider.ANTHROPIC, anthropic_api_key="field-key"
    )
    assert s.require_api_key(Provider.ANTHROPIC) == "field-key"
    with pytest.raises(ValueError, match="OPENAI_API_KEY is not set"):
        s.require_api_key(Provider.OPENAI)

