from __future__ import annotations

import logging
import math
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from furrow.costs import ModelPricing

# Bounds protect prompt/state size from malformed planner output.
MAX_TASK_ID_CHARS = 200
MAX_TASK_DESCRIPTION_CHARS = 5000
MAX_TASK_RESULT_CHARS = 10000
MAX_TASK_ERROR_CHARS = 10000
MAX_TASK_PATH_CHARS = 1000
MAX_TASK_FILES = 100
MAX_TASK_DEPENDENCIES = 100
MAX_TASK_FILES_CHANGED = 500
MAX_PLAN_TASKS = 100
MAX_PLAN_RATIONALE_CHARS = 5000


class Provider(str, Enum):
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    OLLAMA = "ollama"


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


class TaskModel(BaseModel):
    id: str
    description: str
    files: list[str] = Field(default_factory=list)
    dependencies: list[str] = Field(default_factory=list)
    status: str = "pending"
    result: str | None = None
    error: str | None = None
    attempts: int = 0
    started_at: str | None = None
    finished_at: str | None = None
    files_changed: list[str] = Field(default_factory=list)

    @field_validator("id", mode="before")
    @classmethod
    def _truncate_id(cls, v: Any) -> Any:
        if isinstance(v, str) and len(v) > MAX_TASK_ID_CHARS:
            return v[:MAX_TASK_ID_CHARS]
        return v

    @field_validator("description", mode="before")
    @classmethod
    def _truncate_description(cls, v: Any) -> Any:
        if isinstance(v, str) and len(v) > MAX_TASK_DESCRIPTION_CHARS:
            return v[:MAX_TASK_DESCRIPTION_CHARS]
        return v

    @field_validator("result", mode="before")
    @classmethod
    def _truncate_result(cls, v: Any) -> Any:
        if isinstance(v, str) and len(v) > MAX_TASK_RESULT_CHARS:
            return v[:MAX_TASK_RESULT_CHARS]
        return v

    @field_validator("error", mode="before")
    @classmethod
    def _truncate_error(cls, v: Any) -> Any:
        if isinstance(v, str) and len(v) > MAX_TASK_ERROR_CHARS:
            return v[:MAX_TASK_ERROR_CHARS]
        return v

    @field_validator("files", mode="before")
    @classmethod
    def _cap_and_truncate_files(cls, v: Any) -> Any:
        if not isinstance(v, (list, tuple)):
            return v
        out = []
        for item in v[:MAX_TASK_FILES]:
            if isinstance(item, str):
                if len(item) > MAX_TASK_PATH_CHARS:
                    out.append(item[:MAX_TASK_PATH_CHARS])
                else:
                    out.append(item)
        return out

    @field_validator("dependencies", mode="before")
    @classmethod
    def _cap_and_truncate_dependencies(cls, v: Any) -> Any:
        if not isinstance(v, (list, tuple)):
            return v
        out = []
        for item in v[:MAX_TASK_DEPENDENCIES]:
            if isinstance(item, str):
                if len(item) > MAX_TASK_PATH_CHARS:
                    out.append(item[:MAX_TASK_PATH_CHARS])
                else:
                    out.append(item)
        return out

    @field_validator("files_changed", mode="before")
    @classmethod
    def _cap_and_truncate_files_changed(cls, v: Any) -> Any:
        if not isinstance(v, (list, tuple)):
            return v
        out = []
        for item in v[:MAX_TASK_FILES_CHANGED]:
            if isinstance(item, str):
                if len(item) > MAX_TASK_PATH_CHARS:
                    out.append(item[:MAX_TASK_PATH_CHARS])
                else:
                    out.append(item)
        return out

    @field_validator("attempts", mode="before")
    @classmethod
    def _clamp_attempts(cls, v: Any) -> Any:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if v < 0:
                return 0
        return v

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_status(cls, v: Any) -> str:
        if not isinstance(v, str):
            logger = logging.getLogger(__name__)
            logger.warning("Task status is not a string (%s), defaulting to 'pending'", type(v).__name__)
            return "pending"
        known = {"pending", "running", "completed", "failed", "blocked", "skipped"}
        s = v.strip().lower()
        if s in known:
            return s
        logger = logging.getLogger(__name__)
        logger.warning("Unknown task status %r, defaulting to 'pending'", v)
        return "pending"


class Plan(BaseModel):
    tasks: list[TaskModel]
    rationale: str


class TestResult(BaseModel):
    __test__ = False
    passed: bool
    summary: str
    failures: list[str] = Field(default_factory=list)
    skipped: bool = False


class WorkerResult(BaseModel):
    summary: str = ""
    success: bool = True
    files_changed: list[str] = Field(default_factory=list)
    error: str | None = None
    iterations: int = 0


def _coerce_usage_int(value: Any) -> int:
    """Coerce a usage count to a non-negative int (0 on failure / non-finite / <= 0).

    Mirrors ``furrow.llm._usage_count``: ``float(value or 0)`` conversion, with
    type/value/overflow errors and non-finite or non-positive values yielding 0,
    and ``int()`` truncating any fractional part.
    """
    try:
        count = float(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 0
    if not math.isfinite(count) or count <= 0:
        return 0
    return int(count)


def _coerce_usage_float(value: Any) -> float:
    """Coerce a usage cost to a non-negative finite float (0 on failure).

    ``float(value or 0)`` conversion, with type/value/overflow errors and
    non-finite or negative values yielding 0.
    """
    try:
        cost = float(value or 0)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(cost) or cost < 0:
        return 0.0
    return cost


class Usage(BaseModel):
    """Token usage accumulated over one or more LLM calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    cost_usd: float = 0.0

    @field_validator("input_tokens", "output_tokens", "calls", mode="before")
    @classmethod
    def _coerce_int_fields(cls, v: Any) -> int:
        return _coerce_usage_int(v)

    @field_validator("cost_usd", mode="before")
    @classmethod
    def _coerce_cost_field(cls, v: Any) -> float:
        return _coerce_usage_float(v)

    @property
    def total_tokens(self) -> int:
        """Total tokens (input + output) across the counted calls."""
        return self.input_tokens + self.output_tokens

    def add(self, other: Usage) -> Usage:
        """Accumulate *other* into this usage and return self."""
        self.input_tokens = _coerce_usage_int(self.input_tokens)
        self.output_tokens = _coerce_usage_int(self.output_tokens)
        self.calls = _coerce_usage_int(self.calls)
        self.cost_usd = _coerce_usage_float(self.cost_usd)
        self.input_tokens += _coerce_usage_int(other.input_tokens)
        self.output_tokens += _coerce_usage_int(other.output_tokens)
        self.calls += _coerce_usage_int(other.calls)
        self.cost_usd += _coerce_usage_float(other.cost_usd)
        return self


class RunResult(BaseModel):
    passed: bool = False
    cycles: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    tasks_blocked: int = 0
    tests_run: int = 0
    summary: str = ""
    stopped_reason: str = ""
    skipped: bool = False
    usage: Usage = Field(default_factory=Usage)
    files_changed: list[str] = Field(default_factory=list)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FURROW_", env_file=".env")

    provider: Provider = Provider.ANTHROPIC
    model: str = "claude-sonnet-4-20250514"
    planner_model: str = "claude-3-5-haiku-20241022"
    worker_model: str = "claude-3-5-sonnet-20241022"
    tester_model: str = "claude-3-5-sonnet-20241022"
    anthropic_api_key: str | None = None
    openai_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434"
    max_parallel_tasks: int = Field(default=5, ge=1)
    max_cycles: int = Field(default=0, ge=0)
    workspace: Path = Field(default_factory=Path.cwd)
    log_level: str = "INFO"
    max_worker_iterations: int = Field(default=12, ge=1)
    max_retries: int = Field(default=3, ge=0)
    max_task_retries: int = Field(default=1, ge=0)
    request_timeout: float = Field(default=120.0, gt=0)
    command_timeout: float = Field(default=300.0, gt=0)
    test_timeout: float = Field(default=600.0, gt=0)
    max_tokens: int = Field(default=4096, ge=1)
    state_file: Path = Path(".furrow/state.json")
    test_command: str | None = None
    model_pricing: dict[str, ModelPricing] = Field(default_factory=dict)

    @field_validator("test_command", mode="before")
    @classmethod
    def _blank_test_command_is_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    def state_path(self, workspace: Path | None = None) -> Path:
        """Absolute path of the run-state file: (workspace or self.workspace) / self.state_file"""
        base = Path(workspace) if workspace is not None else Path(self.workspace)
        return base / Path(self.state_file)

    def pricing_overrides(self) -> dict[str, ModelPricing]:
        """User-supplied price overrides that take precedence over the built-in table."""
        return dict(self.model_pricing)


settings = Settings()
