from __future__ import annotations

import math
import os
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from furrow.costs import ModelPricing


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

    @field_validator("status", mode="before")
    @classmethod
    def _normalize_status(cls, v: Any) -> str:
        if not isinstance(v, str):
            return "pending"
        known = {"pending", "running", "completed", "failed", "blocked", "skipped"}
        s = v.strip().lower()
        if s in known:
            return s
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

    def require_api_key(self, provider: Provider | None = None) -> str | None:
        """Return the resolved API key for *provider* (default: ``self.provider``).

        Resolution mirrors ``LLMClient``: the settings field first, then the
        bare ``ANTHROPIC_API_KEY``/``OPENAI_API_KEY`` environment variable;
        blank values count as missing. Ollama needs no key and returns
        ``None``. Raises ``ValueError`` when no key is available.

        This is deliberately not a construction-time (``model_validator``)
        check: the module-level ``settings = Settings()`` runs at import
        time, and non-live uses (CLI help/status, the web UI, tests that
        inject fake clients) must keep working without keys. Live entry
        points should call this to fail fast instead of failing lazily on
        first provider use.
        """
        resolved = self.provider if provider is None else provider
        if resolved == Provider.OLLAMA:
            return None
        if resolved == Provider.ANTHROPIC:
            field_value, env_name = self.anthropic_api_key, "ANTHROPIC_API_KEY"
        elif resolved == Provider.OPENAI:
            field_value, env_name = self.openai_api_key, "OPENAI_API_KEY"
        else:  # pragma: no cover - pydantic restricts provider to the enum
            raise ValueError(f"unsupported provider: {resolved!r}")
        for candidate in (field_value, os.getenv(env_name)):
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        raise ValueError(f"{env_name} is not set")


settings = Settings()
