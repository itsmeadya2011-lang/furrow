from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator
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

    @model_validator(mode="after")
    def validate_dependencies_exist(self) -> "TaskModel":
        # Note: we can't fully validate dependencies here since we don't have access
        # to the full task list. This is validated at the Plan level.
        return self


class Plan(BaseModel):
    tasks: list[TaskModel]
    rationale: str

    @model_validator(mode="after")
    def validate_task_ids_and_deps(self) -> "Plan":
        task_ids = {t.id for t in self.tasks}
        if len(task_ids) != len(self.tasks):
            raise ValueError("Task IDs must be unique")
        for task in self.tasks:
            for dep in task.dependencies:
                if dep not in task_ids:
                    # Note: we don't raise here because dependencies can reference
                    # tasks from previous cycles that are not in this plan.
                    # The orchestrator handles cross-cycle dependency validation.
                    pass
        return self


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


class Usage(BaseModel):
    """Token usage accumulated over one or more LLM calls."""

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        """Total tokens (input + output) across the counted calls."""
        return self.input_tokens + self.output_tokens

    def add(self, other: Usage) -> Usage:
        """Accumulate *other* into this usage and return self."""
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.calls += other.calls
        self.cost_usd += other.cost_usd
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
    # Cost budget controls
    max_cost_usd: float = Field(default=0.0, ge=0, description="Maximum cost in USD for a run (0 = unlimited)")
    cost_warning_threshold_usd: float = Field(default=0.0, ge=0, description="Emit warning when cost exceeds this threshold (0 = disabled)")

    @field_validator("test_command", mode="before")
    @classmethod
    def _blank_test_command_is_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("log_level", mode="before")
    @classmethod
    def _validate_log_level(cls, v: Any) -> str:
        if not isinstance(v, str):
            return "INFO"
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if v.upper() in valid:
            return v.upper()
        raise ValueError(f"log_level must be one of {sorted(valid)}")

    @field_validator("ollama_base_url", mode="before")
    @classmethod
    def _validate_ollama_base_url(cls, v: Any) -> str:
        if not isinstance(v, str):
            return "http://localhost:11434"
        v = v.rstrip("/")
        if not v.startswith(("http://", "https://")):
            raise ValueError("ollama_base_url must start with http:// or https://")
        return v

    @field_validator("state_file", mode="before")
    @classmethod
    def _validate_state_file(cls, v: Any) -> Path:
        if isinstance(v, str):
            v = Path(v)
        if not isinstance(v, Path):
            raise ValueError("state_file must be a path")
        # Ensure it's a relative path (security: no absolute paths)
        if v.is_absolute():
            raise ValueError("state_file must be a relative path")
        return v

    @model_validator(mode="after")
    def validate_provider_keys(self) -> "Settings":
        # Validation moved to LLMClient creation time to allow settings
        # instantiation without API keys (e.g., for testing, CLI help, etc.)
        return self

    def state_path(self, workspace: Path | None = None) -> Path:
        """Absolute path of the run-state file: (workspace or self.workspace) / self.state_file"""
        base = Path(workspace) if workspace is not None else Path(self.workspace)
        return base / Path(self.state_file)

    def pricing_overrides(self) -> dict[str, ModelPricing]:
        """User-supplied price overrides that take precedence over the built-in table."""
        return dict(self.model_pricing)


settings = Settings()
