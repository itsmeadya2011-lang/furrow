from __future__ import annotations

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

    def validate_config(self) -> list[str]:
        """Validate the configuration and return a list of warnings/errors."""
        issues: list[str] = []

        # Check API keys
        if self.provider == Provider.ANTHROPIC:
            if not self.anthropic_api_key and not os.getenv("ANTHROPIC_API_KEY"):
                issues.append("ANTHROPIC_API_KEY is not set (required for anthropic provider)")
        elif self.provider == Provider.OPENAI:
            if not self.openai_api_key and not os.getenv("OPENAI_API_KEY"):
                issues.append("OPENAI_API_KEY is not set (required for openai provider)")
        elif self.provider == Provider.OLLAMA:
            # Ollama doesn't require an API key, but check base URL
            pass

        # Validate model names are non-empty
        if not self.model.strip():
            issues.append("Model name cannot be empty")
        if not self.planner_model.strip():
            issues.append("Planner model name cannot be empty")
        if not self.worker_model.strip():
            issues.append("Worker model name cannot be empty")
        if not self.tester_model.strip():
            issues.append("Tester model name cannot be empty")

        # Validate workspace exists
        if not self.workspace.exists():
            issues.append(f"Workspace path does not exist: {self.workspace}")
        elif not self.workspace.is_dir():
            issues.append(f"Workspace path is not a directory: {self.workspace}")

        # Validate state file parent directory is writable
        state_path = self.state_path()
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            issues.append(f"Cannot create state file directory: {e}")

        # Validate timeouts are reasonable
        if self.request_timeout > 3600:
            issues.append(f"request_timeout ({self.request_timeout}s) is very high (>1 hour)")
        if self.command_timeout > 3600:
            issues.append(f"command_timeout ({self.command_timeout}s) is very high (>1 hour)")
        if self.test_timeout > 7200:
            issues.append(f"test_timeout ({self.test_timeout}s) is very high (>2 hours)")

        return issues

    def get_effective_api_key(self) -> str | None:
        """Get the effective API key for the current provider."""
        if self.provider == Provider.ANTHROPIC:
            return self.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")
        elif self.provider == Provider.OPENAI:
            return self.openai_api_key or os.getenv("OPENAI_API_KEY")
        return None


settings = Settings()
