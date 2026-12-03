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
    max_parallel_tasks: int = Field(default=5, ge=1, le=20)
    max_cycles: int = Field(default=0, ge=0, le=1000)
    workspace: Path = Field(default_factory=Path.cwd)
    log_level: str = "INFO"
    max_worker_iterations: int = Field(default=12, ge=1, le=50)
    max_retries: int = Field(default=3, ge=0, le=10)
    max_task_retries: int = Field(default=1, ge=0, le=5)
    request_timeout: float = Field(default=120.0, gt=0, le=600)
    command_timeout: float = Field(default=300.0, gt=0, le=3600)
    test_timeout: float = Field(default=600.0, gt=0, le=7200)
    max_tokens: int = Field(default=4096, ge=1, le=100000)
    state_file: Path = Path(".furrow/state.json")
    test_command: str | None = None
    model_pricing: dict[str, ModelPricing] = Field(default_factory=dict)

    # Cost control
    max_cost_usd: float = Field(default=0.0, ge=0.0, description="Maximum total cost in USD (0 = unlimited)")
    max_tokens_total: int = Field(default=0, ge=0, description="Maximum total tokens (0 = unlimited)")

    # Web server
    web_host: str = Field(default="127.0.0.1", description="Web server host")
    web_port: int = Field(default=8000, ge=1, le=65535, description="Web server port")

    @field_validator("test_command", mode="before")
    @classmethod
    def _blank_test_command_is_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("log_level", mode="before")
    @classmethod
    def _validate_log_level(cls, v: Any) -> str:
        if isinstance(v, str):
            level = v.strip().upper()
            if level in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
                return level
        return "INFO"

    @field_validator("provider", mode="before")
    @classmethod
    def _validate_provider(cls, v: Any) -> Provider:
        if isinstance(v, str):
            try:
                return Provider(v.strip().lower())
            except ValueError:
                pass
        return Provider.ANTHROPIC

    @field_validator("workspace", mode="before")
    @classmethod
    def _validate_workspace(cls, v: Any) -> Path:
        if isinstance(v, str):
            path = Path(v).expanduser().resolve()
            if not path.exists():
                path.mkdir(parents=True, exist_ok=True)
            return path
        if isinstance(v, Path):
            return v.expanduser().resolve()
        return Path.cwd()

    @field_validator("ollama_base_url", mode="before")
    @classmethod
    def _validate_ollama_url(cls, v: Any) -> str:
        if isinstance(v, str):
            url = v.strip().rstrip("/")
            if url:
                return url
        return "http://localhost:11434"

    def state_path(self, workspace: Path | None = None) -> Path:
        """Absolute path of the run-state file: (workspace or self.workspace) / self.state_file"""
        base = Path(workspace) if workspace is not None else Path(self.workspace)
        return base / Path(self.state_file)

    def pricing_overrides(self) -> dict[str, ModelPricing]:
        """User-supplied price overrides that take precedence over the built-in table."""
        return dict(self.model_pricing)

    def validate_api_keys(self) -> list[str]:
        """Validate that required API keys are present for the selected provider.
        Returns a list of missing/invalid key messages.
        """
        errors = []
        if self.provider == Provider.ANTHROPIC:
            if not self.anthropic_api_key and not os.getenv("ANTHROPIC_API_KEY"):
                errors.append("ANTHROPIC_API_KEY is not set (required for Anthropic provider)")
        elif self.provider == Provider.OPENAI:
            if not self.openai_api_key and not os.getenv("OPENAI_API_KEY"):
                errors.append("OPENAI_API_KEY is not set (required for OpenAI provider)")
        elif self.provider == Provider.OLLAMA:
            # Ollama doesn't require an API key
            pass
        return errors

    def get_effective_model(self, role: str) -> str:
        """Get the effective model for a specific role (planner/worker/tester)."""
        model_map = {
            "planner": self.planner_model,
            "worker": self.worker_model,
            "tester": self.tester_model,
        }
        return model_map.get(role, self.model)


settings = Settings()
