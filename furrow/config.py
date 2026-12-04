from __future__ import annotations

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
    model_config = SettingsConfigDict(env_prefix="FURROW_", env_file=".env", extra="ignore")

    provider: Provider = Provider.ANTHROPIC
    model: str = Field(default="claude-sonnet-4-20250514", description="Default model for completions/chat")
    planner_model: str = Field(default="claude-3-5-haiku-20241022", description="Model for the planner")
    worker_model: str = Field(default="claude-3-5-sonnet-20241022", description="Model for the worker")
    tester_model: str = Field(default="claude-3-5-sonnet-20241022", description="Model for the tester")
    anthropic_api_key: str | None = Field(default=None, description="Anthropic API key")
    openai_api_key: str | None = Field(default=None, description="OpenAI API key")
    ollama_base_url: str = Field(default="http://localhost:11434", description="Ollama OpenAI-compatible base URL")
    max_parallel_tasks: int = Field(default=5, ge=1, le=50, description="Maximum concurrent worker tasks per wave")
    max_cycles: int = Field(default=0, ge=0, description="Maximum cycles to run (0 = unlimited)")
    workspace: Path = Field(default_factory=Path.cwd, description="Working directory for the agent")
    log_level: str = Field(default="INFO", description="Logging level")
    max_worker_iterations: int = Field(default=12, ge=1, le=100, description="Maximum tool-call iterations per worker task")
    max_retries: int = Field(default=3, ge=0, le=10, description="Retry attempts for transient LLM errors")
    max_task_retries: int = Field(default=1, ge=0, le=5, description="Times a failed task is retried before it is marked failed")
    request_timeout: float = Field(default=120.0, gt=0, le=600, description="Request timeout in seconds")
    command_timeout: float = Field(default=300.0, gt=0, le=3600, description="Timeout in seconds for a worker run_command")
    test_timeout: float = Field(default=600.0, gt=0, le=7200, description="Timeout in seconds for the test command")
    max_tokens: int = Field(default=4096, ge=1, le=100000, description="Max tokens for LLM completions")
    state_file: Path = Field(default=Path(".furrow/state.json"), description="State file path (relative to workspace)")
    test_command: str | None = Field(default=None, description="Explicit test command override")
    model_pricing: dict[str, ModelPricing] = Field(default_factory=dict, description="Model pricing overrides")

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
            valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
            upper = v.upper()
            if upper in valid_levels:
                return upper
        return "INFO"

    @field_validator("workspace", mode="before")
    @classmethod
    def _validate_workspace(cls, v: Any) -> Path:
        if isinstance(v, (str, Path)):
            return Path(v).expanduser().resolve()
        return Path.cwd()

    def state_path(self, workspace: Path | None = None) -> Path:
        """Absolute path of the run-state file: (workspace or self.workspace) / self.state_file"""
        base = Path(workspace) if workspace is not None else Path(self.workspace)
        return base / Path(self.state_file)

    def pricing_overrides(self) -> dict[str, ModelPricing]:
        """User-supplied price overrides that take precedence over the built-in table."""
        return dict(self.model_pricing)

    def validate_provider_keys(self) -> list[str]:
        """Validate that required API keys are set for the selected provider.
        
        Returns a list of warning messages (empty if all valid).
        """
        warnings = []
        if self.provider == Provider.ANTHROPIC and not self.anthropic_api_key:
            warnings.append("ANTHROPIC_API_KEY is not set but provider is 'anthropic'")
        elif self.provider == Provider.OPENAI and not self.openai_api_key:
            warnings.append("OPENAI_API_KEY is not set but provider is 'openai'")
        return warnings


settings = Settings()
