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
    """Configuration settings for Furrow.

    All settings can be overridden via environment variables with the FURROW_ prefix
    (e.g., FURROW_MAX_CYCLES=10) or in a .env file.
    """
    model_config = SettingsConfigDict(env_prefix="FURROW_", env_file=".env")

    # LLM Provider & Models
    provider: Provider = Provider.ANTHROPIC
    """LLM provider to use: anthropic, openai, or ollama"""
    model: str = "claude-sonnet-4-20250514"
    """Default model for completions/chat"""
    planner_model: str = "claude-3-5-haiku-20241022"
    """Model for the planner agent"""
    worker_model: str = "claude-3-5-sonnet-20241022"
    """Model for the worker agent"""
    tester_model: str = "claude-3-5-sonnet-20241022"
    """Model for the tester agent"""

    # API Keys
    anthropic_api_key: str | None = None
    """Anthropic API key (or set ANTHROPIC_API_KEY env var)"""
    openai_api_key: str | None = None
    """OpenAI API key (or set OPENAI_API_KEY env var)"""
    ollama_base_url: str = "http://localhost:11434"
    """Ollama OpenAI-compatible base URL"""

    # Execution Limits
    max_parallel_tasks: int = Field(default=5, ge=1)
    """Maximum concurrent worker tasks per wave"""
    max_cycles: int = Field(default=0, ge=0)
    """Maximum number of cycles to run (0 = unlimited)"""
    max_worker_iterations: int = Field(default=12, ge=1)
    """Maximum tool-call iterations per worker task"""
    max_retries: int = Field(default=3, ge=0)
    """Retry attempts for transient LLM errors"""
    max_task_retries: int = Field(default=1, ge=0)
    """Times a failed task is retried before it is marked failed"""

    # Timeouts (seconds)
    request_timeout: float = Field(default=120.0, gt=0)
    """Request timeout for LLM API calls"""
    command_timeout: float = Field(default=300.0, gt=0)
    """Timeout for worker run_command executions"""
    test_timeout: float = Field(default=600.0, gt=0)
    """Timeout for the test command"""

    # Token Limits
    max_tokens: int = Field(default=4096, ge=1)
    """Max tokens for LLM completions"""

    # Paths & Commands
    workspace: Path = Field(default_factory=Path.cwd)
    """Project directory the agent works in"""
    state_file: Path = Path(".furrow/state.json")
    """State file path (relative to workspace)"""
    test_command: str | None = None
    """Explicit test command override (e.g., 'pytest -xvs')"""

    # Logging
    log_level: str = "INFO"
    """Logging level used by the CLI (honoured at startup)"""

    # Cost Estimation
    model_pricing: dict[str, ModelPricing] = Field(default_factory=dict)
    """JSON object mapping model ids to {"input_per_million": ..., "output_per_million": ...}"""

    # Feature Flags
    enable_web_ui: bool = True
    """Enable the web UI server"""
    auto_detect_tests: bool = True
    """Automatically detect test runner for the project"""
    fail_fast: bool = False
    """Stop on first task failure instead of continuing with other tasks"""

    @field_validator("test_command", mode="before")
    @classmethod
    def _blank_test_command_is_none(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return None
        return v

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, v: Any) -> str:
        if isinstance(v, str):
            return v.upper()
        return "INFO"

    def state_path(self, workspace: Path | None = None) -> Path:
        """Absolute path of the run-state file: (workspace or self.workspace) / self.state_file"""
        base = Path(workspace) if workspace is not None else Path(self.workspace)
        return base / Path(self.state_file)

    def pricing_overrides(self) -> dict[str, ModelPricing]:
        """User-supplied price overrides that take precedence over the built-in table."""
        return dict(self.model_pricing)


settings = Settings()
