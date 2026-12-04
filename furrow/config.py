from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from furrow.costs import ModelPricing


class Provider(str, Enum):
    """Supported LLM providers."""

    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    OLLAMA = "ollama"


class TaskStatus(str, Enum):
    """Possible states of a task in the orchestration loop."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


class TaskModel(BaseModel):
    """A single task in the execution plan.

    Attributes:
        id: Unique identifier for the task (e.g., "1", "2a").
        description: Human-readable description of what the task should accomplish.
        files: List of file paths the task is expected to touch.
        dependencies: List of task IDs that must complete before this task can run.
        status: Current status of the task (see TaskStatus).
        result: Summary of what the task accomplished (set on completion).
        error: Error message if the task failed.
        attempts: Number of times this task has been attempted.
        started_at: ISO timestamp when the task started.
        finished_at: ISO timestamp when the task finished.
        files_changed: List of files actually modified during execution.
    """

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
    """An execution plan produced by the planner.

    Attributes:
        tasks: List of tasks to execute in this cycle.
        rationale: Human-readable explanation of the planning decision.
    """

    tasks: list[TaskModel]
    rationale: str


class TestResult(BaseModel):
    """Result of a test run.

    Attributes:
        passed: Whether the tests passed.
        summary: Human-readable summary of the test run.
        failures: List of failure descriptions.
        skipped: Whether the test run was skipped (e.g., no test runner found).
    """

    __test__ = False
    passed: bool
    summary: str
    failures: list[str] = Field(default_factory=list)
    skipped: bool = False


class WorkerResult(BaseModel):
    """Result of a worker agent execution.

    Attributes:
        summary: Human-readable summary of what was done.
        success: Whether the task completed successfully.
        files_changed: List of file paths that were modified.
        error: Error message if the task failed.
        iterations: Number of LLM interaction rounds used.
    """

    summary: str = ""
    success: bool = True
    files_changed: list[str] = Field(default_factory=list)
    error: str | None = None
    iterations: int = 0


class Usage(BaseModel):
    """Token usage accumulated over one or more LLM calls.

    Attributes:
        input_tokens: Number of input tokens consumed.
        output_tokens: Number of output tokens generated.
        calls: Number of LLM API calls made.
        cost_usd: Estimated cost in USD.
    """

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
    """Final result of an orchestrator run.

    Attributes:
        passed: Whether the final test run passed.
        cycles: Number of orchestration cycles executed.
        tasks_completed: Number of tasks that completed successfully.
        tasks_failed: Number of tasks that failed.
        tasks_blocked: Number of tasks that were blocked by failed dependencies.
        tests_run: Number of test runs executed.
        summary: Human-readable summary of the run outcome.
        stopped_reason: Reason why the run stopped.
        skipped: Whether tests were skipped (no test runner detected).
        usage: Aggregated token usage and cost.
        files_changed: List of all files modified during the run.
    """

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
    """Global configuration for Furrow.

    All settings can be overridden via environment variables with the FURROW_ prefix
    (e.g., FURROW_MAX_CYCLES=10) or via a .env file.

    Attributes:
        provider: LLM provider to use.
        model: Default model for general LLM calls.
        planner_model: Model for the planner agent.
        worker_model: Model for the worker agent.
        tester_model: Model for the tester agent.
        anthropic_api_key: Anthropic API key (or set ANTHROPIC_API_KEY env var).
        openai_api_key: OpenAI API key (or set OPENAI_API_KEY env var).
        ollama_base_url: Base URL for Ollama API.
        max_parallel_tasks: Maximum number of tasks to run concurrently.
        max_cycles: Maximum number of orchestration cycles (0 = unlimited).
        workspace: Working directory for the agent.
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR).
        max_worker_iterations: Maximum LLM interaction rounds per task.
        max_retries: Maximum retries for LLM API calls.
        max_task_retries: Maximum retries for a failed task.
        request_timeout: Timeout for LLM API requests in seconds.
        command_timeout: Timeout for shell commands in seconds.
        test_timeout: Timeout for test command in seconds.
        max_tokens: Maximum tokens per LLM response.
        state_file: Path to the state file (relative to workspace).
        test_command: Explicit test command override (auto-detected if not set).
        model_pricing: Custom model pricing overrides.
        max_cost_usd: Maximum cost budget for the run in USD (0 = unlimited).
    """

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
    max_cost_usd: float = Field(default=0.0, ge=0.0, description="Maximum cost in USD for the entire run (0 = unlimited)")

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
