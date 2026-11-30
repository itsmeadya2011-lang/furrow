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
    """Valid task statuses in the orchestration loop."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"
    SKIPPED = "skipped"


class TaskModel(BaseModel):
    """A single task in the execution plan.

    Attributes:
        id: Unique identifier for the task.
        description: Human-readable description of what the task does.
        files: List of file paths the task is expected to modify.
        dependencies: Task IDs that must complete before this task can run.
        status: Current status of the task (validated against TaskStatus values).
        result: Summary of what the task accomplished (on success).
        error: Error message if the task failed.
        attempts: Number of times this task has been attempted.
        started_at: ISO timestamp when the task started running.
        finished_at: ISO timestamp when the task finished.
        files_changed: Files actually modified during execution (accumulated across retries).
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
        """Normalize status to a known TaskStatus value."""
        if not isinstance(v, str):
            return "pending"
        known = {"pending", "running", "completed", "failed", "blocked", "skipped"}
        s = v.strip().lower()
        if s in known:
            return s
        return "pending"


class Plan(BaseModel):
    """A plan produced by the planner agent.

    Attributes:
        tasks: List of tasks to execute in this cycle.
        rationale: The planner's reasoning for this plan.
    """
    tasks: list[TaskModel]
    rationale: str


class TestResult(BaseModel):
    """Result of running the test suite.

    Attributes:
        passed: Whether the tests passed (exit code 0 and no failures detected).
        summary: Human-readable summary of the test run.
        failures: List of failure descriptions extracted from test output.
        skipped: True when no test runner was detected for the project.
    """
    __test__ = False  # Prevent pytest from collecting this as a test class
    passed: bool
    summary: str
    failures: list[str] = Field(default_factory=list)
    skipped: bool = False


class WorkerResult(BaseModel):
    """Result of a single worker task execution.

    Attributes:
        summary: Brief description of what was done.
        success: Whether the task completed successfully.
        files_changed: Files modified during this task execution.
        error: Error message if the task failed.
        iterations: Number of tool-call iterations the worker performed.
    """
    summary: str = ""
    success: bool = True
    files_changed: list[str] = Field(default_factory=list)
    error: str | None = None
    iterations: int = 0


class Usage(BaseModel):
    """Token usage accumulated over one or more LLM calls.

    Attributes:
        input_tokens: Total input tokens consumed.
        output_tokens: Total output tokens generated.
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
        passed: Whether the run ended with all tests passing.
        cycles: Number of plan/execute/test cycles completed.
        tasks_completed: Number of tasks that completed successfully.
        tasks_failed: Number of tasks that failed (retries exhausted).
        tasks_blocked: Number of tasks blocked by failed dependencies.
        tests_run: Number of test suite executions performed.
        summary: Brief description of the run outcome.
        stopped_reason: Reason the run stopped (e.g., "goal complete", "max_cycles reached").
        skipped: True if no test runner was detected.
        usage: Accumulated LLM token usage and cost.
        files_changed: Unique files modified across all tasks.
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
    """Configuration settings for Furrow, loaded from environment variables
    (FURROW_*) and .env file.

    Attributes:
        provider: LLM provider (anthropic, openai, or ollama).
        model: Default model for completions/chat.
        planner_model: Model used by the planner agent.
        worker_model: Model used by the worker agent.
        tester_model: Model used by the tester agent.
        anthropic_api_key: Anthropic API key (optional if set in env).
        openai_api_key: OpenAI API key (optional if set in env).
        ollama_base_url: Base URL for Ollama OpenAI-compatible endpoint.
        max_parallel_tasks: Maximum concurrent worker tasks per wave (>= 1).
        max_cycles: Maximum number of plan/execute/test cycles (0 = unlimited).
        workspace: Project directory the agent works in.
        log_level: Logging level for the CLI.
        max_worker_iterations: Maximum tool-call iterations per worker task (>= 1).
        max_retries: Retry attempts for transient LLM errors (>= 0).
        max_task_retries: Times a failed task is retried before marked failed (>= 0).
        request_timeout: Request timeout in seconds for LLM calls (> 0).
        command_timeout: Timeout in seconds for worker run_command (> 0).
        test_timeout: Timeout in seconds for the test command (> 0).
        max_tokens: Maximum tokens for LLM completions (>= 1).
        state_file: State file path relative to workspace.
        test_command: Explicit test command override (None = auto-detect).
        model_pricing: Custom model pricing overrides.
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

    @field_validator("test_command", mode="before")
    @classmethod
    def _blank_test_command_is_none(cls, v: Any) -> Any:
        """Treat empty string test_command as None."""
        if isinstance(v, str) and not v.strip():
            return None
        return v

    def state_path(self, workspace: Path | None = None) -> Path:
        """Return the absolute path of the run-state file.

        Args:
            workspace: Optional workspace override. Uses self.workspace if not provided.

        Returns:
            Absolute path to the state file.
        """
        base = Path(workspace) if workspace is not None else Path(self.workspace)
        return base / Path(self.state_file)

    def pricing_overrides(self) -> dict[str, ModelPricing]:
        """Return user-supplied price overrides that take precedence over the built-in table."""
        return dict(self.model_pricing)


settings = Settings()
