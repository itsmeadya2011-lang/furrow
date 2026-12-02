from __future__ import annotations

import os
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from furrow.costs import ModelPricing
from furrow.logging import get_logger

logger = get_logger(__name__)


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

    @field_validator("log_level", mode="before")
    @classmethod
    def _validate_log_level(cls, v: Any) -> str:
        if isinstance(v, str):
            level = v.upper()
            valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
            if level in valid_levels:
                return level
        logger.warning("invalid_log_level", provided=v, default="INFO")
        return "INFO"

    @field_validator("provider", mode="before")
    @classmethod
    def _validate_provider(cls, v: Any) -> Provider:
        if isinstance(v, Provider):
            return v
        if isinstance(v, str):
            try:
                return Provider(v.lower())
            except ValueError:
                pass
        logger.warning("invalid_provider", provided=v, default=Provider.ANTHROPIC)
        return Provider.ANTHROPIC

    @field_validator("ollama_base_url", mode="before")
    @classmethod
    def _validate_ollama_base_url(cls, v: Any) -> str:
        if isinstance(v, str):
            v = v.rstrip("/")
            if v.startswith(("http://", "https://")):
                return v
        logger.warning("invalid_ollama_base_url", provided=v, default="http://localhost:11434")
        return "http://localhost:11434"

    @field_validator("workspace", mode="before")
    @classmethod
    def _validate_workspace(cls, v: Any) -> Path:
        if isinstance(v, (str, Path)):
            path = Path(v).expanduser().resolve()
            return path
        return Path.cwd()

    @model_validator(mode="after")
    def _validate_api_keys(self) -> "Settings":
        """Validate that required API keys are present for the selected provider."""
        if self.provider == Provider.ANTHROPIC and not self.anthropic_api_key:
            logger.warning("missing_anthropic_api_key", provider=self.provider.value)
        elif self.provider == Provider.OPENAI and not self.openai_api_key:
            logger.warning("missing_openai_api_key", provider=self.provider.value)
        elif self.provider == Provider.OLLAMA:
            # Ollama doesn't require an API key but the base URL must be reachable
            pass
        return self

    @model_validator(mode="after")
    def _validate_model_names(self) -> "Settings":
        """Warn if model names look like placeholders."""
        for field_name in ("model", "planner_model", "worker_model", "tester_model"):
            model_name = getattr(self, field_name)
            if model_name and isinstance(model_name, str):
                if "your-model" in model_name.lower() or "example" in model_name.lower():
                    logger.warning("placeholder_model_name", field=field_name, model=model_name)
        return self

    def state_path(self, workspace: Path | None = None) -> Path:
        """Absolute path of the run-state file: (workspace or self.workspace) / self.state_file"""
        base = Path(workspace) if workspace is not None else Path(self.workspace)
        return base / Path(self.state_file)

    def pricing_overrides(self) -> dict[str, ModelPricing]:
        """User-supplied price overrides that take precedence over the built-in table."""
        return dict(self.model_pricing)

    def validate_startup(self) -> list[str]:
        """Perform startup validation and return list of warnings."""
        warnings = []
        
        # Check if workspace exists
        if not self.workspace.exists():
            warnings.append(f"Workspace does not exist: {self.workspace}")
        elif not self.workspace.is_dir():
            warnings.append(f"Workspace is not a directory: {self.workspace}")
        
        # Check API keys for selected provider
        if self.provider == Provider.ANTHROPIC and not (self.anthropic_api_key or os.getenv("ANTHROPIC_API_KEY")):
            warnings.append("ANTHROPIC_API_KEY not set (required for Anthropic provider)")
        elif self.provider == Provider.OPENAI and not (self.openai_api_key or os.getenv("OPENAI_API_KEY")):
            warnings.append("OPENAI_API_KEY not set (required for OpenAI provider)")
        
        # Check state file parent directory is writable
        state_path = self.state_path()
        try:
            state_path.parent.mkdir(parents=True, exist_ok=True)
            # Test write
            test_file = state_path.parent / ".write_test"
            test_file.write_text("test")
            test_file.unlink()
        except OSError as e:
            warnings.append(f"State directory not writable: {state_path.parent} ({e})")
        
        # Validate model pricing entries
        for model_id, pricing in self.model_pricing.items():
            if pricing.input_per_million < 0 or pricing.output_per_million < 0:
                warnings.append(f"Negative pricing for model {model_id}")
        
        return warnings


settings = Settings()
