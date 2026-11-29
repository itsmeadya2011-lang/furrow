from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, ValidationError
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

    @field_validator("log_level", mode="before")
    @classmethod
    def _validate_log_level(cls, v: Any) -> str:
        if not isinstance(v, str):
            return "INFO"
        valid = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        upper = v.strip().upper()
        if upper in valid:
            return upper
        raise ValueError(f"Invalid log_level: {v}. Must be one of {sorted(valid)}")

    @field_validator("provider", mode="before")
    @classmethod
    def _validate_provider(cls, v: Any) -> Provider:
        if isinstance(v, Provider):
            return v
        if not isinstance(v, str):
            return Provider.ANTHROPIC
        try:
            return Provider(v.strip().lower())
        except ValueError:
            raise ValueError(f"Invalid provider: {v}. Must be one of {[p.value for p in Provider]}")

    @field_validator("workspace", mode="before")
    @classmethod
    def _validate_workspace(cls, v: Any) -> Path:
        if isinstance(v, Path):
            return v
        if isinstance(v, str):
            return Path(v).expanduser().resolve()
        return Path.cwd()

    def state_path(self, workspace: Path | None = None) -> Path:
        """Absolute path of the run-state file: (workspace or self.workspace) / self.state_file"""
        base = Path(workspace) if workspace is not None else Path(self.workspace)
        return base / Path(self.state_file)

    def pricing_overrides(self) -> dict[str, ModelPricing]:
        """User-supplied price overrides that take precedence over the built-in table."""
        return dict(self.model_pricing)

    def validate_api_keys(self) -> list[str]:
        """Validate that required API keys are present for the configured provider.
        
        Returns a list of error messages (empty if valid).
        """
        errors = []
        if self.provider == Provider.ANTHROPIC:
            if not self.anthropic_api_key and not self._get_env("ANTHROPIC_API_KEY"):
                errors.append("ANTHROPIC_API_KEY is not set (required for anthropic provider)")
        elif self.provider == Provider.OPENAI:
            if not self.openai_api_key and not self._get_env("OPENAI_API_KEY"):
                errors.append("OPENAI_API_KEY is not set (required for openai provider)")
        elif self.provider == Provider.OLLAMA:
            # Ollama doesn't require an API key, but validate the base URL
            try:
                from urllib.parse import urlparse
                parsed = urlparse(self.ollama_base_url)
                if not parsed.scheme or not parsed.netloc:
                    errors.append(f"Invalid ollama_base_url: {self.ollama_base_url}")
            except Exception as e:
                errors.append(f"Invalid ollama_base_url: {e}")
        return errors

    def _get_env(self, key: str) -> str | None:
        import os
        return os.getenv(key)

    def check_model_availability(self) -> list[str]:
        """Check if configured models are likely available.
        
        Returns a list of warnings (empty if no concerns).
        """
        warnings = []
        # Common model patterns that might be deprecated or unavailable
        deprecated_patterns = [
            ("claude-3-opus", "Claude 3 Opus is deprecated, consider claude-3-5-sonnet or claude-sonnet-4"),
            ("claude-3-sonnet", "Claude 3 Sonnet is deprecated, consider claude-3-5-sonnet or claude-sonnet-4"),
            ("gpt-3.5-turbo", "GPT-3.5 Turbo is deprecated, consider gpt-4o or gpt-4o-mini"),
            ("gpt-4", "GPT-4 is deprecated, consider gpt-4o or gpt-4-turbo"),
        ]
        for model_field in ("model", "planner_model", "worker_model", "tester_model"):
            model = getattr(self, model_field, "")
            for pattern, msg in deprecated_patterns:
                if pattern in model.lower():
                    warnings.append(f"{model_field}={model}: {msg}")
        return warnings


def validate_settings(settings: Settings) -> tuple[bool, list[str], list[str]]:
    """Validate settings and return (is_valid, errors, warnings)."""
    errors = []
    warnings = []
    
    # Check API keys
    errors.extend(settings.validate_api_keys())
    
    # Check model warnings
    warnings.extend(settings.check_model_availability())
    
    # Check workspace exists
    workspace = Path(settings.workspace)
    if not workspace.exists():
        warnings.append(f"Workspace does not exist: {workspace}")
    elif not workspace.is_dir():
        errors.append(f"Workspace is not a directory: {workspace}")
    
    # Check state file parent directory is writable
    state_path = settings.state_path()
    try:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        # Test write
        test_file = state_path.parent / ".furrow_write_test"
        test_file.write_text("test")
        test_file.unlink()
    except Exception as e:
        errors.append(f"Cannot write to state directory {state_path.parent}: {e}")
    
    # Check timeouts are reasonable
    if settings.request_timeout < 10:
        warnings.append(f"request_timeout ({settings.request_timeout}s) is very low, may cause failures")
    if settings.command_timeout < 30:
        warnings.append(f"command_timeout ({settings.command_timeout}s) is very low, may cause failures")
    if settings.test_timeout < 30:
        warnings.append(f"test_timeout ({settings.test_timeout}s) is very low, may cause failures")
    
    # Check max_tokens
    if settings.max_tokens < 100:
        warnings.append(f"max_tokens ({settings.max_tokens}) is very low, may truncate responses")
    
    return len(errors) == 0, errors, warnings


settings = Settings()
