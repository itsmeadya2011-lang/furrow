from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from furrow.config import Settings, Usage
from furrow.config import settings as global_settings
from furrow.llm import LLMClient
from furrow.logging import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class AgentMetrics:
    """Metrics collected during agent execution."""
    
    calls: int = 0
    total_latency_ms: float = 0.0
    errors: int = 0
    retries: int = 0
    usage: Usage = field(default_factory=Usage)
    
    def record_call(self, latency_ms: float, usage: Usage | None = None) -> None:
        self.calls += 1
        self.total_latency_ms += latency_ms
        if usage:
            self.usage.add(usage)
    
    def record_error(self) -> None:
        self.errors += 1
    
    def record_retry(self) -> None:
        self.retries += 1
    
    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.calls if self.calls > 0 else 0.0
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "total_latency_ms": self.total_latency_ms,
            "avg_latency_ms": self.avg_latency_ms,
            "errors": self.errors,
            "retries": self.retries,
            "usage": self.usage.model_dump(),
        }


class AgentError(Exception):
    """Base exception for agent errors."""
    
    def __init__(self, message: str, agent_name: str, recoverable: bool = True):
        super().__init__(message)
        self.agent_name = agent_name
        self.recoverable = recoverable


class AgentTimeoutError(AgentError):
    """Raised when an agent operation times out."""
    
    def __init__(self, message: str, agent_name: str, timeout: float):
        super().__init__(message, agent_name, recoverable=True)
        self.timeout = timeout


class AgentValidationError(AgentError):
    """Raised when agent input/output validation fails."""
    
    def __init__(self, message: str, agent_name: str):
        super().__init__(message, agent_name, recoverable=False)


class BaseAgent(ABC):
    """Base class for all Furrow agents.
    
    Provides common functionality:
    - LLM client management
    - Structured logging
    - Metrics collection
    - Retry logic with exponential backoff
    - Context management for resources
    """
    
    def __init__(
        self,
        name: str,
        client: LLMClient | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.name = name
        self.settings = settings if settings is not None else global_settings
        self.client = client if client is not None else LLMClient(settings=self.settings)
        self.metrics = AgentMetrics()
        self._logger = get_logger(f"furrow.agents.{name}")
        self._start_time: float | None = None
    
    @property
    def logger(self):
        return self._logger
    
    @asynccontextmanager
    async def lifespan(self) -> AsyncIterator[None]:
        """Context manager for agent lifecycle.
        
        Override in subclasses to add setup/teardown logic.
        """
        self._start_time = time.monotonic()
        self._logger.info("agent_started", agent=self.name)
        try:
            yield
        finally:
            elapsed = time.monotonic() - self._start_time if self._start_time else 0
            self._logger.info(
                "agent_finished",
                agent=self.name,
                elapsed_seconds=elapsed,
                metrics=self.metrics.to_dict(),
            )
    
    async def _retry_with_backoff(
        self,
        coro_factory: Callable[[], Any],
        max_retries: int | None = None,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        retryable_exceptions: tuple[type[BaseException], ...] = (Exception,),
    ) -> Any:
        """Execute a coroutine with exponential backoff retry.
        
        Args:
            coro_factory: Callable that returns a coroutine to execute
            max_retries: Maximum retry attempts (uses settings.max_retries if None)
            base_delay: Initial delay in seconds
            max_delay: Maximum delay in seconds
            retryable_exceptions: Exception types to retry on
            
        Returns:
            Result of the coroutine
            
        Raises:
            The last exception if all retries exhausted
        """
        if max_retries is None:
            max_retries = self.settings.max_retries
        
        last_exc = None
        for attempt in range(max_retries + 1):
            try:
                start = time.monotonic()
                result = await coro_factory()
                latency_ms = (time.monotonic() - start) * 1000
                self.metrics.record_call(latency_ms)
                return result
            except retryable_exceptions as exc:
                last_exc = exc
                if attempt < max_retries:
                    self.metrics.record_retry()
                    delay = min(base_delay * (2 ** attempt), max_delay)
                    self._logger.warning(
                        "agent_retry",
                        agent=self.name,
                        attempt=attempt + 1,
                        max_retries=max_retries,
                        delay=delay,
                        error=str(exc),
                    )
                    await asyncio.sleep(delay)
                else:
                    self.metrics.record_error()
                    self._logger.error(
                        "agent_failed",
                        agent=self.name,
                        attempts=attempt + 1,
                        error=str(exc),
                    )
        
        if last_exc:
            raise last_exc
        raise RuntimeError("Retry loop exited unexpectedly")
    
    @abstractmethod
    async def execute(self, *args, **kwargs) -> Any:
        """Execute the agent's primary operation.
        
        Must be implemented by subclasses.
        """
        pass
    
    async def close(self) -> None:
        """Release any resources held by the agent."""
        await self.client.aclose()
    
    def get_metrics(self) -> dict[str, Any]:
        """Get current agent metrics."""
        return self.metrics.to_dict()


class TaskContext:
    """Context passed to agents during task execution.
    
    Encapsulates all information needed for a task.
    """
    
    def __init__(
        self,
        task_id: str,
        description: str,
        files: list[str],
        dependencies: list[str],
        goal: str,
        workspace: str,
        attempt: int = 1,
        max_retries: int = 0,
    ) -> None:
        self.task_id = task_id
        self.description = description
        self.files = files
        self.dependencies = dependencies
        self.goal = goal
        self.workspace = workspace
        self.attempt = attempt
        self.max_retries = max_retries
        self.metadata: dict[str, Any] = {}
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "description": self.description,
            "files": self.files,
            "dependencies": self.dependencies,
            "goal": self.goal,
            "workspace": self.workspace,
            "attempt": self.attempt,
            "max_retries": self.max_retries,
            "metadata": self.metadata,
        }
    
    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskContext:
        ctx = cls(
            task_id=data["task_id"],
            description=data["description"],
            files=data["files"],
            dependencies=data["dependencies"],
            goal=data["goal"],
            workspace=data["workspace"],
            attempt=data.get("attempt", 1),
            max_retries=data.get("max_retries", 0),
        )
        ctx.metadata = data.get("metadata", {})
        return ctx