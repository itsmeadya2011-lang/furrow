from __future__ import annotations

import asyncio
import contextlib
import os
import resource
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from furrow.config import Settings
from furrow.config import settings as global_settings
from furrow.logging import get_logger

logger = get_logger(__name__)


@dataclass(slots=True)
class ResourceLimits:
    """Resource limits for a process or task."""
    
    max_memory_mb: int | None = None
    max_cpu_time_seconds: int | None = None
    max_wall_time_seconds: int | None = None
    max_open_files: int | None = None
    max_processes: int | None = None
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "max_memory_mb": self.max_memory_mb,
            "max_cpu_time_seconds": self.max_cpu_time_seconds,
            "max_wall_time_seconds": self.max_wall_time_seconds,
            "max_open_files": self.max_open_files,
            "max_processes": self.max_processes,
        }


@dataclass(slots=True)
class ResourceUsage:
    """Current resource usage snapshot."""
    
    memory_mb: float = 0.0
    cpu_time_seconds: float = 0.0
    wall_time_seconds: float = 0.0
    open_files: int = 0
    thread_count: int = 0
    timestamp: float = field(default_factory=time.monotonic)
    
    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_mb": self.memory_mb,
            "cpu_time_seconds": self.cpu_time_seconds,
            "wall_time_seconds": self.wall_time_seconds,
            "open_files": self.open_files,
            "thread_count": self.thread_count,
            "timestamp": self.timestamp,
        }


class ResourceMonitor:
    """Monitor system and process resource usage."""
    
    def __init__(self, limits: ResourceLimits | None = None) -> None:
        self.limits = limits or ResourceLimits()
        self._start_time = time.monotonic()
        self._start_cpu = self._get_cpu_time()
        self._peak_memory_mb = 0.0
        self._samples: list[ResourceUsage] = []
        self._monitoring = False
        self._monitor_task: asyncio.Task | None = None
    
    @staticmethod
    def _get_cpu_time() -> float:
        """Get current process CPU time in seconds."""
        try:
            usage = resource.getrusage(resource.RUSAGE_SELF)
            return usage.ru_utime + usage.ru_stime
        except (AttributeError, OSError):
            return 0.0
    
    @staticmethod
    def _get_memory_mb() -> float:
        """Get current process memory usage in MB."""
        try:
            usage = resource.getrusage(resource.RUSAGE_SELF)
            # ru_maxrss is in KB on Linux, bytes on macOS
            if os.name == "posix" and hasattr(os, "uname"):
                import platform
                if platform.system() == "Darwin":
                    return usage.ru_maxrss / (1024 * 1024)
            return usage.ru_maxrss / 1024
        except (AttributeError, OSError):
            return 0.0
    
    @staticmethod
    def _get_open_files() -> int:
        """Get number of open file descriptors."""
        try:
            if os.name == "posix":
                proc_fd = f"/proc/{os.getpid()}/fd"
                if os.path.exists(proc_fd):
                    return len(os.listdir(proc_fd))
        except (OSError, PermissionError):
            pass
        return 0
    
    def sample(self) -> ResourceUsage:
        """Take a resource usage sample."""
        now = time.monotonic()
        cpu_time = self._get_cpu_time() - self._start_cpu
        memory_mb = self._get_memory_mb()
        wall_time = now - self._start_time
        
        self._peak_memory_mb = max(self._peak_memory_mb, memory_mb)
        
        usage = ResourceUsage(
            memory_mb=memory_mb,
            cpu_time_seconds=cpu_time,
            wall_time_seconds=wall_time,
            open_files=self._get_open_files(),
            thread_count=threading.active_count(),
            timestamp=now,
        )
        
        self._samples.append(usage)
        
        # Keep only last 1000 samples
        if len(self._samples) > 1000:
            self._samples = self._samples[-1000:]
        
        return usage
    
    def check_limits(self) -> list[str]:
        """Check if any resource limits are exceeded.

        Returns a list of violated limit descriptions.
        """
        violations = []
        current = self.sample()

        if self.limits.max_memory_mb and current.memory_mb > self.limits.max_memory_mb:
            violations.append(
                f"Memory limit exceeded: {current.memory_mb:.1f} MB "
                f"> {self.limits.max_memory_mb} MB"
            )

        if (self.limits.max_cpu_time_seconds
                and current.cpu_time_seconds > self.limits.max_cpu_time_seconds):
            violations.append(
                f"CPU time limit exceeded: {current.cpu_time_seconds:.1f}s "
                f"> {self.limits.max_cpu_time_seconds}s"
            )

        if (self.limits.max_wall_time_seconds
                and current.wall_time_seconds > self.limits.max_wall_time_seconds):
            violations.append(
                f"Wall time limit exceeded: {current.wall_time_seconds:.1f}s "
                f"> {self.limits.max_wall_time_seconds}s"
            )

        if self.limits.max_open_files and current.open_files > self.limits.max_open_files:
            violations.append(
                f"Open files limit exceeded: {current.open_files} "
                f"> {self.limits.max_open_files}"
            )

        return violations
    
    def get_peak_memory_mb(self) -> float:
        """Get peak memory usage in MB."""
        return self._peak_memory_mb
    
    def get_samples(self) -> list[ResourceUsage]:
        """Get all collected samples."""
        return list(self._samples)
    
    def get_summary(self) -> dict[str, Any]:
        """Get a summary of resource usage."""
        if not self._samples:
            return {}
        
        current = self._samples[-1]
        return {
            "current": current.to_dict(),
            "peak_memory_mb": self._peak_memory_mb,
            "sample_count": len(self._samples),
            "limits": self.limits.to_dict(),
        }
    
    async def start_monitoring(self, interval: float = 1.0) -> None:
        """Start periodic resource monitoring."""
        if self._monitoring:
            return
        
        self._monitoring = True
        
        async def monitor_loop() -> None:
            while self._monitoring:
                self.sample()
                violations = self.check_limits()
                for violation in violations:
                    logger.warning("resource_limit_violated", violation=violation)
                await asyncio.sleep(interval)
        
        self._monitor_task = asyncio.create_task(monitor_loop())
    
    async def stop_monitoring(self) -> None:
        """Stop periodic resource monitoring."""
        self._monitoring = False
        if self._monitor_task:
            self._monitor_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._monitor_task
            self._monitor_task = None


@asynccontextmanager
async def resource_limit_context(limits: ResourceLimits):
    """Context manager that enforces resource limits.
    
    Usage:
        async with resource_limit_context(ResourceLimits(max_memory_mb=500)):
            await do_work()
    """
    monitor = ResourceMonitor(limits)
    await monitor.start_monitoring(interval=0.5)
    try:
        yield monitor
    finally:
        await monitor.stop_monitoring()


def get_system_resources() -> dict[str, Any]:
    """Get system-wide resource information."""
    info: dict[str, Any] = {}
    
    # Memory
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith(("MemTotal:", "MemAvailable:", "MemFree:")):
                    key, value = line.split(":")
                    info[key.lower()] = int(value.strip().split()[0])  # KB
    except (OSError, FileNotFoundError):
        pass
    
    # CPU
    try:
        with open("/proc/cpuinfo") as f:
            cpu_count = sum(1 for line in f if line.startswith("processor"))
        info["cpu_count"] = cpu_count
    except (OSError, FileNotFoundError):
        info["cpu_count"] = os.cpu_count() or 1
    
    # Load average
    try:
        load = os.getloadavg()
        info["load_1m"] = float(load[0])
        info["load_5m"] = float(load[1])
        info["load_15m"] = float(load[2])
    except (OSError, AttributeError):
        pass
    
    return info


class ResourceManager:
    """Global resource manager for the Furrow application."""
    
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings if settings is not None else global_settings
        self._monitors: dict[str, ResourceMonitor] = {}
        self._global_limits = ResourceLimits(
            max_memory_mb=(
                getattr(settings, "max_memory_mb", None) if settings else None
            ),
            max_cpu_time_seconds=(
                getattr(settings, "max_cpu_time_seconds", None) if settings else None
            ),
        )
    
    def create_monitor(self, name: str, limits: ResourceLimits | None = None) -> ResourceMonitor:
        """Create a named resource monitor."""
        monitor = ResourceMonitor(limits or self._global_limits)
        self._monitors[name] = monitor
        return monitor
    
    def get_monitor(self, name: str) -> ResourceMonitor | None:
        """Get a monitor by name."""
        return self._monitors.get(name)
    
    def remove_monitor(self, name: str) -> bool:
        """Remove a monitor."""
        if name in self._monitors:
            del self._monitors[name]
            return True
        return False
    
    def get_all_usage(self) -> dict[str, dict[str, Any]]:
        """Get usage summary for all monitors."""
        return {name: monitor.get_summary() for name, monitor in self._monitors.items()}
    
    async def check_all_limits(self) -> dict[str, list[str]]:
        """Check limits for all monitors."""
        return {name: monitor.check_limits() for name, monitor in self._monitors.items()}


# Global resource manager instance
_resource_manager: ResourceManager | None = None


def get_resource_manager(settings: Settings | None = None) -> ResourceManager:
    """Get the global resource manager instance."""
    global _resource_manager
    if _resource_manager is None:
        _resource_manager = ResourceManager(settings)
    return _resource_manager