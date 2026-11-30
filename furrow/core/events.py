"""Event bus used to stream orchestrator progress to CLI and web consumers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

#: Maximum number of events buffered for a single subscriber. A subscriber that
#: stops draining loses its *oldest* events rather than growing without bound,
#: so the queue always holds the most recent events. The value is far larger
#: than the number of events a normal run emits, so healthy subscribers never
#: lose anything.
MAX_QUEUE_SIZE = 1000


class EventType(str, Enum):
    """Lifecycle events emitted by the orchestrator."""

    CYCLE_STARTED = "cycle_started"
    CYCLE_FINISHED = "cycle_finished"
    PLAN_CREATED = "plan_created"
    TASK_STARTED = "task_started"
    TASK_FINISHED = "task_finished"
    TEST_STARTED = "test_started"
    TEST_FINISHED = "test_finished"
    STATE_SAVED = "state_saved"
    LOG = "log"
    ERROR = "error"


@dataclass
class Event:
    """A single progress event."""

    type: EventType
    message: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the event."""
        return {
            "type": self.type.value if isinstance(self.type, EventType) else str(self.type),
            "message": self.message,
            "data": self.data,
            "timestamp": self.timestamp,
        }


class EventBus:
    """Fan-out bus: subscribers each get their own bounded queue.

    Every subscriber queue holds at most :data:`MAX_QUEUE_SIZE` events. When a
    subscriber stops draining, the oldest queued event is dropped to make room
    for the newest one, so a slow consumer still sees the most recent events.
    """

    def __init__(self) -> None:
        self._subscribers: list[asyncio.Queue[Event]] = []
        self._dropped = 0
        self._dropped_by_queue: dict[asyncio.Queue[Event], int] = {}

    def subscribe(self) -> asyncio.Queue[Event]:
        """Register and return a new bounded queue that receives every emitted event."""
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)
        self._subscribers.append(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue[Event]) -> None:
        """Remove a previously registered queue. Removing an unknown queue is a no-op."""
        if queue in self._subscribers:
            self._subscribers.remove(queue)
        self._dropped_by_queue.pop(queue, None)

    def emit(self, event: Event) -> None:
        """Publish an event to every subscriber. Never blocks and never raises."""
        for queue in list(self._subscribers):
            self._deliver(queue, event)

    def _deliver(self, queue: asyncio.Queue[Event], event: Event) -> None:
        """Put ``event`` on ``queue``, dropping the oldest event if it is full."""
        # Bound the loop so a pathological queue can never spin forever. Each
        # iteration either delivers the event or evicts a single old event, so
        # the bound is derived from the queue capacity with a constant fallback
        # for queues that report no maxsize.
        maxsize = getattr(queue, "maxsize", 0) or 1
        max_attempts = maxsize * 2 + 8
        for _ in range(max_attempts):
            try:
                queue.put_nowait(event)
                return
            except asyncio.QueueFull:
                pass
            # The subscriber is not draining: evict the oldest queued event so
            # that the newest event is always delivered.
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:  # pragma: no cover - defensive; a consumer
                # cannot drain between the synchronous put_nowait and get_nowait
                # (no event was evicted).
                # A consumer freed a slot: retry the put without counting a
                # drop because no event was evicted.
                continue
            except Exception:  # pragma: no cover - defensive; Queue.get_nowait
                # only raises QueueEmpty
                # Never let one bad subscriber break delivery to the others.
                return
            # An event was actually evicted to make room: count exactly one
            # drop for that eviction, then retry the put.
            self._dropped += 1
            self._dropped_by_queue[queue] = self._dropped_by_queue.get(queue, 0) + 1
        # Bound exhausted: give up silently. emit() never blocks and never raises.

    async def emit_async(self, event: Event) -> None:
        """Async variant of :meth:`emit`."""
        self.emit(event)

    def clear(self) -> None:
        """Drop every subscriber."""
        self._subscribers.clear()
        self._dropped_by_queue.clear()

    @property
    def subscriber_count(self) -> int:
        """Number of currently registered subscribers."""
        return len(self._subscribers)

    @property
    def dropped_count(self) -> int:
        """Total number of events dropped because a subscriber was not draining.

        The counter is cumulative for the lifetime of the bus and is not reset
        by :meth:`clear`.
        """
        return self._dropped

    def dropped_for(self, queue: asyncio.Queue[Event]) -> int:
        """Number of events dropped for a single subscriber queue."""
        return self._dropped_by_queue.get(queue, 0)
