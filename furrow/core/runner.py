"""Shared runner utilities for Furrow.

Provides common patterns for running orchestrators and releasing resources,
used by both CLI and web server.
"""

from __future__ import annotations

from typing import Any

from furrow.core.orchestrator import Orchestrator
from furrow.llm import release_client


async def run_and_release(orchestrator: Orchestrator) -> Any:
    """Run an orchestrator and release its LLM client afterwards.

    The client is closed in a ``finally`` block, so its HTTP connections are
    released when the run finishes, when it fails and when it is cancelled
    (e.g. because the websocket client went away).
    """
    try:
        return await orchestrator.run()
    finally:
        await release_client(getattr(orchestrator, "client", None))


async def run_and_drain(orchestrator: Orchestrator, bus: Any) -> Any:
    """Run an orchestrator in the background and discard the emitted events."""
    from furrow.core.events import EventBus

    queue = bus.subscribe()
    import asyncio
    import contextlib

    async def _drain(queue: asyncio.Queue) -> None:
        """Consume events so a background run does not fill its queue forever."""
        while True:
            await queue.get()

    drain = asyncio.create_task(_drain(queue))
    try:
        return await run_and_release(orchestrator)
    finally:
        drain.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await drain
        bus.unsubscribe(queue)
