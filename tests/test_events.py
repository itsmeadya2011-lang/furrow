"""Tests for the event bus."""

import json
import time

import pytest

from furrow.core.events import MAX_QUEUE_SIZE, Event, EventBus, EventType


def test_event_creates_timestamp_and_serializes_type() -> None:
    event = Event(type=EventType.LOG, message="hi")
    assert event.timestamp
    assert isinstance(event.timestamp, str)
    result = event.to_dict()
    assert result["type"] == "log"


def test_to_dict_has_required_keys_and_is_json_serialisable() -> None:
    event = Event(type=EventType.TASK_STARTED, message="start", data={"task_id": 1})
    result = event.to_dict()
    assert "message" in result
    assert "data" in result
    assert "timestamp" in result
    json.dumps(result)


def test_subscribe_returns_queue_and_subscribers_are_independent() -> None:
    bus = EventBus()
    q1 = bus.subscribe()
    q2 = bus.subscribe()
    assert q1 is not q2


@pytest.mark.asyncio
async def test_emit_puts_event_on_all_subscribers() -> None:
    bus = EventBus()
    q1 = bus.subscribe()
    q2 = bus.subscribe()
    event = Event(type=EventType.LOG, message="hello")
    bus.emit(event)
    got1 = await q1.get()
    got2 = await q2.get()
    assert got1 is event
    assert got2 is event


def test_unsubscribe_stops_delivery() -> None:
    bus = EventBus()
    q1 = bus.subscribe()
    event = Event(type=EventType.LOG, message="x")
    bus.unsubscribe(q1)
    bus.emit(event)
    assert q1.empty()


def test_unsubscribe_unknown_queue_does_not_raise() -> None:
    bus = EventBus()
    q = __import__("asyncio").Queue()
    bus.unsubscribe(q)


def test_emit_with_no_subscribers_does_not_raise() -> None:
    bus = EventBus()
    bus.emit(Event(type=EventType.LOG, message="noop"))


def test_clear_empties_subscribers() -> None:
    bus = EventBus()
    bus.subscribe()
    bus.subscribe()
    assert bus.subscriber_count == 2
    bus.clear()
    assert bus.subscriber_count == 0


def test_eventtype_cycle_started_value() -> None:
    assert EventType.CYCLE_STARTED.value == "cycle_started"


def test_subscriber_queue_is_bounded() -> None:
    bus = EventBus()
    queue = bus.subscribe()
    assert queue.maxsize > 0
    assert queue.maxsize == MAX_QUEUE_SIZE


def test_emit_overflow_does_not_raise_and_queue_stays_bounded() -> None:
    bus = EventBus()
    queue = bus.subscribe()
    start = time.monotonic()
    for i in range(MAX_QUEUE_SIZE * 5):
        bus.emit(Event(type=EventType.LOG, message=str(i)))
    elapsed = time.monotonic() - start
    assert elapsed < 2.0, "emit must not block on a full queue"
    assert queue.qsize() <= queue.maxsize


def test_newest_event_survives_overfill() -> None:
    bus = EventBus()
    queue = bus.subscribe()
    events = [Event(type=EventType.LOG, message=str(i)) for i in range(MAX_QUEUE_SIZE + 10)]
    for event in events:
        bus.emit(event)
    drained: list[Event] = []
    while not queue.empty():
        drained.append(queue.get_nowait())
    assert len(drained) == MAX_QUEUE_SIZE
    assert drained[-1] is events[-1]
    assert all(drained_event is not events[0] for drained_event in drained)


def test_dropped_count_is_zero_in_normal_case_and_counts_overflow_drops() -> None:
    bus = EventBus()
    queue = bus.subscribe()
    for i in range(10):
        bus.emit(Event(type=EventType.LOG, message=str(i)))
    assert bus.dropped_count == 0
    assert bus.dropped_for(queue) == 0
    for _i in range(MAX_QUEUE_SIZE + 5):
        bus.emit(Event(type=EventType.LOG, message="flood"))
    # 10 + (MAX_QUEUE_SIZE + 5) events were emitted into a MAX_QUEUE_SIZE queue.
    assert bus.dropped_count == 15
    assert bus.dropped_for(queue) == 15


@pytest.mark.asyncio
async def test_emit_async_delivers_event_to_subscribers() -> None:
    bus = EventBus()
    queue = bus.subscribe()
    event = Event(type=EventType.LOG, message="async")
    await bus.emit_async(event)
    got = await queue.get()
    assert got is event


def test_fill_to_capacity_drops_nothing_and_keeps_every_event() -> None:
    bus = EventBus()
    queue = bus.subscribe()
    events = [Event(type=EventType.LOG, message=str(i)) for i in range(MAX_QUEUE_SIZE)]
    for event in events:
        bus.emit(event)
    assert queue.qsize() == MAX_QUEUE_SIZE
    assert bus.dropped_count == 0
    assert bus.dropped_for(queue) == 0
    drained = [queue.get_nowait() for _ in range(MAX_QUEUE_SIZE)]
    assert [event.message for event in drained] == [event.message for event in events]


def test_single_overflow_drops_oldest_and_counts_once() -> None:
    bus = EventBus()
    queue = bus.subscribe()
    for i in range(MAX_QUEUE_SIZE):
        bus.emit(Event(type=EventType.LOG, message=str(i)))
    newest = Event(type=EventType.LOG, message="newest")
    bus.emit(newest)
    assert bus.dropped_count == 1
    assert bus.dropped_for(queue) == 1
    assert queue.qsize() == MAX_QUEUE_SIZE
    drained = [queue.get_nowait() for _ in range(MAX_QUEUE_SIZE - 1)]
    assert drained[0].message == "1"
    assert drained[-1].message == str(MAX_QUEUE_SIZE - 1)
    assert queue.get_nowait() is newest


def test_overflow_drops_oldest_and_preserves_fifo_order() -> None:
    bus = EventBus()
    queue = bus.subscribe()
    overflow = 17
    events = [Event(type=EventType.LOG, message=str(i)) for i in range(MAX_QUEUE_SIZE + overflow)]
    for event in events:
        bus.emit(event)
    assert bus.dropped_count == overflow
    assert bus.dropped_for(queue) == overflow
    assert queue.qsize() == MAX_QUEUE_SIZE
    drained = [queue.get_nowait() for _ in range(MAX_QUEUE_SIZE)]
    assert [event.message for event in drained] == [
        str(i) for i in range(overflow, MAX_QUEUE_SIZE + overflow)
    ]
    assert drained[0] is events[overflow]
    assert drained[-1] is events[-1]


def test_drop_counters_are_per_subscriber_and_total_is_sum() -> None:
    bus = EventBus()
    queues = [bus.subscribe() for _ in range(3)]
    for _ in range(MAX_QUEUE_SIZE + 4):
        bus.emit(Event(type=EventType.LOG, message="flood"))
    for queue in queues:
        assert bus.dropped_for(queue) == 4
    assert bus.dropped_count == 12
    assert bus.dropped_count == sum(bus.dropped_for(queue) for queue in queues)


def test_only_overflowing_subscriber_accrues_drops() -> None:
    bus = EventBus()
    slow = bus.subscribe()
    fast = bus.subscribe()
    for i in range(MAX_QUEUE_SIZE):
        bus.emit(Event(type=EventType.LOG, message=str(i)))
    assert bus.dropped_count == 0
    while not fast.empty():
        fast.get_nowait()
    for _ in range(5):
        bus.emit(Event(type=EventType.LOG, message="overflow"))
    assert bus.dropped_count == 5
    assert bus.dropped_for(slow) == 5
    assert bus.dropped_for(fast) == 0
    assert fast.qsize() == 5
    assert slow.qsize() == MAX_QUEUE_SIZE


def test_drop_count_is_historical_not_recomputed_on_drain() -> None:
    bus = EventBus()
    queue = bus.subscribe()
    for _ in range(MAX_QUEUE_SIZE + 6):
        bus.emit(Event(type=EventType.LOG, message="flood"))
    assert bus.dropped_count == 6
    assert bus.dropped_for(queue) == 6
    while not queue.empty():
        queue.get_nowait()
    assert queue.empty()
    bus.emit(Event(type=EventType.LOG, message="after-drain"))
    assert bus.dropped_count == 6
    assert bus.dropped_for(queue) == 6


def test_unsubscribe_stops_delivery_even_when_queue_is_full() -> None:
    bus = EventBus()
    queue = bus.subscribe()
    for _ in range(MAX_QUEUE_SIZE + 3):
        bus.emit(Event(type=EventType.LOG, message="flood"))
    assert bus.dropped_count == 3
    bus.unsubscribe(queue)
    for _ in range(50):
        bus.emit(Event(type=EventType.LOG, message="after-unsubscribe"))
    assert bus.subscriber_count == 0
    assert bus.dropped_count == 3
    assert queue.qsize() == MAX_QUEUE_SIZE


def test_repeated_unsubscribe_is_idempotent() -> None:
    bus = EventBus()
    first = bus.subscribe()
    second = bus.subscribe()
    event = Event(type=EventType.LOG, message="x")
    bus.unsubscribe(first)
    bus.unsubscribe(first)
    assert bus.subscriber_count == 1
    bus.emit(event)
    assert first.empty()
    assert second.get_nowait() is event


def test_unsubscribe_then_resubscribe_accounting() -> None:
    bus = EventBus()
    old = bus.subscribe()
    for _ in range(MAX_QUEUE_SIZE + 2):
        bus.emit(Event(type=EventType.LOG, message="flood"))
    assert bus.dropped_count == 2
    bus.unsubscribe(old)
    assert bus.subscriber_count == 0
    assert bus.dropped_count == 2
    fresh = bus.subscribe()
    assert fresh.qsize() == 0
    assert bus.dropped_for(fresh) == 0
    for _ in range(MAX_QUEUE_SIZE + 1):
        bus.emit(Event(type=EventType.LOG, message="flood"))
    assert bus.dropped_for(fresh) == 1
    assert bus.dropped_count == 3


def test_clear_drops_subscribers_but_keeps_cumulative_drop_count() -> None:
    bus = EventBus()
    bus.subscribe()
    for _ in range(MAX_QUEUE_SIZE + 3):
        bus.emit(Event(type=EventType.LOG, message="flood"))
    assert bus.dropped_count == 3
    bus.clear()
    assert bus.subscriber_count == 0
    assert bus.dropped_count == 3
    fresh = bus.subscribe()
    assert fresh.qsize() == 0
    assert bus.dropped_for(fresh) == 0
    for _ in range(MAX_QUEUE_SIZE + 1):
        bus.emit(Event(type=EventType.LOG, message="flood"))
    assert bus.dropped_for(fresh) == 1
    assert bus.dropped_count == 4
