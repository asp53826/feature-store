"""The streaming path, and the log it reads from.

Train/serve consistency is not a testing problem, it's a design problem. If the
batch engine and the stream engine contain two separate implementations of
"mean amount over 1 hour", they will drift apart, and no amount of testing
after the fact will keep them together.

So they don't. The stream engine keeps the raw events inside each window and
calls the exact same `_apply` the batch engine calls. Values are then identical
by construction rather than by luck, and `test_consistency.py` checks the
invariant holds.

The cost is memory proportional to events-in-window instead of O(1) sketches.
That's the right trade at this scale and the wrong one at very large windows,
where you'd move to incremental aggregates and accept approximation for
stddev and distinct counts.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field

from .definitions import FeatureView
from .pit import Event, _apply


@dataclass
class Record:
    offset: int
    key: str
    value: dict
    timestamp: float


class EventStream:
    """An append-only log with offsets and independent consumer positions.

    Kafka's semantics, in process: ordered, durable within the run, and every
    consumer tracks its own offset so a slow consumer can't lose messages or
    affect a fast one. `KafkaStream` swaps in behind the same interface for the
    docker-compose stack.
    """

    def __init__(self, name: str):
        self.name = name
        self._records: list[Record] = []
        self._offsets: dict[str, int] = {}
        self._lock = threading.Lock()

    def append(self, key: str, value: dict, timestamp: float) -> int:
        with self._lock:
            offset = len(self._records)
            self._records.append(Record(offset, key, value, timestamp))
            return offset

    def poll(self, group: str, max_records: int = 1000) -> list[Record]:
        with self._lock:
            start = self._offsets.get(group, 0)
            batch = self._records[start : start + max_records]
            self._offsets[group] = start + len(batch)
            return batch

    def seek(self, group: str, offset: int) -> None:
        with self._lock:
            self._offsets[group] = max(0, min(offset, len(self._records)))

    def lag(self, group: str) -> int:
        with self._lock:
            return len(self._records) - self._offsets.get(group, 0)

    def __len__(self) -> int:
        return len(self._records)


@dataclass
class _WindowState:
    """Raw events for one entity, trimmed to the widest window we need."""

    events: deque = field(default_factory=deque)

    def add(self, event: Event, horizon: int) -> None:
        self.events.append(event)
        self.evict(event.timestamp, horizon)

    def evict(self, now: float, horizon: int) -> None:
        cutoff = now - horizon
        while self.events and self.events[0].timestamp <= cutoff:
            self.events.popleft()


class StreamEngine:
    """Consumes a stream and keeps online feature values current.

    Events are assumed roughly time ordered, which real streams are. An event
    that arrives late still lands in the window correctly, it just may not
    retroactively fix a feature vector already served, and `late_events`
    counts how often that happens so it isn't invisible.
    """

    def __init__(self, view: FeatureView, online_store, group: str | None = None):
        self.view = view
        self.online = online_store
        self.group = group or f"{view.name}-engine"
        self.horizon = view.max_window()
        self._state: dict[str, _WindowState] = {}
        self.processed = 0
        self.late_events = 0
        self._max_seen: float = float("-inf")

    def _key_of(self, value: dict) -> str:
        return str(value[self.view.entity.join_key])

    def apply(self, value: dict, timestamp: float) -> dict[str, float]:
        """Fold one event in and write the updated features."""
        key = self._key_of(value)
        if timestamp < self._max_seen:
            self.late_events += 1
        self._max_seen = max(self._max_seen, timestamp)

        state = self._state.setdefault(key, _WindowState())
        state.add(Event(key, timestamp, value), self.horizon)
        self.processed += 1

        # the event just folded in is now part of the entity's history, so
        # features are computed *inclusive* of it. this is the state a request
        # arriving immediately after should see.
        features = {}
        for agg in self.view.aggregations:
            lo = timestamp - agg.window_seconds
            rows = [e for e in state.events if lo < e.timestamp <= timestamp]
            features[f"{self.view.name}__{agg.name}"] = _apply(agg, rows)

        self.online.write(self.view.name, key, features, timestamp)
        return features

    def consume(self, stream: EventStream, max_records: int = 10_000) -> int:
        batch = stream.poll(self.group, max_records)
        for rec in batch:
            self.apply(rec.value, rec.timestamp)
        return len(batch)

    def run_to_completion(self, stream: EventStream) -> int:
        total = 0
        while True:
            n = self.consume(stream)
            total += n
            if n == 0:
                return total

    def stats(self) -> dict:
        return {
            "view": self.view.name,
            "version": self.view.version(),
            "processed": self.processed,
            "late_events": self.late_events,
            "entities_tracked": len(self._state),
            "events_in_state": sum(len(s.events) for s in self._state.values()),
        }
