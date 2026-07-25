"""Point-in-time correct feature computation.

This is the whole project in one file.

The problem: you want to train a fraud model. For a transaction at 14:32 you
want features like "how many times has this card been used in the last hour".
The obvious implementation groups the event table by card and joins. That is
wrong, and it is wrong in the most dangerous possible way, because the model
trained on it will look *excellent* offline.

It's wrong because the aggregate computed today includes events that happened
*after* 14:32. The model learns from information that did not exist at
prediction time. Offline AUC goes up, production AUC does not, and nothing
errors. Feature stores exist mostly to prevent this one bug.

The fix is an as-of join: for every (entity, timestamp) pair, aggregate only
the events strictly before that timestamp. Two implementations live here, the
correct one and the leaky one, because being able to *measure* the difference
is what makes the argument.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass

from .definitions import Agg, Aggregation, FeatureView


@dataclass
class Event:
    entity_key: str
    timestamp: float
    values: dict


def _apply(agg: Aggregation, rows: list[Event]) -> float:
    if agg.agg is Agg.COUNT:
        return float(len(rows))

    xs = [r.values.get(agg.field) for r in rows]
    xs = [x for x in xs if x is not None]

    if agg.agg is Agg.DISTINCT:
        return float(len({str(x) for x in xs}))
    if not xs:
        # no observations in the window is genuinely different from zero, but
        # models need a number. 0.0 with a companion count feature lets the
        # model tell "nothing happened" from "something summing to zero".
        return 0.0
    if agg.agg is Agg.SUM:
        return float(sum(xs))
    if agg.agg is Agg.MEAN:
        return float(sum(xs) / len(xs))
    if agg.agg is Agg.MIN:
        return float(min(xs))
    if agg.agg is Agg.MAX:
        return float(max(xs))
    if agg.agg is Agg.STDDEV:
        if len(xs) < 2:
            return 0.0
        mu = sum(xs) / len(xs)
        var = sum((x - mu) ** 2 for x in xs) / (len(xs) - 1)
        return float(math.sqrt(var))
    raise ValueError(f"unhandled aggregation {agg.agg}")


class EventLog:
    """Events grouped by entity and kept sorted by timestamp.

    Sorted once, then every window is a pair of binary searches. Doing it the
    naive way (scan all of an entity's events per request) turns an as-of join
    over 100k rows into something you leave running overnight.
    """

    def __init__(self, timestamp_field: str, entity_key_field: str):
        self.timestamp_field = timestamp_field
        self.entity_key_field = entity_key_field
        self._by_entity: dict[str, list[Event]] = {}
        self._sorted = True

    def add(self, row: dict) -> None:
        key = str(row[self.entity_key_field])
        ts = float(row[self.timestamp_field])
        self._by_entity.setdefault(key, []).append(Event(key, ts, row))
        self._sorted = False

    def extend(self, rows) -> None:
        for r in rows:
            self.add(r)

    def _ensure_sorted(self) -> None:
        if self._sorted:
            return
        for events in self._by_entity.values():
            events.sort(key=lambda e: e.timestamp)
        self._sorted = True

    def window(self, entity_key: str, end: float, seconds: int,
               inclusive_end: bool = False) -> list[Event]:
        """Events in (end - seconds, end). End is exclusive by default.

        Exclusive matters: at serving time the transaction being scored has not
        happened yet, so training must not count it either. Off by one here is
        exactly the leak this module exists to stop.
        """
        self._ensure_sorted()
        events = self._by_entity.get(entity_key)
        if not events:
            return []
        stamps = [e.timestamp for e in events]
        lo = bisect_left(stamps, end - seconds)
        hi = bisect_left(stamps, end)
        if inclusive_end:
            while hi < len(stamps) and stamps[hi] <= end:
                hi += 1
        return events[lo:hi]

    def entities(self) -> list[str]:
        return list(self._by_entity)

    def latest_timestamp(self, entity_key: str) -> float | None:
        self._ensure_sorted()
        events = self._by_entity.get(entity_key)
        return events[-1].timestamp if events else None

    def __len__(self) -> int:
        return sum(len(v) for v in self._by_entity.values())


def compute_features(view: FeatureView, log: EventLog, entity_key: str,
                     as_of: float) -> dict[str, float]:
    """Feature values for one entity as they would have been at `as_of`."""
    out = {}
    for agg in view.aggregations:
        rows = log.window(entity_key, as_of, agg.window_seconds)
        out[f"{view.name}__{agg.name}"] = _apply(agg, rows)
    return out


def point_in_time_join(views: list[FeatureView], logs: dict[str, EventLog],
                       spine: list[tuple[str, float]]) -> list[dict[str, float]]:
    """Build a training set.

    spine is the list of (entity_key, event_timestamp) pairs you want labelled
    rows for, usually the transactions themselves. Every feature is computed
    strictly from events before that row's own timestamp.
    """
    rows = []
    for entity_key, ts in spine:
        row: dict[str, float] = {}
        for view in views:
            row.update(compute_features(view, logs[view.name], entity_key, ts))
        rows.append(row)
    return rows


def leaky_join(views: list[FeatureView], logs: dict[str, EventLog],
               spine: list[tuple[str, float]]) -> list[dict[str, float]]:
    """The bug, implemented deliberately.

    Same aggregations, computed over each entity's *entire* history regardless
    of when the row happened. This is what you get from a plain
    `df.groupby(entity).agg(...)` merged back onto the events, and it is the
    single most common defect in hand rolled training pipelines.

    Nothing about it looks wrong. It only shows up as a gap between offline
    and production metrics, months later. Keeping it here means the gap can be
    measured instead of argued about.
    """
    rows = []
    for entity_key, _ts in spine:
        row: dict[str, float] = {}
        for view in views:
            log = logs[view.name]
            end = log.latest_timestamp(entity_key)
            for agg in view.aggregations:
                events = ([] if end is None
                          else log.window(entity_key, end, 10**12, inclusive_end=True))
                row[f"{view.name}__{agg.name}"] = _apply(agg, events)
        rows.append(row)
    return rows
