"""Online store: the low latency read path serving hits during inference.

Two backends behind one interface. The dict one is what tests and the demo
use; the SQLite one persists and is what the compose stack swaps for Redis.

Every write carries the event timestamp and the feature view version, which
buys two things serving actually needs:

  - staleness. A value with no TTL check looks identical whether the pipeline
    is healthy or died three days ago.
  - version skew. A model trained against definition v1 must not be served
    features materialized under v2, because "amount_1h" can mean something
    different in each.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import Protocol


@dataclass
class FeatureRow:
    values: dict[str, float]
    event_timestamp: float
    written_at: float
    version: str = ""

    def age(self, now: float | None = None) -> float:
        return (now if now is not None else time.time()) - self.event_timestamp

    def is_stale(self, ttl_seconds: int, now: float | None = None) -> bool:
        return self.age(now) > ttl_seconds


class OnlineStore(Protocol):
    def write(self, view: str, key: str, values: dict[str, float],
              event_timestamp: float, version: str = "") -> None: ...

    def read(self, view: str, key: str) -> FeatureRow | None: ...

    def read_many(self, view: str, keys: list[str]) -> dict[str, FeatureRow | None]: ...


class MemoryOnlineStore:
    def __init__(self):
        self._data: dict[tuple[str, str], FeatureRow] = {}
        self._lock = threading.Lock()
        self.writes = 0
        self.reads = 0
        self.misses = 0

    def write(self, view, key, values, event_timestamp, version=""):
        with self._lock:
            prev = self._data.get((view, key))
            # a late event must not overwrite fresher state with older values
            if prev is not None and prev.event_timestamp > event_timestamp:
                return
            self._data[(view, key)] = FeatureRow(
                dict(values), event_timestamp, time.time(), version
            )
            self.writes += 1

    def read(self, view, key):
        with self._lock:
            self.reads += 1
            row = self._data.get((view, key))
            if row is None:
                self.misses += 1
            return row

    def read_many(self, view, keys):
        return {k: self.read(view, k) for k in keys}

    def keys(self, view: str) -> list[str]:
        with self._lock:
            return [k for (v, k) in self._data if v == view]

    def stats(self) -> dict:
        total = self.reads or 1
        return {
            "backend": "memory",
            "rows": len(self._data),
            "writes": self.writes,
            "reads": self.reads,
            "hit_rate": round(1 - self.misses / total, 4),
        }


class SqliteOnlineStore:
    """Persistent, and honest about what a real online store does.

    WAL mode so a reader isn't blocked by the materializer writing, which is
    the actual access pattern: constant reads, periodic bulk writes.
    """

    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._local = threading.local()
        self._init()
        self.writes = 0
        self.reads = 0
        self.misses = 0

    @property
    def conn(self) -> sqlite3.Connection:
        # sqlite connections are not shareable across threads, and the serving
        # layer is threaded, so keep one per thread
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, check_same_thread=False)
            c.execute("pragma journal_mode=WAL")
            c.execute("pragma synchronous=NORMAL")
            self._local.conn = c
        return c

    def _init(self):
        self.conn.execute(
            """create table if not exists online_features (
                   view text not null,
                   key text not null,
                   values_json text not null,
                   event_timestamp real not null,
                   written_at real not null,
                   version text not null default '',
                   primary key (view, key)
               )"""
        )
        self.conn.commit()

    def write(self, view, key, values, event_timestamp, version=""):
        self.conn.execute(
            """insert into online_features
                   (view, key, values_json, event_timestamp, written_at, version)
               values (?, ?, ?, ?, ?, ?)
               on conflict(view, key) do update set
                   values_json = excluded.values_json,
                   event_timestamp = excluded.event_timestamp,
                   written_at = excluded.written_at,
                   version = excluded.version
               where excluded.event_timestamp >= online_features.event_timestamp""",
            (view, key, json.dumps(values), event_timestamp, time.time(), version),
        )
        self.conn.commit()
        self.writes += 1

    def read(self, view, key):
        self.reads += 1
        cur = self.conn.execute(
            "select values_json, event_timestamp, written_at, version "
            "from online_features where view=? and key=?",
            (view, key),
        )
        row = cur.fetchone()
        if row is None:
            self.misses += 1
            return None
        return FeatureRow(json.loads(row[0]), row[1], row[2], row[3])

    def read_many(self, view, keys):
        if not keys:
            return {}
        self.reads += len(keys)
        marks = ",".join("?" * len(keys))
        cur = self.conn.execute(
            f"select key, values_json, event_timestamp, written_at, version "
            f"from online_features where view=? and key in ({marks})",
            (view, *keys),
        )
        found = {
            r[0]: FeatureRow(json.loads(r[1]), r[2], r[3], r[4]) for r in cur.fetchall()
        }
        self.misses += len(keys) - len(found)
        return {k: found.get(k) for k in keys}

    def keys(self, view: str) -> list[str]:
        cur = self.conn.execute("select key from online_features where view=?", (view,))
        return [r[0] for r in cur.fetchall()]

    def stats(self) -> dict:
        cur = self.conn.execute("select count(*) from online_features")
        total = self.reads or 1
        return {
            "backend": "sqlite",
            "path": self.path,
            "rows": cur.fetchone()[0],
            "writes": self.writes,
            "reads": self.reads,
            "hit_rate": round(1 - self.misses / total, 4),
        }


def get_online_store(spec: str = "memory") -> OnlineStore:
    if spec == "memory":
        return MemoryOnlineStore()
    if spec.startswith("sqlite"):
        _, _, path = spec.partition(":")
        return SqliteOnlineStore(path or ":memory:")
    # Redis would slot in here behind the same three methods. Not implemented,
    # because shipping an adapter I have no way to run is worse than not
    # shipping one.
    raise ValueError(f"unknown online store {spec}")
