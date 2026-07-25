"""Train/serve consistency.

The central claim of the whole repo: the batch path that builds training data
and the streaming path that keeps the online store current produce the *same
numbers*. If they don't, the model is trained on one distribution and scored on
another, and the failure is silent.

These tests run both engines over the same events and compare value by value.
"""

import random

import pytest

from fs.definitions import Agg, Aggregation, Entity, FeatureView
from fs.online import MemoryOnlineStore, SqliteOnlineStore
from fs.pit import EventLog, compute_features
from fs.stream import EventStream, StreamEngine

card = Entity("card", "card_id")

VIEW = FeatureView(
    name="v",
    entity=card,
    source="tx",
    timestamp_field="ts",
    ttl_seconds=3600,
    aggregations=[
        Aggregation("count_1h", Agg.COUNT, window_seconds=3600),
        Aggregation("count_24h", Agg.COUNT, window_seconds=86400),
        Aggregation("sum_1h", Agg.SUM, "amount", 3600),
        Aggregation("mean_24h", Agg.MEAN, "amount", 86400),
        Aggregation("max_24h", Agg.MAX, "amount", 86400),
        Aggregation("std_24h", Agg.STDDEV, "amount", 86400),
        Aggregation("merchants_1h", Agg.DISTINCT, "merchant", 3600),
    ],
)


def make_events(n=400, cards=12, seed=0):
    rng = random.Random(seed)
    events = []
    t = 0.0
    for _ in range(n):
        t += rng.expovariate(1 / 400.0)
        events.append({
            "card_id": f"c{rng.randrange(cards)}",
            "ts": round(t, 3),
            "amount": round(rng.lognormvariate(3.0, 0.9), 2),
            "merchant": rng.choice(["a", "b", "c", "d", "e"]),
        })
    return events


def batch_value(events, key, as_of_inclusive):
    """The batch engine computes features *excluding* the row at `as_of`.

    The stream engine folds an event in and then reports state *including* it.
    Both are correct for their purpose, so comparing them means nudging the
    batch as-of just past the event.
    """
    log = EventLog("ts", "card_id")
    log.extend(events)
    return compute_features(VIEW, log, key, as_of_inclusive + 1e-6)


def test_stream_matches_batch_after_every_event():
    events = make_events()
    store = MemoryOnlineStore()
    engine = StreamEngine(VIEW, store)

    for i, ev in enumerate(events):
        streamed = engine.apply(ev, ev["ts"])
        # batch replays only what the stream has seen so far
        batched = batch_value(events[: i + 1], ev["card_id"], ev["ts"])
        assert streamed == pytest.approx(batched, rel=1e-9, abs=1e-9), (
            f"divergence at event {i} for {ev['card_id']}"
        )


def test_final_online_state_matches_a_full_batch_replay():
    events = make_events(600, cards=20, seed=3)
    store = MemoryOnlineStore()
    engine = StreamEngine(VIEW, store)
    for ev in events:
        engine.apply(ev, ev["ts"])

    # last event each card saw, which is what its online row should reflect
    last = {}
    for ev in events:
        last[ev["card_id"]] = ev["ts"]

    for key, ts in last.items():
        row = store.read("v", key)
        assert row is not None
        assert row.values == pytest.approx(batch_value(events, key, ts), rel=1e-9, abs=1e-9)


def test_consistency_holds_through_the_stream_and_consumer_group():
    events = make_events(300, seed=5)
    stream = EventStream("tx")
    for ev in events:
        stream.append(ev["card_id"], ev, ev["ts"])

    store = MemoryOnlineStore()
    engine = StreamEngine(VIEW, store)
    assert engine.run_to_completion(stream) == len(events)

    last = {}
    for ev in events:
        last[ev["card_id"]] = ev["ts"]
    for key, ts in last.items():
        assert store.read("v", key).values == pytest.approx(
            batch_value(events, key, ts), rel=1e-9, abs=1e-9
        )


def test_consuming_in_small_batches_gives_the_same_result():
    """Micro-batch size is an operational knob. It must not change values."""
    events = make_events(200, seed=7)

    def run(batch_size):
        stream = EventStream("tx")
        for ev in events:
            stream.append(ev["card_id"], ev, ev["ts"])
        store = MemoryOnlineStore()
        engine = StreamEngine(VIEW, store)
        while engine.consume(stream, batch_size):
            pass
        return {k: store.read("v", k).values for k in store.keys("v")}

    assert run(1) == run(7) == run(1000)


def test_window_eviction_keeps_state_bounded():
    """A trailing window must not accumulate the whole history in memory."""
    store = MemoryOnlineStore()
    engine = StreamEngine(VIEW, store)
    t = 0.0
    for _ in range(2000):
        t += 100.0
        engine.apply({"card_id": "one", "ts": t, "amount": 1.0, "merchant": "a"}, t)
    st = engine.stats()
    # 24h is the widest window, at one event per 100s that's ~865 events
    assert st["events_in_state"] <= 900
    assert st["processed"] == 2000


def test_late_events_are_counted_not_hidden():
    store = MemoryOnlineStore()
    engine = StreamEngine(VIEW, store)
    engine.apply({"card_id": "a", "ts": 500.0, "amount": 1.0, "merchant": "x"}, 500.0)
    engine.apply({"card_id": "a", "ts": 400.0, "amount": 1.0, "merchant": "x"}, 400.0)
    assert engine.stats()["late_events"] == 1


def test_online_store_ignores_a_stale_overwrite():
    """A late event must not clobber fresher state with older values."""
    for store in (MemoryOnlineStore(), SqliteOnlineStore(":memory:")):
        store.write("v", "a", {"x": 2.0}, event_timestamp=200.0)
        store.write("v", "a", {"x": 1.0}, event_timestamp=100.0)
        assert store.read("v", "a").values["x"] == 2.0
        store.write("v", "a", {"x": 3.0}, event_timestamp=300.0)
        assert store.read("v", "a").values["x"] == 3.0


def test_both_online_backends_agree():
    events = make_events(200, seed=11)
    rows = {}
    for name, store in (("mem", MemoryOnlineStore()), ("sql", SqliteOnlineStore(":memory:"))):
        engine = StreamEngine(VIEW, store)
        for ev in events:
            engine.apply(ev, ev["ts"])
        rows[name] = {k: store.read("v", k).values for k in sorted(store.keys("v"))}
    assert rows["mem"].keys() == rows["sql"].keys()
    # approx doesn't descend into nested dicts, so compare a level down
    for key in rows["mem"]:
        assert rows["mem"][key] == pytest.approx(rows["sql"][key], rel=1e-9)


def test_stream_offsets_are_per_consumer_group():
    stream = EventStream("tx")
    for i in range(10):
        stream.append("k", {"i": i}, float(i))
    assert len(stream.poll("a", 4)) == 4
    assert len(stream.poll("b", 10)) == 10   # b is independent of a
    assert stream.lag("a") == 6 and stream.lag("b") == 0
    stream.seek("a", 0)
    assert stream.lag("a") == 10


def test_read_many_matches_individual_reads():
    store = SqliteOnlineStore(":memory:")
    for i in range(5):
        store.write("v", f"k{i}", {"x": float(i)}, event_timestamp=float(i))
    many = store.read_many("v", ["k0", "k3", "missing"])
    assert many["k0"].values["x"] == 0.0
    assert many["k3"].values["x"] == 3.0
    assert many["missing"] is None
