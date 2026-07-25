"""Serving: staleness, version skew, and end-to-end train/serve parity.

The last test here is the one that matters most. It takes a row that went
through the training pipeline and pushes the same transaction through the
serving path, then asserts the feature vectors are identical. That is the
property everything else in this repo exists to guarantee.
"""

import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fs.definitions import Agg, Aggregation, Entity, FeatureView, Registry
from fs.monitoring import check_freshness
from fs.online import MemoryOnlineStore
from fs.pit import EventLog, point_in_time_join
from fs.serving import ServingContext, create_app
from fs.stream import StreamEngine

sys.path.insert(0, ".")

card = Entity("card", "card_id")
VIEW = FeatureView(
    name="v", entity=card, source="tx", timestamp_field="ts", ttl_seconds=3600,
    aggregations=[
        Aggregation("count_1h", Agg.COUNT, window_seconds=3600),
        Aggregation("sum_1h", Agg.SUM, "amount", 3600),
    ],
)

FEATURES = ["v__count_1h", "v__sum_1h", "req__log_amount", "od__ratio"]


def build_row(request, stored):
    row = dict(stored)
    row["req__log_amount"] = float(np.log1p(request.get("amount", 0.0)))
    row["od__ratio"] = float(request.get("amount", 0.0)) / (stored.get("v__sum_1h", 0.0) + 1.0)
    return row


class FakeModel:
    def predict_proba(self, X):
        x = np.asarray(X, dtype=float)
        p = 1.0 / (1.0 + np.exp(-(x.sum(axis=1) / 100.0)))
        return np.column_stack([1 - p, p])


def registry():
    r = Registry()
    r.register(VIEW)
    return r


def context(store=None, clock=None, strict=False, model=None):
    return ServingContext(registry(), store or MemoryOnlineStore(), build_row,
                          FEATURES, model, strict_ttl=strict,
                          now=clock or (lambda: 10_000.0))


def client(ctx):
    return TestClient(create_app(ctx))


def test_health_and_registry():
    c = client(context())
    assert c.get("/health").json()["status"] == "ok"
    body = c.get("/registry").json()
    assert "v" in body["views"]
    assert body["views"]["v"]["features"] == ["v__count_1h", "v__sum_1h"]


def test_features_for_a_known_entity():
    store = MemoryOnlineStore()
    store.write("v", "a", {"v__count_1h": 3.0, "v__sum_1h": 60.0}, event_timestamp=9_900.0)
    body = client(context(store)).post("/features", json={"entity_keys": ["a"]}).json()
    assert body["a"]["features"]["v__count_1h"] == 3.0
    assert body["a"]["warnings"] == []


def test_unknown_entity_warns_rather_than_inventing_zeros():
    body = client(context()).post("/features", json={"entity_keys": ["ghost"]}).json()
    assert body["ghost"]["features"] == {}
    assert "no features" in body["ghost"]["warnings"][0]


def test_stale_features_are_flagged():
    store = MemoryOnlineStore()
    # ttl is 3600 and the clock says 10000, so this is well past it
    store.write("v", "a", {"v__count_1h": 1.0, "v__sum_1h": 5.0}, event_timestamp=1_000.0)
    body = client(context(store)).post("/features", json={"entity_keys": ["a"]}).json()
    assert any("ttl" in w for w in body["a"]["warnings"])


def test_strict_mode_refuses_to_score_on_stale_features():
    """A dead pipeline should be an error, not a quietly wrong prediction."""
    store = MemoryOnlineStore()
    store.write("v", "a", {"v__count_1h": 1.0, "v__sum_1h": 5.0}, event_timestamp=1_000.0)
    ctx = context(store, strict=True, model=FakeModel())
    r = client(ctx).post("/predict", json={"card_id": "a", "amount": 10.0,
                                           "merchant_category": "retail"})
    assert r.status_code == 503


def test_version_skew_is_flagged():
    store = MemoryOnlineStore()
    store.write("v", "a", {"v__count_1h": 1.0, "v__sum_1h": 5.0},
                event_timestamp=9_900.0, version="deadbeefdeadbeef")
    body = client(context(store)).post("/features", json={"entity_keys": ["a"]}).json()
    assert any("materialized under definition" in w for w in body["a"]["warnings"])


def test_predict_returns_a_score_and_the_vector():
    store = MemoryOnlineStore()
    store.write("v", "a", {"v__count_1h": 2.0, "v__sum_1h": 40.0}, event_timestamp=9_900.0)
    body = client(context(store, model=FakeModel())).post(
        "/predict", json={"card_id": "a", "amount": 25.0, "merchant_category": "crypto"}
    ).json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["features"]["v__sum_1h"] == 40.0
    assert body["features"]["od__ratio"] == pytest.approx(25.0 / 41.0)


def test_predict_without_a_model_still_returns_features():
    body = client(context()).post(
        "/predict", json={"card_id": "x", "amount": 5.0, "merchant_category": "fuel"}
    ).json()
    assert body["fraud_probability"] is None and body["features"]


def test_empty_request_is_rejected():
    assert client(context()).post("/features", json={"entity_keys": []}).status_code == 400


def test_negative_amount_is_rejected():
    r = client(context()).post("/predict", json={"card_id": "a", "amount": -1.0,
                                                 "merchant_category": "fuel"})
    assert r.status_code == 422


def test_metrics_track_staleness_and_latency():
    store = MemoryOnlineStore()
    store.write("v", "a", {"v__count_1h": 1.0, "v__sum_1h": 5.0}, event_timestamp=1_000.0)
    ctx = context(store, model=FakeModel())
    c = client(ctx)
    for _ in range(5):
        c.post("/predict", json={"card_id": "a", "amount": 1.0, "merchant_category": "fuel"})
    m = c.get("/metrics").json()
    assert m["requests"] == 5 and m["stale_responses"] == 5
    assert m["latency_p50_ms"] >= 0.0


# ------------------------------------------------- the parity test that matters

def test_training_and_serving_produce_identical_vectors():
    """Same transaction, both paths, byte for byte.

    Training builds its vector from a point-in-time join over history. Serving
    builds its vector from the online store, populated by the streaming engine.
    If those disagree the model is scored on a distribution it never saw.
    """
    events = [
        {"card_id": "a", "ts": 100.0, "amount": 10.0},
        {"card_id": "a", "ts": 500.0, "amount": 20.0},
        {"card_id": "b", "ts": 700.0, "amount": 7.0},
        {"card_id": "a", "ts": 900.0, "amount": 30.0},
    ]
    scored = {"card_id": "a", "amount": 55.0, "merchant_category": "crypto",
              "event_timestamp": 1000.0}

    # training path: as-of join strictly before the scored transaction
    log = EventLog("ts", "card_id")
    log.extend(events)
    stored_offline = point_in_time_join([VIEW], {"v": log},
                                        [(scored["card_id"], scored["event_timestamp"])])[0]
    train_vector = [build_row(scored, stored_offline).get(n, 0.0) for n in FEATURES]

    # serving path: stream every event, then read the online store
    store = MemoryOnlineStore()
    engine = StreamEngine(VIEW, store)
    for ev in events:
        engine.apply(ev, ev["ts"])

    ctx = context(store, clock=lambda: 1000.0, model=FakeModel())
    body = client(ctx).post("/predict", json=scored).json()
    serve_vector = [body["features"].get(n, 0.0) for n in FEATURES]

    assert serve_vector == pytest.approx(train_vector, rel=1e-9, abs=1e-9)
    assert body["warnings"] == [], body["warnings"]


def test_freshness_report_separates_missing_from_stale():
    store = MemoryOnlineStore()
    store.write("v", "fresh", {"v__count_1h": 1.0}, event_timestamp=9_900.0)
    store.write("v", "old", {"v__count_1h": 1.0}, event_timestamp=1_000.0)
    rep = check_freshness(store, VIEW, ["fresh", "old", "absent"], now=10_000.0)
    assert rep.missing == 1 and rep.stale == 1 and not rep.healthy
    assert rep.checked == 3
