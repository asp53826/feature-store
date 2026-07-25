"""Feature and prediction serving.

Two things this refuses to do quietly, because both are how ML systems fail
without anyone noticing:

  - serve features older than the view's TTL. A dead materializer looks exactly
    like a quiet one from the read path. `/predict` returns a warning and, in
    strict mode, an error rather than scoring on week-old state.
  - serve features materialized under a different definition version than the
    model was trained against. "amount_1h" is not a stable name, it's a name
    plus a window plus an aggregation.

Feature vectors are assembled with the same `build_row` the training pipeline
calls. There is no second implementation to keep in sync.
"""

from __future__ import annotations

import os
import time
from typing import Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class FeatureRequest(BaseModel):
    entity_keys: list[str]
    views: list[str] | None = None


class PredictRequest(BaseModel):
    card_id: str
    amount: float = Field(ge=0)
    merchant_category: str
    event_timestamp: float | None = None


class ServingContext:
    def __init__(self, registry, online_store, build_row: Callable,
                 feature_names: list[str], model=None, strict_ttl: bool = False,
                 now: Callable[[], float] | None = None):
        self.registry = registry
        self.online = online_store
        self.build_row = build_row
        self.feature_names = feature_names
        self.model = model
        self.strict_ttl = strict_ttl
        # injectable so tests and replays aren't tied to wall clock, and so a
        # simulated event stream can serve against simulated time
        self.now = now or time.time
        self.requests = 0
        self.stale_responses = 0
        self.missing_entities = 0
        self.latencies: list[float] = []

    def fetch(self, key: str, views: list[str] | None = None):
        """Returns (values, warnings). Missing features are absent, not zero,
        so the caller can tell 'no history' from 'genuinely zero'."""
        values: dict[str, float] = {}
        warnings: list[str] = []
        now = self.now()

        for name in views or sorted(self.registry.views):
            view = self.registry.get(name)
            row = self.online.read(name, key)
            if row is None:
                warnings.append(f"{name}: no features for {key}")
                self.missing_entities += 1
                continue
            if row.is_stale(view.ttl_seconds, now):
                warnings.append(
                    f"{name}: features are {row.age(now):.0f}s old, "
                    f"ttl is {view.ttl_seconds}s"
                )
                self.stale_responses += 1
            if row.version and row.version != view.version():
                warnings.append(
                    f"{name}: materialized under definition {row.version}, "
                    f"registry is at {view.version()}"
                )
            values.update(row.values)
        return values, warnings

    def predict(self, request: dict):
        t0 = time.perf_counter()
        self.requests += 1
        key = request["card_id"]
        stored, warnings = self.fetch(key)

        if self.strict_ttl and any("old, ttl is" in w for w in warnings):
            raise HTTPException(503, {"error": "features are stale", "warnings": warnings})

        row = self.build_row(request, stored)
        vector = [row.get(n, 0.0) for n in self.feature_names]

        score = None
        if self.model is not None:
            score = float(self.model.predict_proba([vector])[0][1])

        took = (time.perf_counter() - t0) * 1000
        self.latencies.append(took)
        return {
            "card_id": key,
            "fraud_probability": score,
            "features": row,
            "warnings": warnings,
            "took_ms": round(took, 3),
        }

    def stats(self) -> dict:
        lat = sorted(self.latencies)
        p = lambda q: (lat[min(int(len(lat) * q), len(lat) - 1)] if lat else 0.0)
        return {
            "requests": self.requests,
            "stale_responses": self.stale_responses,
            "missing_entities": self.missing_entities,
            "latency_p50_ms": round(p(0.50), 3),
            "latency_p95_ms": round(p(0.95), 3),
            "latency_p99_ms": round(p(0.99), 3),
            "registry_version": self.registry.version(),
            "online": self.online.stats() if hasattr(self.online, "stats") else {},
        }


def create_app(ctx: ServingContext) -> FastAPI:
    app = FastAPI(title="feature-store serving", version="0.1.0")

    @app.get("/health")
    async def health():
        return {"status": "ok", "registry_version": ctx.registry.version(),
                "model_loaded": ctx.model is not None}

    @app.get("/metrics")
    async def metrics():
        return ctx.stats()

    @app.get("/registry")
    async def registry():
        return {
            "version": ctx.registry.version(),
            "views": {
                name: {
                    "version": v.version(),
                    "entity": v.entity.join_key,
                    "ttl_seconds": v.ttl_seconds,
                    "features": v.feature_names,
                    "description": v.description,
                }
                for name, v in ctx.registry.views.items()
            },
            "model_features": ctx.feature_names,
        }

    @app.post("/features")
    async def features(req: FeatureRequest):
        if not req.entity_keys:
            raise HTTPException(400, "entity_keys is empty")
        out = {}
        for key in req.entity_keys:
            values, warnings = ctx.fetch(key, req.views)
            out[key] = {"features": values, "warnings": warnings}
        return out

    @app.post("/predict")
    async def predict(req: PredictRequest):
        payload = req.model_dump()
        if payload.get("event_timestamp") is None:
            payload["event_timestamp"] = ctx.now()
        return ctx.predict(payload)

    return app


def build_default_app() -> FastAPI:
    """Wiring for `uvicorn fs.serving:app`."""
    import pickle
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from pipelines.features import ALL_FEATURE_NAMES, REGISTRY, build_row

    from .online import get_online_store

    store = get_online_store(os.environ.get("FS_ONLINE_STORE", "memory"))
    model = None
    model_path = os.environ.get("FS_MODEL", "artifacts/model.pkl")
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            model = pickle.load(f)

    ctx = ServingContext(
        REGISTRY, store, build_row, ALL_FEATURE_NAMES, model,
        strict_ttl=os.environ.get("FS_STRICT_TTL", "0") == "1",
    )
    return create_app(ctx)
