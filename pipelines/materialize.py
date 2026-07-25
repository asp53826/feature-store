#!/usr/bin/env python3
"""Replay events through the streaming engine to populate the online store.

This is the bridge between the two halves. Training reads history offline;
serving reads the latest value online. Materialization is what puts the latest
value there, and it uses the streaming engine rather than a separate batch
writer specifically so the values match what a live stream would have produced.

Also runs the drift check, because the moment you have a baseline window and a
current window materialized, comparing them is nearly free.

  python pipelines/materialize.py --events data/transactions.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fs.monitoring import check_drift, check_freshness, format_drift  # noqa: E402
from fs.online import get_online_store  # noqa: E402
from fs.stream import EventStream, StreamEngine  # noqa: E402
from pipelines.features import REGISTRY, VIEWS  # noqa: E402


def load_events(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def materialize(events, store, views=VIEWS, through_stream: bool = True):
    engines = []
    for view in views:
        engine = StreamEngine(view, store)
        if through_stream:
            stream = EventStream(view.source)
            for e in events:
                stream.append(str(e[view.entity.join_key]), e, e[view.timestamp_field])
            engine.run_to_completion(stream)
        else:
            for e in events:
                engine.apply(e, e[view.timestamp_field])
        engines.append(engine)
    return engines


def drift_windows(events, views, split: float = 0.5):
    """Feature distributions from the first half vs the second half.

    Both computed with the streaming engine, so the comparison is between two
    time periods rather than between two implementations.
    """
    cut = int(len(events) * split)
    halves = []
    for chunk in (events[:cut], events[cut:]):
        samples: dict[str, list[float]] = {}
        for view in views:
            engine = StreamEngine(view, get_online_store("memory"))
            for e in chunk:
                values = engine.apply(e, e[view.timestamp_field])
                for k, v in values.items():
                    samples.setdefault(k, []).append(v)
        halves.append(samples)
    return halves


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="data/transactions.jsonl")
    ap.add_argument("--online", default="memory")
    ap.add_argument("--drift", action="store_true", default=True)
    ap.add_argument("--no-drift", dest="drift", action="store_false")
    args = ap.parse_args()

    events = load_events(args.events)
    store = get_online_store(args.online)

    t0 = time.perf_counter()
    engines = materialize(events, store)
    took = time.perf_counter() - t0

    print(f"materialized {len(events)} events into {args.online} in {took:.1f}s "
          f"({len(events) / took:,.0f} events/s)")
    for e in engines:
        print(f"  {json.dumps(e.stats())}")
    print(f"  store: {json.dumps(store.stats())}")

    keys = store.keys(VIEWS[0].name)[:500]
    now = max(e["event_timestamp"] for e in events)
    for view in VIEWS:
        rep = check_freshness(store, view, keys, now=now)
        status = "healthy" if rep.healthy else "DEGRADED"
        print(f"  freshness {view.name}: {status} "
              f"(missing {rep.missing}, stale {rep.stale} of {rep.checked}, "
              f"worst age {rep.max_age_seconds:.0f}s vs ttl {rep.ttl_seconds}s)")

    if args.drift:
        print("\ndrift, first half vs second half of the period:")
        baseline, current = drift_windows(events, VIEWS)
        results = check_drift(baseline, current)
        print(format_drift(results))
        drifted = [r.feature for r in results if r.drifted]
        print(f"\n{len(drifted)} of {len(results)} features drifted: "
              f"{', '.join(drifted) if drifted else 'none'}")

        # The comparison that matters alongside it. Feature drift measures
        # P(x) moving; concept drift is P(y|x) moving, and PSI is structurally
        # blind to it. Reporting both stops "no drift detected" from being
        # read as "nothing changed".
        cut = len(events) // 2
        a = sum(e["is_fraud"] for e in events[:cut]) / max(cut, 1)
        b = sum(e["is_fraud"] for e in events[cut:]) / max(len(events) - cut, 1)
        print(f"\nlabel rate: {a:.3%} -> {b:.3%} ({b / a if a else 0:.2f}x)")
        if b > a * 1.2 and not drifted:
            print("  concept drift with no feature drift: the inputs look the same,")
            print("  the relationship changed. only delayed labels can catch this.")

    print(f"\nregistry version {REGISTRY.version()}")


if __name__ == "__main__":
    main()
