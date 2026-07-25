#!/usr/bin/env python3
"""Train the fraud model, and measure what leakage actually costs.

The experiment, which is the point of the whole repo:

  1. build a training set with a point-in-time correct as-of join
  2. build the same training set with the leaky groupby-and-merge everybody
     writes the first time
  3. train the same model on both
  4. score both on a *time based* holdout using point-in-time features, because
     point-in-time features are the only thing production can actually supply

Step 4 is the part that usually gets skipped. The leaky pipeline evaluates its
leaky model on leaky test features, reports a great number, ships, and then
nobody can explain why production is worse.

  python pipelines/train.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fs.pit import EventLog, leaky_join, point_in_time_join  # noqa: E402
from pipelines.features import ALL_FEATURE_NAMES, REGISTRY, VIEWS, build_row  # noqa: E402


def load_events(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_logs(events: list[dict]) -> dict[str, EventLog]:
    logs = {}
    for view in VIEWS:
        log = EventLog(view.timestamp_field, view.entity.join_key)
        log.extend(events)
        logs[view.name] = log
    return logs


def to_matrix(stored_rows: list[dict], events: list[dict], names: list[str]) -> np.ndarray:
    """Assemble full vectors through the same build_row serving uses.

    Training does not get its own copy of the request encoding or the on-demand
    transforms. That's the whole point: one implementation, so there is nothing
    for train and serve to disagree about.
    """
    return np.array(
        [[build_row(ev, stored).get(n, 0.0) for n in names]
         for stored, ev in zip(stored_rows, events)],
        dtype=np.float64,
    )


def time_split(events: list[dict], train_fraction: float):
    """Split by time, never at random.

    A random split lets the model train on tomorrow and test on yesterday,
    which inflates the score for exactly the same reason leaky features do.
    """
    cutoff = np.quantile([e["event_timestamp"] for e in events], train_fraction)
    train = [e for e in events if e["event_timestamp"] < cutoff]
    test = [e for e in events if e["event_timestamp"] >= cutoff]
    return train, test, float(cutoff)


def fit_and_score(X_tr, y_tr, X_te_list, seed=0):
    """One model, scored against several different test matrices."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import average_precision_score, roc_auc_score

    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.08, max_depth=6, random_state=seed
    )
    model.fit(X_tr, y_tr)
    out = []
    for X_te, y_te in X_te_list:
        p = model.predict_proba(X_te)[:, 1]
        out.append({
            "auc": round(roc_auc_score(y_te, p), 4),
            "average_precision": round(average_precision_score(y_te, p), 4),
        })
    return model, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--events", default="data/transactions.jsonl")
    ap.add_argument("--train-fraction", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="artifacts")
    args = ap.parse_args()

    events = load_events(args.events)
    train_ev, test_ev, cutoff = time_split(events, args.train_fraction)
    print(f"{len(events)} events, split at t={cutoff:.0f}s "
          f"({len(train_ev)} train / {len(test_ev)} test)")
    print(f"fraud rate: train {np.mean([e['is_fraud'] for e in train_ev]):.3%}, "
          f"test {np.mean([e['is_fraud'] for e in test_ev]):.3%}")
    print(f"registry version {REGISTRY.version()}, "
          f"{len(ALL_FEATURE_NAMES)} features")

    # Feature computation only ever sees the training window when building the
    # training set. Letting it see test-period events would be a second, more
    # subtle leak on top of the one being demonstrated.
    train_logs = build_logs(train_ev)
    all_logs = build_logs(events)

    names = ALL_FEATURE_NAMES
    y_train = np.array([e["is_fraud"] for e in train_ev])
    y_test = np.array([e["is_fraud"] for e in test_ev])

    spine_tr = [(e["card_id"], e["event_timestamp"]) for e in train_ev]
    spine_te = [(e["card_id"], e["event_timestamp"]) for e in test_ev]

    t0 = time.perf_counter()
    X_tr_pit = to_matrix(point_in_time_join(VIEWS, train_logs, spine_tr), train_ev, names)
    X_te_pit = to_matrix(point_in_time_join(VIEWS, all_logs, spine_te), test_ev, names)
    pit_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    X_tr_leak = to_matrix(leaky_join(VIEWS, train_logs, spine_tr), train_ev, names)
    X_te_leak = to_matrix(leaky_join(VIEWS, all_logs, spine_te), test_ev, names)
    leak_seconds = time.perf_counter() - t0

    print(f"\nas-of join: {pit_seconds:.1f}s for {len(spine_tr) + len(spine_te)} rows "
          f"x {len(names)} features (leaky join: {leak_seconds:.1f}s)")

    _, pit_scores = fit_and_score(X_tr_pit, y_train, [(X_te_pit, y_test)], args.seed)
    _, leak_scores = fit_and_score(
        X_tr_leak, y_train, [(X_te_leak, y_test), (X_te_pit, y_test)], args.seed
    )

    correct = pit_scores[0]
    reported = leak_scores[0]   # what the leaky pipeline puts in the slide deck
    reality = leak_scores[1]    # what that same model does on production features

    print()
    print(f"{'pipeline':<44}{'AUC':>9}{'avg precision':>16}")
    print("-" * 69)
    print(f"{'point-in-time correct (honest)':<44}"
          f"{correct['auc']:>9.4f}{correct['average_precision']:>16.4f}")
    print(f"{'leaky, evaluated on leaky features':<44}"
          f"{reported['auc']:>9.4f}{reported['average_precision']:>16.4f}")
    print(f"{'leaky model, evaluated on real features':<44}"
          f"{reality['auc']:>9.4f}{reality['average_precision']:>16.4f}")

    inflation = reported["auc"] - reality["auc"]
    cost = correct["auc"] - reality["auc"]
    print(f"\noffline inflation from leakage: {inflation:+.4f} AUC "
          f"({reported['auc']:.4f} reported vs {reality['auc']:.4f} real)")
    print(f"cost of shipping the leaky model: {cost:+.4f} AUC vs doing it correctly")

    os.makedirs(args.out, exist_ok=True)
    report = {
        "registry_version": REGISTRY.version(),
        "features": names,
        "n_train": len(train_ev),
        "n_test": len(test_ev),
        "split_timestamp": cutoff,
        "point_in_time": correct,
        "leaky_reported": reported,
        "leaky_actual": reality,
        "offline_inflation_auc": round(inflation, 4),
        "cost_of_leakage_auc": round(cost, 4),
        "pit_join_seconds": round(pit_seconds, 2),
    }
    with open(os.path.join(args.out, "training_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    np.save(os.path.join(args.out, "X_train_pit.npy"), X_tr_pit)
    np.save(os.path.join(args.out, "X_test_pit.npy"), X_te_pit)
    print(f"\nwrote {args.out}/training_report.json")


if __name__ == "__main__":
    main()
