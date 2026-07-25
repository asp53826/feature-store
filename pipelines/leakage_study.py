#!/usr/bin/env python3
"""How bad is leakage, and when?

One number from one dataset is an anecdote. Leakage inflates offline scores by
letting the model see the future, so the size of the inflation should depend on
how much of the real signal lives in the historical features in the first
place. If almost all the signal is in the request itself (this transaction's
amount and merchant), a leaky history barely matters. If the signal is in the
card's recent behaviour, it matters a lot.

That's a testable prediction rather than a slogan, so this sweeps the fraud
regime and reports the gap in each.

  python pipelines/leakage_study.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fs.pit import leaky_join, point_in_time_join  # noqa: E402
from pipelines.features import ALL_FEATURE_NAMES, VIEWS  # noqa: E402
from pipelines.generate import generate  # noqa: E402
from pipelines.train import build_logs, fit_and_score, time_split, to_matrix  # noqa: E402

REGIMES = [
    # name, base random fraud rate, share of cards ever compromised
    ("burst-dominated", 0.0008, 0.10),
    ("mixed", 0.004, 0.05),
    ("noise-dominated", 0.010, 0.02),
]


def run_one(events, seed, train_fraction=0.7):
    train_ev, test_ev, _ = time_split(events, train_fraction)
    if not train_ev or not test_ev:
        return None
    y_tr = np.array([e["is_fraud"] for e in train_ev])
    y_te = np.array([e["is_fraud"] for e in test_ev])
    if y_tr.sum() < 20 or y_te.sum() < 10:
        return None

    train_logs = build_logs(train_ev)
    all_logs = build_logs(events)
    spine_tr = [(e["card_id"], e["event_timestamp"]) for e in train_ev]
    spine_te = [(e["card_id"], e["event_timestamp"]) for e in test_ev]
    names = ALL_FEATURE_NAMES

    X_tr_pit = to_matrix(point_in_time_join(VIEWS, train_logs, spine_tr), train_ev, names)
    X_te_pit = to_matrix(point_in_time_join(VIEWS, all_logs, spine_te), test_ev, names)
    X_tr_lk = to_matrix(leaky_join(VIEWS, train_logs, spine_tr), train_ev, names)
    X_te_lk = to_matrix(leaky_join(VIEWS, all_logs, spine_te), test_ev, names)

    _, pit = fit_and_score(X_tr_pit, y_tr, [(X_te_pit, y_te)], seed)
    _, leak = fit_and_score(X_tr_lk, y_tr, [(X_te_lk, y_te), (X_te_pit, y_te)], seed)

    # how much of the honest signal comes from stored history rather than from
    # the request itself. this is the quantity the hypothesis is about.
    req_only = [i for i, n in enumerate(names) if n.startswith("req__")]
    _, req = fit_and_score(X_tr_pit[:, req_only], y_tr,
                           [(X_te_pit[:, req_only], y_te)], seed)

    return {
        "n_events": len(events),
        "fraud_rate": round(float(np.mean([e["is_fraud"] for e in events])), 5),
        "pit_auc": pit[0]["auc"],
        "leaky_reported_auc": leak[0]["auc"],
        "leaky_actual_auc": leak[1]["auc"],
        "request_only_auc": req[0]["auc"],
        "history_contribution": round(pit[0]["auc"] - req[0]["auc"], 4),
        "offline_inflation": round(leak[0]["auc"] - leak[1]["auc"], 4),
        "cost_of_leakage": round(pit[0]["auc"] - leak[1]["auc"], 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", type=int, default=1200)
    ap.add_argument("--days", type=float, default=45.0)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default="artifacts/leakage_study.json")
    args = ap.parse_args()

    rows = []
    for name, rate, prob in REGIMES:
        runs = []
        for seed in range(args.seeds):
            events = generate(args.cards, args.days, seed,
                              base_fraud_rate=rate, compromise_prob=prob)
            r = run_one(events, seed)
            if r:
                runs.append(r)
        if not runs:
            continue
        agg = {"regime": name, "seeds": len(runs)}
        for k in ("fraud_rate", "pit_auc", "leaky_reported_auc", "leaky_actual_auc",
                  "request_only_auc", "history_contribution", "offline_inflation",
                  "cost_of_leakage"):
            agg[k] = round(float(np.mean([r[k] for r in runs])), 4)
        agg["inflation_std"] = round(float(np.std([r["offline_inflation"] for r in runs])), 4)
        rows.append(agg)
        print(f"  {name} done ({len(runs)} seeds)")

    print()
    cols = [("regime", 18), ("fraud_rate", 12), ("request_only_auc", 18),
            ("history_contribution", 22), ("pit_auc", 10),
            ("leaky_reported_auc", 20), ("leaky_actual_auc", 18),
            ("offline_inflation", 19)]
    head = "".join(n[:w].ljust(w + 1) if i == 0 else n[:w].rjust(w + 1)
                   for i, (n, w) in enumerate(cols))
    print(head)
    print("-" * len(head))
    for r in rows:
        line = ""
        for i, (n, w) in enumerate(cols):
            v = r[n]
            line += str(v).ljust(w + 1) if i == 0 else str(v).rjust(w + 1)
        print(line)

    print("\nhistory_contribution = pit_auc - request_only_auc, ie how much the")
    print("stored features add over the transaction's own attributes.")
    print("offline_inflation    = what the leaky pipeline reports minus what it delivers.")
    if len(rows) >= 2:
        a, b = rows[0], rows[-1]
        print(f"\n{a['regime']}: history adds {a['history_contribution']:+.4f} AUC, "
              f"leakage inflates by {a['offline_inflation']:+.4f}")
        print(f"{b['regime']}: history adds {b['history_contribution']:+.4f} AUC, "
              f"leakage inflates by {b['offline_inflation']:+.4f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "regimes": rows}, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
