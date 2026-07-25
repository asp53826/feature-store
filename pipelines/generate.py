"""Synthetic card transaction stream.

Generated rather than downloaded, and that's a deliberate call worth defending.
The thing being demonstrated is that a leaky pipeline produces an inflated
offline score. To *prove* that, the ground truth has to be known: which events
are fraud, and exactly which signals a model is entitled to see at each point
in time. A public dataset gives you labels but not that second part, so a
leakage gap measured on one is an argument rather than a proof.

The generator is not a toy though. It has the properties that make time
correctness hard:

  - fraud arrives in bursts on a compromised card, so recent-history features
    are genuinely predictive and genuinely time sensitive
  - transaction rates follow a daily cycle, so fixed windows contain wildly
    different event counts depending on hour
  - the fraud rate drifts upward over the simulated period, which is what the
    drift monitor is supposed to notice
  - amounts are lognormal per card, so per-entity normalization matters
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass, field

DAY = 86400.0
HOUR = 3600.0

MERCHANTS = [
    ("grocery", 0.002), ("fuel", 0.003), ("restaurant", 0.004),
    ("retail", 0.006), ("electronics", 0.02), ("travel", 0.015),
    ("gambling", 0.06), ("crypto", 0.09), ("giftcard", 0.11),
]


@dataclass
class Card:
    card_id: str
    home_amount_mu: float
    home_amount_sigma: float
    daily_rate: float
    compromised_at: float | None = None
    compromise_ends: float | None = None
    favourite: list[str] = field(default_factory=list)


def build_cards(n: int, rng: random.Random) -> list[Card]:
    cards = []
    for i in range(n):
        cards.append(
            Card(
                card_id=f"card_{i:05d}",
                home_amount_mu=rng.uniform(2.5, 4.2),
                home_amount_sigma=rng.uniform(0.4, 1.0),
                daily_rate=max(0.4, rng.lognormvariate(0.7, 0.6)),
                favourite=rng.sample([m for m, _ in MERCHANTS], k=3),
            )
        )
    return cards


def diurnal(t: float) -> float:
    """Transactions cluster in waking hours. Peaks early evening."""
    hour = (t % DAY) / HOUR
    return 0.25 + 0.95 * math.exp(-((hour - 18.0) ** 2) / 30.0) + 0.35 * math.exp(
        -((hour - 12.0) ** 2) / 12.0
    )


def generate(n_cards: int = 800, days: float = 30.0, seed: int = 0,
             base_fraud_rate: float = 0.004, drift: float = 2.5,
             compromise_prob: float = 0.05):
    """Yields transactions in timestamp order.

    Emitted in order because that's what a real stream looks like and what the
    streaming engine expects. Out of order arrival is exercised separately in
    the tests.
    """
    rng = random.Random(seed)
    cards = build_cards(n_cards, rng)
    horizon = days * DAY

    for card in cards:
        if rng.random() < compromise_prob:
            card.compromised_at = rng.uniform(0.15 * horizon, 0.95 * horizon)
            card.compromise_ends = card.compromised_at + rng.uniform(2 * HOUR, 30 * HOUR)

    events = []
    for card in cards:
        t = rng.uniform(0, DAY)
        while t < horizon:
            gap = rng.expovariate(card.daily_rate / DAY * diurnal(t))
            t += max(gap, 1.0)
            if t >= horizon:
                break

            compromised = (
                card.compromised_at is not None
                and card.compromised_at <= t <= card.compromise_ends
            )

            if compromised and rng.random() < 0.55:
                # a compromised card gets hit fast, on risky merchants, for
                # unusual amounts. this burst is exactly the pattern that
                # trailing window features are supposed to catch.
                merchant = rng.choice(["crypto", "giftcard", "gambling", "electronics"])
                amount = round(math.exp(card.home_amount_mu + rng.uniform(1.0, 2.4)), 2)
                is_fraud = 1
                t += rng.expovariate(1 / 240.0)  # rapid successive attempts
            else:
                merchant = (rng.choice(card.favourite) if rng.random() < 0.7
                            else rng.choice([m for m, _ in MERCHANTS]))
                amount = round(math.exp(rng.gauss(card.home_amount_mu,
                                                  card.home_amount_sigma)), 2)
                risk = dict(MERCHANTS)[merchant]
                # fraud rate drifts upward across the period, which is what the
                # monitoring stage should flag
                ramp = 1.0 + drift * (t / horizon)
                is_fraud = int(rng.random() < base_fraud_rate * ramp * (1 + risk * 40))

            events.append({
                "transaction_id": f"tx_{len(events):08d}",
                "card_id": card.card_id,
                "merchant_category": merchant,
                "amount": amount,
                "event_timestamp": round(t, 3),
                "is_fraud": is_fraud,
            })

    events.sort(key=lambda e: e["event_timestamp"])
    for i, e in enumerate(events):
        e["transaction_id"] = f"tx_{i:08d}"
    return events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", type=int, default=800)
    ap.add_argument("--days", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--base-fraud-rate", type=float, default=0.004)
    ap.add_argument("--compromise-prob", type=float, default=0.05)
    ap.add_argument("--out", default="data/transactions.jsonl")
    args = ap.parse_args()

    events = generate(args.cards, args.days, args.seed,
                      base_fraud_rate=args.base_fraud_rate,
                      compromise_prob=args.compromise_prob)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")

    frauds = sum(e["is_fraud"] for e in events)
    print(f"{len(events)} transactions, {frauds} fraud ({frauds / len(events):.2%}), "
          f"{args.cards} cards, {args.days} days -> {args.out}")


if __name__ == "__main__":
    main()
