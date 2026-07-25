"""Drift and freshness monitoring.

Two failure modes that both look like silence:

  - the world moves and the model doesn't. Fraud patterns shift, the input
    distribution stops matching what was trained on, and accuracy decays with
    nothing in the logs to show for it.
  - the pipeline dies. Features stop updating, serving happily returns the last
    value it saw, and predictions are made on stale state. A TTL check turns
    that into an error instead of a silent wrong answer.

PSI is the industry default for the first one. It's crude but it has the
virtue of well known thresholds people actually act on, which a p-value does
not: a KS test on a million rows flags a difference nobody cares about.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field


@dataclass
class DriftResult:
    feature: str
    psi: float
    ks_statistic: float
    baseline_mean: float
    current_mean: float
    verdict: str

    @property
    def drifted(self) -> bool:
        return self.verdict != "stable"


# the conventional reading of PSI, and what most teams alert on
PSI_MINOR = 0.10
PSI_MAJOR = 0.25


def _quantile_edges(xs: list[float], bins: int) -> list[float]:
    """Bin by baseline quantiles, not by equal width.

    Equal-width bins on a skewed feature (transaction amounts, say) put almost
    everything in one bucket and PSI stops being able to see anything.
    """
    s = sorted(xs)
    if not s:
        return [0.0, 1.0]
    edges = [s[0] - 1e-9]
    for i in range(1, bins):
        q = s[min(len(s) - 1, int(len(s) * i / bins))]
        if q > edges[-1]:
            edges.append(q)
    edges.append(s[-1] + 1e-9)
    return edges


def _histogram(xs: list[float], edges: list[float]) -> list[float]:
    counts = [0] * (len(edges) - 1)
    for x in xs:
        lo, hi = 0, len(edges) - 1
        while lo < hi - 1:  # binary search for the bucket
            mid = (lo + hi) // 2
            if x >= edges[mid]:
                lo = mid
            else:
                hi = mid
        counts[min(lo, len(counts) - 1)] += 1
    total = sum(counts) or 1
    return [c / total for c in counts]


def population_stability_index(baseline: list[float], current: list[float],
                               bins: int = 10) -> float:
    """sum over bins of (curr - base) * ln(curr / base)."""
    if not baseline or not current:
        return 0.0
    edges = _quantile_edges(baseline, bins)
    b = _histogram(baseline, edges)
    c = _histogram(current, edges)
    eps = 1e-6  # empty buckets would otherwise send this to infinity
    return sum((ci - bi) * math.log((ci + eps) / (bi + eps)) for bi, ci in zip(b, c))


def ks_statistic(baseline: list[float], current: list[float]) -> float:
    """Largest gap between the two empirical CDFs. Distribution free."""
    if not baseline or not current:
        return 0.0
    a, b = sorted(baseline), sorted(current)
    i = j = 0
    best = 0.0
    while i < len(a) and j < len(b):
        x = min(a[i], b[j])
        while i < len(a) and a[i] <= x:
            i += 1
        while j < len(b) and b[j] <= x:
            j += 1
        best = max(best, abs(i / len(a) - j / len(b)))
    return best


def check_drift(baseline: dict[str, list[float]], current: dict[str, list[float]],
                bins: int = 10) -> list[DriftResult]:
    out = []
    for name in sorted(baseline):
        if name not in current:
            continue
        b, c = baseline[name], current[name]
        psi = population_stability_index(b, c, bins)
        verdict = ("major" if psi >= PSI_MAJOR
                   else "minor" if psi >= PSI_MINOR else "stable")
        out.append(
            DriftResult(
                feature=name,
                psi=round(psi, 4),
                ks_statistic=round(ks_statistic(b, c), 4),
                baseline_mean=round(sum(b) / len(b), 4) if b else 0.0,
                current_mean=round(sum(c) / len(c), 4) if c else 0.0,
                verdict=verdict,
            )
        )
    return sorted(out, key=lambda r: -r.psi)


@dataclass
class FreshnessReport:
    view: str
    checked: int
    missing: int
    stale: int
    max_age_seconds: float
    ttl_seconds: int
    problems: list[str] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return self.missing == 0 and self.stale == 0


def check_freshness(store, view, keys: list[str], now: float | None = None) -> FreshnessReport:
    now = now if now is not None else time.time()
    rows = store.read_many(view.name, keys)
    missing = stale = 0
    worst = 0.0
    problems = []
    for key, row in rows.items():
        if row is None:
            missing += 1
            if len(problems) < 10:
                problems.append(f"{key}: no features materialized")
            continue
        age = now - row.event_timestamp
        worst = max(worst, age)
        if age > view.ttl_seconds:
            stale += 1
            if len(problems) < 10:
                problems.append(f"{key}: {age:.0f}s old, ttl is {view.ttl_seconds}s")
    return FreshnessReport(view.name, len(keys), missing, stale, round(worst, 2),
                           view.ttl_seconds, problems)


def format_drift(results: list[DriftResult]) -> str:
    head = f"{'feature':<34}{'psi':>9}{'ks':>9}{'baseline':>12}{'current':>12}  verdict"
    lines = [head, "-" * len(head)]
    for r in results:
        lines.append(
            f"{r.feature:<34}{r.psi:>9.4f}{r.ks_statistic:>9.4f}"
            f"{r.baseline_mean:>12.3f}{r.current_mean:>12.3f}  {r.verdict}"
        )
    return "\n".join(lines)
