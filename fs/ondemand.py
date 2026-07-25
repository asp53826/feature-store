"""On-demand transforms: request data combined with stored features.

The interesting features in fraud are ratios. "£400" means nothing; "£400 on a
card whose 7-day average is £22" means a great deal. The amount arrives in the
request, the average comes from the store, and the feature is a function of
both.

This is also where train/serve skew is most likely to appear, because the
combination is the one piece that can't be precomputed. It has to run at
request time in serving, and over historical rows in training, and if those are
two separate implementations they will diverge. So there is one implementation,
registered here, and both paths call it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class OnDemandFeature:
    name: str
    # (request, stored_features) -> value. must be pure, no clocks, no io.
    fn: Callable[[dict, dict], float]
    inputs: tuple[str, ...] = ()
    description: str = ""


class OnDemandRegistry:
    def __init__(self):
        self._features: dict[str, OnDemandFeature] = {}

    def register(self, feature: OnDemandFeature) -> OnDemandFeature:
        if feature.name in self._features:
            raise ValueError(f"on-demand feature {feature.name} already registered")
        self._features[feature.name] = feature
        return feature

    def add(self, name: str, inputs: tuple[str, ...] = (), description: str = ""):
        def deco(fn):
            self.register(OnDemandFeature(name, fn, inputs, description))
            return fn

        return deco

    @property
    def names(self) -> list[str]:
        return sorted(self._features)

    def compute(self, request: dict, stored: dict) -> dict[str, float]:
        out = {}
        for name in self.names:
            f = self._features[name]
            missing = [i for i in f.inputs if i not in stored]
            if missing:
                # a missing stored input means the entity is new or the
                # pipeline is behind. 0.0 is the documented fallback, and
                # serving reports it rather than hiding it.
                out[name] = 0.0
                continue
            out[name] = float(f.fn(request, stored))
        return out


def safe_ratio(numerator: float, denominator: float, floor: float = 1.0) -> float:
    return float(numerator) / (float(denominator) + floor)


def log1p(x: float) -> float:
    return math.log1p(max(float(x), 0.0))
