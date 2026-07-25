"""Feature definitions.

One definition, two execution paths. The batch path replays history to build
training sets, the streaming path updates the same feature as events arrive.
If those two ever disagree the model trains on one thing and predicts on
another, which is the single most common way an ML system fails quietly.

So aggregations are declared here as data, not written twice as code. The batch
and stream engines both consume these objects, and a test asserts they produce
identical values.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum


class Agg(str, Enum):
    COUNT = "count"
    SUM = "sum"
    MEAN = "mean"
    MIN = "min"
    MAX = "max"
    STDDEV = "stddev"
    # distinct-count over the window, useful for "how many merchants did this
    # card touch in the last hour"
    DISTINCT = "distinct"


@dataclass(frozen=True)
class Entity:
    """The thing a feature is about. Its key is what you join and look up on."""

    name: str
    join_key: str
    description: str = ""


@dataclass(frozen=True)
class Aggregation:
    """A windowed aggregation over an event field.

    window_seconds is a trailing window ending at the event's own timestamp.
    Ending at the event, not at wall clock, is what makes the batch path
    reproducible: re-running it next week has to give the same answer.
    """

    name: str
    agg: Agg
    field: str | None = None  # None only valid for COUNT
    window_seconds: int = 3600

    def __post_init__(self):
        if self.agg is not Agg.COUNT and not self.field:
            raise ValueError(f"{self.agg.value} needs a field to aggregate")
        if self.window_seconds <= 0:
            raise ValueError("window_seconds must be positive")


@dataclass
class FeatureView:
    """A set of aggregations over one event source, keyed by one entity.

    ttl_seconds is how stale a value may be before serving refuses to trust it.
    Without it a dead upstream job looks exactly like a quiet one, and the
    model keeps scoring on week-old features.
    """

    name: str
    entity: Entity
    source: str
    timestamp_field: str
    aggregations: list[Aggregation]
    ttl_seconds: int = 86400
    description: str = ""

    @property
    def feature_names(self) -> list[str]:
        return [f"{self.name}__{a.name}" for a in self.aggregations]

    def max_window(self) -> int:
        return max(a.window_seconds for a in self.aggregations)

    def version(self) -> str:
        """Hash of everything that affects the computed values.

        Changing a window or adding an aggregation changes this, which is how
        the store can refuse to serve features materialized by an older
        definition against a model trained on a newer one.
        """
        blob = json.dumps(
            {
                "name": self.name,
                "entity": self.entity.join_key,
                "source": self.source,
                "timestamp_field": self.timestamp_field,
                "aggregations": [asdict(a) for a in
                                 sorted(self.aggregations, key=lambda x: x.name)],
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.blake2b(blob.encode(), digest_size=8).hexdigest()


@dataclass
class Registry:
    """The catalogue. Everything else takes its definitions from here."""

    views: dict[str, FeatureView] = field(default_factory=dict)

    def register(self, view: FeatureView) -> FeatureView:
        existing = self.views.get(view.name)
        if existing and existing.version() != view.version():
            raise ValueError(
                f"feature view {view.name} already registered with a different "
                f"definition ({existing.version()} vs {view.version()}). "
                f"bump the name rather than silently changing what it means."
            )
        self.views[view.name] = view
        return view

    def get(self, name: str) -> FeatureView:
        if name not in self.views:
            raise KeyError(f"no feature view named {name}")
        return self.views[name]

    def feature_names(self, views: list[str] | None = None) -> list[str]:
        names = []
        for v in (views or sorted(self.views)):
            names.extend(self.views[v].feature_names)
        return names

    def resolve(self, feature: str) -> tuple[FeatureView, Aggregation]:
        view_name, _, agg_name = feature.partition("__")
        view = self.get(view_name)
        for a in view.aggregations:
            if a.name == agg_name:
                return view, a
        raise KeyError(f"no feature named {feature}")

    def version(self) -> str:
        h = hashlib.blake2b(digest_size=8)
        for name in sorted(self.views):
            h.update(name.encode())
            h.update(self.views[name].version().encode())
        return h.hexdigest()
