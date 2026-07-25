"""The feature definitions this project actually uses.

Declared once, in one place. Training, streaming, serving and monitoring all
import from here, which is the point: there is no second copy to drift from.
"""

from __future__ import annotations

from fs.definitions import Agg, Aggregation, Entity, FeatureView, Registry
from fs.ondemand import OnDemandRegistry, safe_ratio

HOUR = 3600
DAY = 86400

card = Entity("card", "card_id", "a payment card")

# Velocity: how hard is this card being used right now. Compromised cards get
# hammered in short bursts, so the 1h and 24h counts diverging is the signal.
card_velocity = FeatureView(
    name="card_velocity",
    entity=card,
    source="transactions",
    timestamp_field="event_timestamp",
    ttl_seconds=6 * HOUR,
    description="transaction velocity per card over trailing windows",
    aggregations=[
        Aggregation("txn_count_1h", Agg.COUNT, window_seconds=HOUR),
        Aggregation("txn_count_24h", Agg.COUNT, window_seconds=DAY),
        Aggregation("txn_count_7d", Agg.COUNT, window_seconds=7 * DAY),
        Aggregation("distinct_merchants_1h", Agg.DISTINCT, "merchant_category", HOUR),
        Aggregation("distinct_merchants_24h", Agg.DISTINCT, "merchant_category", DAY),
    ],
)

# Spend shape: an amount is only unusual relative to the card's own history,
# so the model gets the recent mean and spread to compare against.
card_spend = FeatureView(
    name="card_spend",
    entity=card,
    source="transactions",
    timestamp_field="event_timestamp",
    ttl_seconds=6 * HOUR,
    description="spend distribution per card over trailing windows",
    aggregations=[
        Aggregation("amount_sum_1h", Agg.SUM, "amount", HOUR),
        Aggregation("amount_sum_24h", Agg.SUM, "amount", DAY),
        Aggregation("amount_mean_24h", Agg.MEAN, "amount", DAY),
        Aggregation("amount_max_24h", Agg.MAX, "amount", DAY),
        Aggregation("amount_std_7d", Agg.STDDEV, "amount", 7 * DAY),
        Aggregation("amount_mean_7d", Agg.MEAN, "amount", 7 * DAY),
    ],
)


def build_registry() -> Registry:
    r = Registry()
    r.register(card_velocity)
    r.register(card_spend)
    return r


REGISTRY = build_registry()
VIEWS = [card_velocity, card_spend]


# ---------------------------------------------------------------- request data

# Attributes of the transaction being scored. These arrive in the request, so
# they need no store, but they still have to be declared in one place or
# training and serving will encode them differently.
MERCHANT_RISK = {
    "grocery": 0.002, "fuel": 0.003, "restaurant": 0.004, "retail": 0.006,
    "electronics": 0.02, "travel": 0.015, "gambling": 0.06, "crypto": 0.09,
    "giftcard": 0.11,
}

REQUEST_FEATURES = ["req__log_amount", "req__merchant_risk", "req__hour_of_day"]


def request_features(request: dict) -> dict[str, float]:
    import math

    ts = float(request.get("event_timestamp", 0.0))
    return {
        "req__log_amount": math.log1p(max(float(request.get("amount", 0.0)), 0.0)),
        "req__merchant_risk": MERCHANT_RISK.get(request.get("merchant_category", ""), 0.005),
        # fraud has a different daily rhythm than legitimate spend
        "req__hour_of_day": (ts % 86400) / 3600.0,
    }


# ------------------------------------------------------------ on-demand joins

ondemand = OnDemandRegistry()


@ondemand.add("od__amount_vs_mean_7d", ("card_spend__amount_mean_7d",),
              "how many times the card's usual spend this transaction is")
def _amount_vs_mean(request, stored):
    return safe_ratio(request.get("amount", 0.0), stored["card_spend__amount_mean_7d"])


@ondemand.add("od__amount_zscore_7d",
              ("card_spend__amount_mean_7d", "card_spend__amount_std_7d"),
              "standardized against the card's own recent spend distribution")
def _amount_z(request, stored):
    mu = stored["card_spend__amount_mean_7d"]
    sd = stored["card_spend__amount_std_7d"]
    return (float(request.get("amount", 0.0)) - mu) / (sd + 1.0)


@ondemand.add("od__amount_vs_max_24h", ("card_spend__amount_max_24h",),
              "is this the largest transaction the card has seen today")
def _amount_vs_max(request, stored):
    return safe_ratio(request.get("amount", 0.0), stored["card_spend__amount_max_24h"])


@ondemand.add("od__velocity_ratio",
              ("card_velocity__txn_count_1h", "card_velocity__txn_count_24h"),
              "burstiness: recent hour against the whole day")
def _velocity_ratio(request, stored):
    return safe_ratio(stored["card_velocity__txn_count_1h"] * 24.0,
                      stored["card_velocity__txn_count_24h"])


@ondemand.add("od__new_merchant_rate",
              ("card_velocity__distinct_merchants_1h", "card_velocity__txn_count_1h"),
              "spraying across merchants in a short window")
def _merchant_spread(request, stored):
    return safe_ratio(stored["card_velocity__distinct_merchants_1h"],
                      stored["card_velocity__txn_count_1h"], floor=0.5)


ALL_FEATURE_NAMES = REGISTRY.feature_names() + REQUEST_FEATURES + ondemand.names


def build_row(request: dict, stored: dict) -> dict[str, float]:
    """The one place a full feature vector is assembled.

    Training calls this per historical row, serving calls it per request. Same
    function, so there is nothing to keep in sync.
    """
    row = dict(stored)
    row.update(request_features(request))
    row.update(ondemand.compute(request, stored))
    return row
