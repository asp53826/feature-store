"""Point-in-time correctness.

The property under test is simple to state and easy to get wrong: a feature
computed for a row at time T must depend only on events strictly before T.
"""

import pytest

from fs.definitions import Agg, Aggregation, Entity, FeatureView, Registry
from fs.pit import EventLog, compute_features, leaky_join, point_in_time_join

card = Entity("card", "card_id")

view = FeatureView(
    name="v",
    entity=card,
    source="tx",
    timestamp_field="ts",
    aggregations=[
        Aggregation("count_1h", Agg.COUNT, window_seconds=3600),
        Aggregation("sum_1h", Agg.SUM, "amount", 3600),
        Aggregation("mean_1h", Agg.MEAN, "amount", 3600),
        Aggregation("max_1h", Agg.MAX, "amount", 3600),
        Aggregation("std_1h", Agg.STDDEV, "amount", 3600),
        Aggregation("merchants_1h", Agg.DISTINCT, "merchant", 3600),
    ],
)

EVENTS = [
    {"card_id": "a", "ts": 100.0, "amount": 10.0, "merchant": "x"},
    {"card_id": "a", "ts": 200.0, "amount": 20.0, "merchant": "y"},
    {"card_id": "a", "ts": 300.0, "amount": 30.0, "merchant": "x"},
    {"card_id": "a", "ts": 9000.0, "amount": 99.0, "merchant": "z"},
    {"card_id": "b", "ts": 150.0, "amount": 5.0, "merchant": "x"},
]


def log(events=None):
    lg = EventLog("ts", "card_id")
    lg.extend(events if events is not None else EVENTS)
    return lg


def test_window_excludes_the_row_itself():
    """At serving time the transaction being scored hasn't happened yet, so
    training must not count it either. This off-by-one is the whole bug."""
    f = compute_features(view, log(), "a", as_of=300.0)
    assert f["v__count_1h"] == 2  # the events at 100 and 200, not the one at 300
    assert f["v__sum_1h"] == 30.0


def test_window_excludes_events_after():
    f = compute_features(view, log(), "a", as_of=250.0)
    assert f["v__count_1h"] == 2
    assert f["v__max_1h"] == 20.0  # not the 30 that arrives later


def test_window_excludes_events_older_than_the_window():
    f = compute_features(view, log(), "a", as_of=9000.0)
    # everything before 5400 has aged out
    assert f["v__count_1h"] == 0
    assert f["v__sum_1h"] == 0.0


def test_first_ever_event_gets_empty_features():
    f = compute_features(view, log(), "a", as_of=100.0)
    assert f["v__count_1h"] == 0
    assert f["v__mean_1h"] == 0.0


def test_unknown_entity_is_empty_not_an_error():
    f = compute_features(view, log(), "does-not-exist", as_of=500.0)
    assert all(v == 0.0 for v in f.values())


def test_entities_do_not_bleed_into_each_other():
    f = compute_features(view, log(), "b", as_of=1000.0)
    assert f["v__count_1h"] == 1 and f["v__sum_1h"] == 5.0


def test_aggregation_values():
    f = compute_features(view, log(), "a", as_of=350.0)
    assert f["v__count_1h"] == 3
    assert f["v__sum_1h"] == 60.0
    assert f["v__mean_1h"] == 20.0
    assert f["v__max_1h"] == 30.0
    assert f["v__merchants_1h"] == 2  # x and y, x appears twice
    assert f["v__std_1h"] == pytest.approx(10.0)


def test_stddev_of_one_observation_is_zero_not_nan():
    f = compute_features(view, log(), "b", as_of=1000.0)
    assert f["v__std_1h"] == 0.0


def test_features_are_monotone_in_as_of_for_counts():
    """Counting over a trailing window can go down as events age out, but
    within a window shorter than the gap it must be non decreasing."""
    lg = log()
    counts = [compute_features(view, lg, "a", t)["v__count_1h"]
              for t in (100.0, 150.0, 250.0, 350.0)]
    assert counts == [0, 1, 2, 3]


def test_recomputing_gives_the_same_answer():
    """Training sets get rebuilt. If the answer moves, every comparison
    between two model versions is meaningless."""
    lg = log()
    a = compute_features(view, lg, "a", 350.0)
    b = compute_features(view, lg, "a", 350.0)
    assert a == b


def test_insertion_order_does_not_matter():
    forward = compute_features(view, log(EVENTS), "a", 350.0)
    backward = compute_features(view, log(list(reversed(EVENTS))), "a", 350.0)
    assert forward == backward


def test_late_arriving_event_lands_in_the_right_window():
    lg = log()
    lg.add({"card_id": "a", "ts": 250.0, "amount": 7.0, "merchant": "q"})
    f = compute_features(view, lg, "a", 350.0)
    assert f["v__count_1h"] == 4 and f["v__sum_1h"] == 67.0


# ---------------------------------------------------------- the leak itself

def test_leaky_join_sees_the_future_and_the_correct_one_does_not():
    """Same rows, same aggregations. The only difference is time discipline."""
    spine = [("a", 150.0)]
    correct = point_in_time_join([view], {"v": log()}, spine)[0]
    leaky = leaky_join([view], {"v": log()}, spine)[0]

    assert correct["v__count_1h"] == 1        # only the event at 100
    assert leaky["v__count_1h"] == 4          # every event the card ever had
    assert leaky["v__max_1h"] == 99.0         # from 9000s in the future
    assert correct["v__max_1h"] == 10.0


def test_leaky_join_is_constant_across_time_for_an_entity():
    """The tell: a leaky feature doesn't change as the row moves through time,
    because it was never a function of time to begin with."""
    logs = {"v": log()}
    rows = leaky_join([view], logs, [("a", 150.0), ("a", 250.0), ("a", 9000.0)])
    assert rows[0] == rows[1] == rows[2]

    correct = point_in_time_join([view], logs, [("a", 150.0), ("a", 250.0)])
    assert correct[0] != correct[1]


def test_point_in_time_join_shape():
    spine = [("a", 350.0), ("b", 1000.0), ("c", 50.0)]
    rows = point_in_time_join([view], {"v": log()}, spine)
    assert len(rows) == 3
    assert set(rows[0]) == set(view.feature_names)


# ---------------------------------------------------------- definitions

def test_view_version_changes_when_a_window_changes():
    a = FeatureView("v", card, "tx", "ts", [Aggregation("c", Agg.COUNT, window_seconds=3600)])
    b = FeatureView("v", card, "tx", "ts", [Aggregation("c", Agg.COUNT, window_seconds=7200)])
    assert a.version() != b.version()


def test_view_version_is_stable_across_aggregation_order():
    x = Aggregation("x", Agg.COUNT, window_seconds=60)
    y = Aggregation("y", Agg.SUM, "amount", 60)
    assert (FeatureView("v", card, "tx", "ts", [x, y]).version()
            == FeatureView("v", card, "tx", "ts", [y, x]).version())


def test_registry_rejects_a_silent_redefinition():
    r = Registry()
    r.register(FeatureView("v", card, "tx", "ts",
                           [Aggregation("c", Agg.COUNT, window_seconds=3600)]))
    with pytest.raises(ValueError, match="different definition"):
        r.register(FeatureView("v", card, "tx", "ts",
                               [Aggregation("c", Agg.COUNT, window_seconds=99)]))


def test_registry_allows_reregistering_the_same_thing():
    r = Registry()
    v = FeatureView("v", card, "tx", "ts", [Aggregation("c", Agg.COUNT, window_seconds=60)])
    r.register(v)
    r.register(v)
    assert len(r.views) == 1


def test_aggregation_requires_a_field_unless_counting():
    Aggregation("ok", Agg.COUNT)
    with pytest.raises(ValueError):
        Aggregation("bad", Agg.SUM)
    with pytest.raises(ValueError):
        Aggregation("bad", Agg.COUNT, window_seconds=0)


def test_resolve_feature_name():
    r = Registry()
    r.register(view)
    v, agg = r.resolve("v__sum_1h")
    assert v.name == "v" and agg.agg is Agg.SUM
    with pytest.raises(KeyError):
        r.resolve("v__nope")
