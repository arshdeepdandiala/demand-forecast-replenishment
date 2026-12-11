import numpy as np
import pandas as pd
import pytest

from demand_replenishment.forecast import FEATURES, build_features
from demand_replenishment.ml import (
    DRIVERS,
    ITEM_CODES,
    add_drivers,
    elbow,
    fit,
    importance_by_group,
    item_codes,
    pick_k,
    promo_reference,
    season_clusters,
    seasonal_profiles,
)


@pytest.fixture
def toy():
    """Three items over 140 days. B is on promotion (half price) in the last two weeks."""
    dates = pd.date_range("2016-01-04", periods=140)  # Monday
    weekend = np.where(dates.day_of_week >= 5, 6.0, 1.0)
    demand = pd.DataFrame(
        [weekend, np.full(140, 2.0), weekend[::-1]], index=["A", "B", "C"], columns=dates
    )
    price = pd.DataFrame(2.0, index=demand.index, columns=dates)
    price.loc["B", dates[-14:]] = 1.0
    calendar = pd.DataFrame(
        {"snap": 0, "event": None, "event_type": None},
        index=pd.date_range("2016-01-04", periods=160),
    )
    calendar.loc[dates[-5], ["event", "event_type"]] = ["SuperBowl", "Sporting"]
    return demand, price, calendar


def test_promo_flags_a_price_cut_against_the_trailing_median(toy):
    demand, price, calendar = toy
    origin = demand.columns[-21]  # promo starts 7 days after this origin
    rows = add_drivers(
        build_features(demand, price, calendar, [origin]), promo_reference(price), calendar
    )
    b = rows[rows["item_id"] == "B"].set_index("step")
    assert b.loc[range(1, 7), "promo"].eq(0).all()
    assert b.loc[range(7, 11), "promo"].eq(1).all()
    assert rows.loc[rows["item_id"] != "B", "promo"].eq(0).all()


def test_event_type_codes(toy):
    demand, price, calendar = toy
    origin = demand.columns[-10]
    rows = add_drivers(
        build_features(demand, price, calendar, [origin]), promo_reference(price), calendar
    )
    on_event = rows["date"] == demand.columns[-5]
    assert rows.loc[on_event, "event_type"].eq(1).all()  # Sporting is code 1
    assert rows.loc[~on_event, "event_type"].eq(0).all()


def test_profiles_and_clusters_separate_weekend_items(toy):
    demand, _, _ = toy
    prof = seasonal_profiles(demand, demand.columns[-1])
    assert prof.loc["A", "wd5"] > 1 > prof.loc["A", "wd0"]
    assert prof.loc["B"].filter(like="wd").eq(1).all()
    labels = season_clusters(prof, k=2)
    assert labels["A"] != labels["B"]


def test_items_without_sales_get_their_own_cluster(toy):
    demand, _, _ = toy
    demand = demand.copy()
    demand.loc["D"] = 0.0
    labels = season_clusters(seasonal_profiles(demand, demand.columns[-1]), k=2)
    assert labels["D"] == 2


def test_pick_k_finds_the_elbow():
    inertia = pd.Series([100, 40, 12, 10, 9, 8.5], index=range(2, 8))
    assert pick_k(inertia) == 4


def test_elbow_inertia_falls_with_k():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(np.vstack([rng.normal(c, 0.1, (30, 3)) for c in (0, 3, 6)]))
    inertia = elbow(x, ks=range(2, 6))
    assert inertia.is_monotonic_decreasing
    assert pick_k(inertia) == 3


def test_item_codes_are_integers():
    classes = pd.DataFrame({"item_id": ["A", "B"], "demand_class": ["lumpy", "smooth"]})
    codes = item_codes(classes, pd.Series({"A": 1, "B": 0}))
    assert codes.to_dict("index") == {
        "A": {"demand_class": 3, "season_cluster": 1},
        "B": {"demand_class": 0, "season_cluster": 0},
    }


def test_fit_with_early_stopping_and_categoricals(toy):
    demand, price, calendar = toy
    origins = list(demand.columns[28:120:7])
    rows = add_drivers(
        build_features(demand, price, calendar, origins), promo_reference(price), calendar
    )
    rows = rows.join(
        pd.DataFrame({"demand_class": [0, 0, 0], "season_cluster": [0, 1, 0]}, index=list("ABC")),
        on="item_id",
    )
    features = [*FEATURES, *DRIVERS, *ITEM_CODES]
    booster, rounds = fit(rows, features, early_stopping=True, valid_weeks=3)
    assert 1 <= rounds <= 2000
    share = importance_by_group(booster, features)
    assert share.sum() == pytest.approx(1.0)
