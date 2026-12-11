import numpy as np
import pandas as pd
import pytest

from demand_replenishment.forecast import (
    FEATURES,
    build_features,
    fit_lightgbm,
    predict_lightgbm,
    stat_forecasts,
    weekly_origins,
)
from demand_replenishment.pipeline import backtest_origins, lgb_train_origins


@pytest.fixture
def toy():
    """Two items over 70 days: A sells 7 every Saturday only, B sells 2 a day."""
    dates = pd.date_range("2016-01-04", periods=70)  # Monday
    a = np.where(dates.day_of_week == 5, 7.0, 0.0)
    b = np.full(70, 2.0)
    demand = pd.DataFrame([a, b], index=["A", "B"], columns=dates)
    price = pd.DataFrame(1.0, index=demand.index, columns=dates)
    calendar = pd.DataFrame(
        {"snap": 0, "event": np.nan}, index=pd.date_range("2016-01-04", periods=90)
    )
    long = demand.stack().rename("demand").reset_index()
    long.columns = ["item_id", "date", "demand"]
    return demand, price, calendar, long


def test_features_use_only_the_past(toy) -> None:
    demand, price, calendar, _ = toy
    origin = demand.columns[34]
    before = build_features(demand, price, calendar, [origin])
    future = demand.copy()
    future.iloc[:, 35:] = 999.0  # change everything after the origin
    after = build_features(future, price, calendar, [origin])
    feats = [f for f in FEATURES if f != "price"]
    pd.testing.assert_frame_equal(before[feats], after[feats])


def test_feature_values_by_hand(toy) -> None:
    demand, price, calendar, _ = toy
    origin = demand.columns[27]  # a Sunday, 4 full weeks in
    rows = build_features(demand, price, calendar, [origin]).set_index(["item_id", "step"])
    assert rows.loc[("B", 1), "ma28"] == pytest.approx(2.0)
    assert rows.loc[("A", 1), "ma28"] == pytest.approx(7 * 4 / 28)
    # Step 6 lands on a Saturday: same-weekday mean is 7 for A.
    assert rows.loc[("A", 6), "same_weekday_4w"] == pytest.approx(7.0)
    assert rows.loc[("A", 1), "days_since_sale"] == 1  # last sale was Saturday
    assert len(rows) == 2 * 10


def test_lightgbm_learns_weekday_pattern(toy) -> None:
    demand, price, calendar, _ = toy
    train = build_features(demand, price, calendar, list(demand.columns[28:55]))
    model = fit_lightgbm(train, n_estimators=50)
    test = build_features(demand, price, calendar, [demand.columns[55]])
    pred = predict_lightgbm(model, test).set_index(["item_id", "date"])["LightGBM"]
    a = pred.loc["A"]
    assert a[a.index.day_of_week == 5].min() > a[a.index.day_of_week != 5].max()
    assert (pred >= 0).all()


def test_stat_forecasts_shape_and_seasonal_naive(toy) -> None:
    _, _, _, long = toy
    origin = pd.Timestamp("2016-02-07")  # Sunday
    fc = stat_forecasts(long, [origin], models=["MA28", "SeasonalNaive"], h=10, n_jobs=1)
    assert len(fc) == 2 * 10 and set(fc["step"]) == set(range(1, 11))
    a = fc[fc["item_id"] == "A"].set_index("date")
    assert a.loc["2016-02-13", "SeasonalNaive"] == 7.0  # Saturday
    assert a.loc["2016-02-08", "SeasonalNaive"] == 0.0
    assert fc.loc[fc["item_id"] == "B", "MA28"].eq(2.0).all()


def test_origin_helpers() -> None:
    mondays = weekly_origins(pd.Timestamp("2016-01-01"), pd.Timestamp("2016-01-31"))
    assert [d.day for d in mondays] == [4, 11, 18, 25]
    bt = backtest_origins(pd.Timestamp("2015-05-24"), weeks=3)
    assert bt[-1] == pd.Timestamp("2015-05-11") and len(bt) == 3
    assert bt[-1] + pd.Timedelta(days=10) <= pd.Timestamp("2015-05-24")
    tr = lgb_train_origins(pd.Timestamp("2015-05-25"), weeks=2)
    assert tr[-1] + pd.Timedelta(days=10) < pd.Timestamp("2015-05-25")
