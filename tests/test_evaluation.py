import numpy as np
import pandas as pd
import pytest

from demand_replenishment.evaluation import (
    fva_table,
    risk_horizon,
    scores,
    seasonal_es_cleaned,
)


def test_scores_on_known_numbers():
    actual = pd.Series([2.0, 4.0, 0.0, 2.0])
    fc = pd.Series([3.0, 2.0, 1.0, 2.0])  # errors +1, -2, +1, 0
    out = scores(actual, fc, weight=pd.Series([1.0, 3.0, 1.0, 1.0]))
    assert out["bias_pct"] == pytest.approx(0 / 8)
    assert out["mae"] == pytest.approx(1.0)
    assert out["rmse"] == pytest.approx(np.sqrt(6 / 4))
    assert out["wape"] == pytest.approx(4 / 8)
    assert out["rmse_pct"] == pytest.approx(np.sqrt(1.5) / 2)
    assert out["wape_value"] == pytest.approx((1 + 6 + 1) / (2 + 12 + 2))


def test_risk_horizon_sums_and_flags_a_window_with_any_censored_day():
    fc = pd.DataFrame(
        {
            "item_id": ["a"] * 4,
            "origin": ["o1", "o1", "o2", "o2"],
            "step": [1, 2, 1, 2],
            "m": [1.0, 2.0, 3.0, 4.0],
            "actual": [1.0, 1.0, 5.0, 5.0],
            "censored": [False, True, False, False],
        }
    )
    w = risk_horizon(fc, ["m"]).set_index("origin")
    assert w.loc["o1", "m"] == 3.0 and w.loc["o2", "actual"] == 10.0
    assert w.loc["o1", "censored"] and not w.loc["o2", "censored"]


def test_fva_is_positive_when_a_step_lowers_the_error():
    table = pd.DataFrame(
        {
            "level": "10-day",
            "rows": "all",
            "model": ["naive", "better", "worse"],
            "wape": [0.40, 0.30, 0.35],
            "wape_value": [0.4, 0.3, 0.35],
            "bias_pct": 0.0,
        }
    )
    chain = [("Naive", "naive"), ("Better", "better"), ("Worse", "worse")]
    fva = fva_table(table, chain).set_index("model")
    assert fva.loc["better", "fva_vs_previous_pts"] == pytest.approx(10.0)
    assert fva.loc["worse", "fva_vs_previous_pts"] == pytest.approx(-5.0)
    assert fva.loc["worse", "fva_vs_naive_pts"] == pytest.approx(5.0)


@pytest.fixture
def history():
    """Two steady items over 900 days; item b stops selling for the last 20 days."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2014-01-06", periods=900)
    values = rng.poisson(8, size=(2, 900)).astype(float)
    values[1, -20:] = 0.0
    return pd.DataFrame(values, index=["a", "b"], columns=dates)


def test_cleaned_es_keeps_forecasting_demand_through_a_stock_out(history):
    origin = history.columns[-1]
    fc = seasonal_es_cleaned(history, [origin], fit_end=800, h=3)
    b = fc[fc["item_id"] == "b"]["SeasonalES_clean"]
    assert (b > 5).all()  # raw ES would have decayed towards zero


def test_cleaned_es_uses_no_data_after_the_origin(history):
    origin = history.columns[-30]
    before = seasonal_es_cleaned(history, [origin], fit_end=800, h=3)
    changed = history.copy()
    changed.iloc[:, -29:] = 50.0
    after = seasonal_es_cleaned(changed, [origin], fit_end=800, h=3)
    pd.testing.assert_frame_equal(before, after)
