import numpy as np
import pandas as pd
import pytest

from demand_replenishment.cleaning import (
    clean,
    error_outliers,
    suspected_stockouts,
    winsorize,
    zero_probability,
    zero_runs,
)


def test_zero_runs_and_launch_gaps() -> None:
    s = np.array([np.nan, 0, 0, 3, 0, 1, 0, 0, 0])
    assert zero_runs(s) == [(1, 2), (4, 1), (6, 3)]


def test_zero_probability_poisson_and_overdispersed() -> None:
    steady = np.full(28, 5.0)  # variance 0 <= mean: Poisson
    assert zero_probability(steady) == pytest.approx(np.exp(-5))
    lumpy = np.array([0, 0, 0, 20] * 7, dtype=float)  # mean 5, huge variance
    assert zero_probability(lumpy) > 0.3  # Poisson with the same mean would say 0.007
    assert zero_probability(np.zeros(10)) == 1.0


def test_long_gap_in_a_steady_seller_is_censored() -> None:
    s = np.r_[np.full(30, 5.0), np.zeros(4), np.full(10, 5.0)]
    mask = suspected_stockouts(s)
    assert mask[30:34].all() and mask.sum() == 4


def test_quiet_days_of_a_lumpy_item_are_kept() -> None:
    s = np.r_[np.tile([0.0, 0.0, 0.0, 20.0], 10), np.zeros(3), [20.0]]
    assert not suspected_stockouts(s).any()


def test_no_judgement_without_history() -> None:
    s = np.r_[np.full(5, 5.0), np.zeros(10)]
    assert not suspected_stockouts(s, min_history=14).any()


def test_winsorize_caps_each_item_at_its_own_quantile() -> None:
    x = np.array([[1.0, 2, 3, 100], [10, 10, 10, 10]])
    out = winsorize(x, q=0.75)
    assert out[0, 3] == pytest.approx(np.quantile([1, 2, 3, 100], 0.75))
    np.testing.assert_array_equal(out[1], x[1])


def test_error_outliers_clip_spikes_only() -> None:
    x = np.array([[5.0] * 20 + [60.0] + [5.0] * 5 + [6.0, 4.0] * 5])
    out = error_outliers(x, k=3)
    assert out[0, 20] < 60
    assert out[0, :20].tolist() == x[0, :20].tolist()


def test_clean_masks_censored_days_and_flags_caps() -> None:
    dates = pd.date_range("2020-01-01", periods=60)
    row = np.r_[np.full(30, 5.0), np.zeros(5), np.full(24, 5.0), [80.0]]
    train = pd.DataFrame([row], index=["A"], columns=dates)
    c = clean(train, "winsor")
    assert c.censored.iloc[0, 30:35].all()
    assert c.demand.iloc[0, 30:35].isna().all()
    assert c.capped.iloc[0, -1]
    with pytest.raises(ValueError):
        clean(train, "median")
