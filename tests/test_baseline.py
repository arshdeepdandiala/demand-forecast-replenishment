import numpy as np
import pandas as pd

from demand_replenishment.baseline import cover_days, review_mask, weeks_of_supply_levels


def test_cover_days_default_is_17() -> None:
    assert cover_days() == 17


def test_levels_use_trailing_window_only() -> None:
    dates = pd.date_range("2016-01-01", periods=6)
    demand = pd.DataFrame([[1, 1, 1, 7, 7, 7]], index=["A"], columns=dates, dtype=float)
    levels = weeks_of_supply_levels(demand, window=3, buffer_days=0, review_period=1, lead_time=1)
    # Day 2 sees only 1s; day 3 sees (1, 1, 7); no look-ahead.
    assert levels.iloc[0, 2] == 2 * 1
    assert levels.iloc[0, 3] == 2 * 3
    assert levels.iloc[0, 5] == 2 * 7


def test_levels_ignore_days_before_launch() -> None:
    dates = pd.date_range("2016-01-01", periods=4)
    demand = pd.DataFrame([[np.nan, np.nan, 4, 4]], index=["A"], columns=dates)
    levels = weeks_of_supply_levels(demand, window=28)
    assert np.isnan(levels.iloc[0, 0])
    assert levels.iloc[0, 3] == 17 * 4


def test_review_mask_mondays() -> None:
    dates = pd.date_range("2016-05-23", periods=14)  # starts on a Monday
    mask = review_mask(dates)
    assert mask.sum() == 2 and mask[0] and mask[7]
