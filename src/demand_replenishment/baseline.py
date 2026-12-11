"""Current-practice replenishment baseline: a weeks-of-supply rule.

On each review day the planner orders up to "average sales until the next delivery,
plus one extra week as a buffer":

    S_t = (R + L + buffer_days) * mean(demand over the last 28 days)

With R = 7, L = 3 and a 7-day buffer that is 17 days of average sales. The same rule
applies to every item, whatever its variability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from demand_replenishment.simulate import LEAD_TIME, REVIEW_PERIOD

WINDOW_DAYS = 28
BUFFER_DAYS = 7


def weeks_of_supply_levels(
    demand: pd.DataFrame,
    window: int = WINDOW_DAYS,
    review_period: int = REVIEW_PERIOD,
    lead_time: int = LEAD_TIME,
    buffer_days: int = BUFFER_DAYS,
) -> pd.DataFrame:
    """Order-up-to level for every item and day, using only demand up to that day.

    Args:
        demand: items x dates matrix (see ``data.to_matrix``). NaN before an item launched.

    Returns:
        A matrix of the same shape. The level on day t uses the ``window`` days ending on t,
        because the review happens after that day's sales are known. Items with fewer than
        ``window`` days of history use what they have.
    """
    avg = demand.T.rolling(window, min_periods=1).mean().T
    return (review_period + lead_time + buffer_days) * avg


def cover_days(
    review_period: int = REVIEW_PERIOD, lead_time: int = LEAD_TIME, buffer_days: int = BUFFER_DAYS
) -> int:
    """Days of average sales the baseline holds at the top of each cycle (17 by default)."""
    return review_period + lead_time + buffer_days


def review_mask(dates: pd.DatetimeIndex, weekday: int = 0) -> np.ndarray:
    """True on review days. ``weekday`` uses pandas numbering (Monday = 0)."""
    return np.asarray(pd.DatetimeIndex(dates).day_of_week == weekday)
