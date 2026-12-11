import numpy as np
import pandas as pd

from demand_replenishment.contract import with_actuals


def test_with_actuals_adds_dates_and_leaves_unknown_days_missing():
    dates = pd.date_range("2016-01-04", periods=5)
    demand = pd.DataFrame([[1.0, 2.0, 3.0, 4.0, 5.0]], index=["a"], columns=dates)
    fc = pd.DataFrame({"item_id": "a", "origin": dates[2], "step": [1, 2, 3]})
    out = with_actuals(fc, demand)
    assert list(out["date"]) == list(pd.date_range(dates[3], periods=3))
    np.testing.assert_array_equal(out["actual"].to_numpy()[:2], [4.0, 5.0])
    assert np.isnan(out["actual"].iloc[2])  # past the end of the data
