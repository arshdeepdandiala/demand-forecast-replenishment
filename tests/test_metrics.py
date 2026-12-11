import numpy as np
import pytest

from demand_replenishment.metrics import bias, mase, wape


def test_wape_and_bias_by_hand() -> None:
    actual = np.array([0, 2, 4, 4])
    forecast = np.array([1, 1, 4, 6])
    # |err| = 1 + 1 + 0 + 2 = 4, sum actual = 10; signed err = 1 - 1 + 0 + 2 = 2
    assert wape(actual, forecast) == pytest.approx(0.4)
    assert bias(actual, forecast) == pytest.approx(0.2)


def test_zero_actuals_give_nan_not_crash() -> None:
    assert np.isnan(wape(np.zeros(3), np.ones(3)))
    assert np.isnan(bias(np.zeros(3), np.ones(3)))


def test_mase_scales_by_weekly_naive() -> None:
    history = np.array([1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3], dtype=float)
    # In-sample weekly naive error is |3 - 1| = 2 every day.
    assert mase(np.array([4.0, 4.0]), np.array([2.0, 2.0]), history) == pytest.approx(1.0)
    assert np.isnan(mase(np.ones(2), np.ones(2), np.ones(5)))
