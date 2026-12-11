import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from demand_replenishment.policy import (
    allocate_safety_factors,
    blanket_factors,
    expected_fill_rate,
    forecast_sigma,
    normal_loss,
    order_up_to_levels,
    window_errors,
)


def test_normal_loss_known_values() -> None:
    # G(0) = phi(0) = 0.3989; G(z) -> 0 for large z; G(-z) = G(z) + z.
    assert normal_loss(0.0) == pytest.approx(0.398942, abs=1e-6)
    assert normal_loss(4.0) < 1e-4
    assert normal_loss(-1.0) == pytest.approx(normal_loss(1.0) + 1.0)


def test_allocation_meets_target_and_matches_kkt() -> None:
    sigma = np.array([10.0, 10.0, 10.0])
    cost = np.array([1.0, 2.0, 4.0])
    demand = np.array([100.0, 100.0, 100.0])
    z = allocate_safety_factors(sigma, cost, demand, fill_target=0.99)
    assert expected_fill_rate(sigma, z, demand) == pytest.approx(0.99, abs=1e-6)
    # Cheaper items get more protection, and stockout probabilities are proportional to cost.
    assert z[0] > z[1] > z[2]
    tail = norm.sf(z)
    assert tail[1] / tail[0] == pytest.approx(2.0, rel=1e-4)
    assert tail[2] / tail[0] == pytest.approx(4.0, rel=1e-4)


def test_allocation_is_cheaper_than_blanket_at_same_fill_rate() -> None:
    rng = np.random.default_rng(0)
    sigma = rng.uniform(1, 20, 50)
    cost = rng.uniform(0.5, 10, 50)
    demand = rng.uniform(20, 200, 50)
    blanket = blanket_factors(50, 0.95)
    target = expected_fill_rate(sigma, blanket, demand)
    z = allocate_safety_factors(sigma, cost, demand, fill_target=target)
    assert np.sum(cost * sigma * z) < np.sum(cost * sigma * blanket)


def test_allocation_edge_cases() -> None:
    sigma, cost, demand = np.array([1.0]), np.array([1.0]), np.array([100.0])
    assert allocate_safety_factors(sigma, cost, demand, 0.9)[0] == 0.0  # already met at z = 0
    assert allocate_safety_factors(sigma, cost, demand, 1.0, z_max=3.0)[0] == 3.0  # unreachable


def _backtest() -> pd.DataFrame:
    rows = []
    for o, (err_a, err_b) in enumerate([(3, 0), (-3, 0), (3, 0), (-3, 0)]):
        origin = pd.Timestamp("2016-01-04") + pd.Timedelta(days=7 * o)
        for k in range(1, 11):
            # Item A: forecast 1/day, actual off by err_a on day 1. Item B: always right.
            rows.append(("A", origin, k, 1.0, 1.0 + (err_a if k == 1 else 0)))
            rows.append(("B", origin, k, 2.0, 2.0 + (err_b if k == 1 else 0)))
    return pd.DataFrame(rows, columns=["item_id", "origin", "step", "M", "actual"])


def test_sigma_is_rmse_of_window_sums() -> None:
    bt = _backtest()
    err = window_errors(bt, "M")
    assert len(err) == 8 and set(err["error"]) == {3.0, -3.0, 0.0}
    sigma = forecast_sigma(bt, "M", min_windows=4)
    assert sigma["A"] == pytest.approx(3.0)
    assert sigma["B"] == pytest.approx(0.0)


def test_order_up_to_is_cover_plus_safety_stock() -> None:
    bt = _backtest()
    items = pd.Index(["A", "B"])
    dates = pd.DatetimeIndex(sorted(bt["origin"].unique()))
    s = order_up_to_levels(bt, "M", pd.Series({"A": 5.0}), items, dates)
    assert s.shape == (2, 4)
    assert s[0, 0] == pytest.approx(10 * 1.0 + 5.0)
    assert s[1, 0] == pytest.approx(10 * 2.0)  # no safety stock given for B
