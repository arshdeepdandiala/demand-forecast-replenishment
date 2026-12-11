import numpy as np
import pytest

from demand_replenishment.simulate import simulate, summarize


def _one_item(days: int = 10):
    demand = np.full((1, days), 5.0)
    order_up_to = np.full((1, days), 50.0)
    review = np.zeros(days, dtype=bool)
    review[[0, 7]] = True
    return demand, order_up_to, review


def test_hand_worked_trajectory() -> None:
    # Day 0: start with 10, sell 5, review: IP = 5 so order 45, arriving at the start of day 4.
    # Days 2-3: shelf is empty, 10 units lost. Day 4: 45 arrives.
    # Day 7: review, IP = 25 so order 25 (arrives day 11, after the horizon).
    demand, s, review = _one_item()
    r = simulate(demand, s, review, lead_time=3, initial_on_hand=np.array([10.0]))
    np.testing.assert_array_equal(r.on_hand[0], [5, 0, 0, 0, 40, 35, 30, 25, 20, 15])
    np.testing.assert_array_equal(r.lost[0], [0, 0, 5, 5, 0, 0, 0, 0, 0, 0])
    assert r.orders[0, 0] == 45 and r.orders[0, 7] == 25
    assert r.sales.sum() == 40


def test_pipeline_counts_in_inventory_position() -> None:
    # Two reviews before the first order arrives: the second must not order again.
    demand = np.zeros((1, 6))
    s = np.full((1, 6), 30.0)
    review = np.array([True, True, False, False, False, False])
    r = simulate(demand, s, review, lead_time=3, initial_on_hand=np.array([0.0]))
    assert r.orders[0, 0] == 30 and r.orders[0, 1] == 0
    assert r.on_hand[0, -1] == 30


def test_default_start_is_first_order_up_to_level() -> None:
    demand, s, review = _one_item()
    r = simulate(demand, s, review, lead_time=3)
    assert r.on_hand[0, 0] == 45  # started at S = 50, sold 5
    assert r.lost.sum() == 0


def test_nan_demand_is_zero_and_shapes_checked() -> None:
    demand = np.array([[np.nan, 2.0]])
    r = simulate(demand, np.full((1, 2), 5.0), np.array([True, False]))
    assert r.sales.sum() == 2
    with pytest.raises(ValueError):
        simulate(demand, np.ones((1, 3)), np.array([True, False]))


def test_summarize_costs_and_fill_rate() -> None:
    demand, s, review = _one_item()
    r = simulate(demand, s, review, lead_time=3, initial_on_hand=np.array([10.0]))
    out = summarize(r, np.array([2.0]), np.array([0.1]), np.array([1.0]))
    assert out["fill_rate"] == pytest.approx(40 / 50)
    assert out["holding_cost"] == pytest.approx(0.1 * 170)
    assert out["lost_margin"] == pytest.approx(10.0)
    assert out["avg_inventory_value"] == pytest.approx(2.0 * 17)
    assert out["orders_placed"] == 2
