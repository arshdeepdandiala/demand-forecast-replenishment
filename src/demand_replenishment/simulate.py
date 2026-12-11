"""Simulate a periodic-review, order-up-to policy against actual daily demand.

Timeline of one day ``t`` for every item:

1. Orders due today arrive and go on the shelf.
2. Customers buy ``min(on_hand, demand)``. Anything more is a lost sale (no backorders).
3. If ``t`` is a review day, the planner looks at the inventory position (on hand plus
   orders on the way) and orders ``max(0, S - IP)``. The order arrives at the start of
   day ``t + L + 1``, so it is on the shelf after ``L`` full days.

With review period ``R`` this means each order must cover the ``R + L`` days after the
review, which is the protection period used in the formulation.

Arrays are shaped ``(n_items, n_days)``. The loop runs over days only, so 800 items over
a year take well under a second.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REVIEW_PERIOD = 7
LEAD_TIME = 3


@dataclass(frozen=True)
class SimResult:
    """Daily trajectories, each shaped (n_items, n_days)."""

    on_hand: np.ndarray  # end-of-day stock
    sales: np.ndarray
    lost: np.ndarray
    orders: np.ndarray  # quantity ordered on each day (zero on non-review days)


def simulate(
    demand: np.ndarray,
    order_up_to: np.ndarray,
    review_mask: np.ndarray,
    lead_time: int = LEAD_TIME,
    initial_on_hand: np.ndarray | None = None,
) -> SimResult:
    """Run the lost-sales simulation.

    Args:
        demand: actual demand, shape (n_items, n_days). NaN (item not on sale) counts as 0.
        order_up_to: order-up-to level ``S`` per item and day, same shape. Only the values
            on review days are used.
        review_mask: boolean array of length n_days, True on review days.
        lead_time: ``L`` in days.
        initial_on_hand: stock at the start of day 0. Defaults to the order-up-to level
            of the first review day, so the policy starts in its own steady state.
    """
    demand = np.nan_to_num(np.asarray(demand, dtype=float))
    order_up_to = np.asarray(order_up_to, dtype=float)
    review_mask = np.asarray(review_mask, dtype=bool)
    n_items, n_days = demand.shape
    if order_up_to.shape != demand.shape:
        raise ValueError("order_up_to must have the same shape as demand")
    if review_mask.shape != (n_days,):
        raise ValueError("review_mask must have one entry per day")

    if initial_on_hand is None:
        first = int(np.argmax(review_mask)) if review_mask.any() else 0
        initial_on_hand = np.nan_to_num(order_up_to[:, first])
    stock = np.maximum(np.asarray(initial_on_hand, dtype=float), 0.0).copy()

    arrivals = np.zeros((n_items, n_days + lead_time + 2))
    on_hand = np.zeros((n_items, n_days))
    sales = np.zeros((n_items, n_days))
    lost = np.zeros((n_items, n_days))
    orders = np.zeros((n_items, n_days))

    for t in range(n_days):
        stock += arrivals[:, t]
        sold = np.minimum(stock, demand[:, t])
        stock -= sold
        sales[:, t] = sold
        lost[:, t] = demand[:, t] - sold
        if review_mask[t]:
            pipeline = arrivals[:, t + 1 :].sum(axis=1)
            target = np.nan_to_num(order_up_to[:, t])
            qty = np.maximum(0.0, target - (stock + pipeline))
            orders[:, t] = qty
            arrivals[:, t + lead_time + 1] += qty
        on_hand[:, t] = stock

    return SimResult(on_hand=on_hand, sales=sales, lost=lost, orders=orders)


def summarize(
    result: SimResult,
    unit_cost: np.ndarray,
    holding_cost: np.ndarray,
    lost_margin: np.ndarray,
    warmup: int = 0,
) -> dict[str, float]:
    """Cost, fill rate and average inventory value, skipping the first ``warmup`` days."""
    on_hand = result.on_hand[:, warmup:]
    sales = result.sales[:, warmup:]
    lost = result.lost[:, warmup:]
    demand = sales.sum() + lost.sum()
    holding = float((holding_cost[:, None] * on_hand).sum())
    shortage = float((lost_margin[:, None] * lost).sum())
    return {
        "holding_cost": holding,
        "lost_margin": shortage,
        "total_cost": holding + shortage,
        "fill_rate": float(sales.sum() / demand) if demand > 0 else 1.0,
        "avg_inventory_value": float((unit_cost[:, None] * on_hand).mean(axis=1).sum()),
        "orders_placed": int((result.orders[:, warmup:] > 0).sum()),
    }
