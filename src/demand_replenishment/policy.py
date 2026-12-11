"""Turn forecasts into safety stock and order-up-to levels.

Safety stock is ``SS_i = z_i * sigma_i``, where ``sigma_i`` is the RMSE of item i's forecast
over the 10-day protection period, measured on the backtest windows (so it includes any
bias the model has).

Two ways to pick the safety factors ``z_i``:

* ``blanket_factors``: the same cycle service level for every item (e.g. 95%).
* ``allocate_safety_factors``: minimise the value of safety stock subject to an overall
  fill-rate target. Per review cycle the expected units short of item i are
  ``sigma_i * G(z_i)`` (G is the standard normal loss function), and expected demand is
  ``mu_i * R``. The problem

      min  sum_i v_i sigma_i z_i
      s.t. sum_i sigma_i G(z_i) <= (1 - beta) * sum_i mu_i R,   0 <= z_i <= z_max

  is convex. Its Lagrangian optimality condition is ``1 - Phi(z_i) = v_i / lambda``: an
  item's stockout probability is proportional to its unit cost. One multiplier lambda
  is found by bisection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from demand_replenishment.forecast import HORIZON
from demand_replenishment.simulate import REVIEW_PERIOD

Z_MAX = 3.0


def normal_loss(z: np.ndarray) -> np.ndarray:
    """Standard normal loss G(z) = E[max(X - z, 0)] for X ~ N(0, 1)."""
    z = np.asarray(z, dtype=float)
    return norm.pdf(z) - z * norm.sf(z)


def window_errors(backtest: pd.DataFrame, model: str, h: int = HORIZON) -> pd.DataFrame:
    """Actual minus forecast, summed over each item's h-day window from each origin."""
    full = backtest.dropna(subset=["actual", model])
    sums = full.groupby(["item_id", "origin"]).agg(
        actual=("actual", "sum"), forecast=(model, "sum"), days=("step", "size")
    )
    sums = sums[sums["days"] == h]
    sums["error"] = sums["actual"] - sums["forecast"]
    return sums.reset_index()


def sigma_ratio(backtest: pd.DataFrame, model: str) -> float:
    """Median of sigma / average window demand across items; a fallback for new items."""
    err = window_errors(backtest, model)
    g = err.groupby("item_id")
    rmse = g["error"].apply(lambda e: float(np.sqrt(np.mean(np.square(e)))))
    return float((rmse / g["actual"].mean().replace(0, np.nan)).median())


def forecast_sigma(backtest: pd.DataFrame, model: str, min_windows: int = 8) -> pd.Series:
    """RMSE of the h-day forecast error per item.

    Items with fewer than ``min_windows`` backtest windows (new items) get the median
    sigma-to-demand ratio of the other items times their own average window demand.
    """
    err = window_errors(backtest, model)
    g = err.groupby("item_id")
    rmse = g["error"].apply(lambda e: float(np.sqrt(np.mean(np.square(e)))))
    n = g.size()
    level = g["actual"].mean()
    ok = n >= min_windows
    ratio = (rmse[ok] / level[ok].replace(0, np.nan)).median()
    sigma = rmse.where(ok, ratio * level)
    return sigma.rename("sigma")


def blanket_factors(n_items: int, service_level: float = 0.95) -> np.ndarray:
    """Same safety factor for every item."""
    return np.full(n_items, norm.ppf(service_level))


def expected_fill_rate(sigma: np.ndarray, z: np.ndarray, cycle_demand: np.ndarray) -> float:
    """Approximate fill rate 1 - sum sigma G(z) / sum demand per cycle (backorder formula)."""
    short = float(np.sum(sigma * normal_loss(z)))
    total = float(np.sum(cycle_demand))
    return 1.0 - short / total if total > 0 else 1.0


def allocate_safety_factors(
    sigma: np.ndarray,
    unit_cost: np.ndarray,
    cycle_demand: np.ndarray,
    fill_target: float,
    z_max: float = Z_MAX,
    tol: float = 1e-9,
) -> np.ndarray:
    """Cheapest safety factors that meet an overall fill-rate target.

    Args:
        sigma: forecast-error standard deviation over the protection period, per item.
        unit_cost: v_i.
        cycle_demand: expected demand per review cycle, mu_i * R.
        fill_target: beta, e.g. 0.98.
    """
    sigma = np.asarray(sigma, float)
    unit_cost = np.asarray(unit_cost, float)
    budget = (1.0 - fill_target) * float(np.sum(cycle_demand))

    def z_of(lam: float) -> np.ndarray:
        # 1 - Phi(z) = v / lambda  ->  z = Phi^-1(1 - v / lambda), clipped to [0, z_max].
        p = np.clip(unit_cost / lam, 0.0, 0.5)
        z = norm.isf(np.where(p > 0, p, 1e-300))
        return np.clip(z, 0.0, z_max)

    def shortage(z: np.ndarray) -> float:
        return float(np.sum(sigma * normal_loss(z)))

    if shortage(np.zeros_like(sigma)) <= budget:
        return np.zeros_like(sigma)
    if shortage(np.full_like(sigma, z_max)) > budget:
        return np.full_like(sigma, z_max)

    # At lambda <= 2 min(v) every z is 0 (too much shortage); grow hi until feasible.
    lo, hi = 2.0 * float(unit_cost.min()), 2.0 * float(unit_cost.max())
    while shortage(z_of(hi)) > budget:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if shortage(z_of(mid)) > budget:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * hi:
            break
    return z_of(hi)


def order_up_to_levels(
    forecasts: pd.DataFrame,
    model: str,
    safety_stock: pd.Series,
    items: pd.Index,
    dates: pd.DatetimeIndex,
) -> np.ndarray:
    """Matrix of S (items x dates): forecast over the next h days plus safety stock.

    Non-review days are NaN; the simulator only reads review days.
    """
    cover = forecasts.groupby(["item_id", "origin"])[model].sum().unstack("origin")
    cover = cover.reindex(index=items, columns=dates)
    ss = safety_stock.reindex(items).fillna(0.0).to_numpy()[:, None]
    return cover.to_numpy() + ss


def cycle_demand(backtest: pd.DataFrame, items: pd.Index, review_period: int = REVIEW_PERIOD):
    """Average daily demand in the backtest times R, per item."""
    daily = backtest.drop_duplicates(["item_id", "date"]).groupby("item_id")["actual"].mean()
    return (daily.reindex(items).fillna(0.0) * review_period).to_numpy()
