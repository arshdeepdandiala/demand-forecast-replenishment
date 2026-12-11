import numpy as np
import pandas as pd
import pytest

from demand_replenishment.quantiles import (
    TAUS,
    empirical_quantiles,
    error_quantiles,
    imputed_demand,
    pinball,
    policy_summary,
    run_lengths,
    to_contract,
)


def test_pinball_loss():
    actual = np.array([10.0, 10.0])
    q = np.array([8.0, 12.0])
    np.testing.assert_allclose(pinball(actual, q, 0.9), [0.9 * 2, 0.1 * 2])


def test_pinball_is_minimised_at_the_true_quantile():
    rng = np.random.default_rng(0)
    y = rng.gamma(2.0, 3.0, 20_000)
    grid = np.linspace(0, 20, 401)
    losses = [pinball(y, np.full_like(y, g), 0.9).mean() for g in grid]
    assert grid[int(np.argmin(losses))] == pytest.approx(np.quantile(y, 0.9), abs=0.15)


def _windows(rng, items=("a", "b"), n=30, censored_every=0):
    rows = []
    for item, level in zip(items, (10.0, 40.0), strict=False):
        for k in range(n):
            rows.append(
                {
                    "item_id": item,
                    "origin": k,
                    "forecast": level,
                    "actual": level + rng.normal(0, level * 0.2),
                    "censored": censored_every > 0 and k % censored_every == 0,
                }
            )
    return pd.DataFrame(rows)


def test_error_quantiles_scale_with_the_item_and_ignore_censored_windows():
    rng = np.random.default_rng(1)
    bt = _windows(rng, censored_every=5)
    bt.loc[bt["censored"], "actual"] = 0.0  # stock-out windows would drag quantiles down
    classes = pd.Series({"a": "smooth", "b": "smooth"})
    item_q, class_q = error_quantiles(bt, classes)
    assert item_q.loc["a", 0.5] == pytest.approx(0.0, abs=0.15)  # no -100% errors
    ho = pd.DataFrame({"item_id": ["a", "b", "new"], "origin": 0, "forecast": [10.0, 40.0, 5.0]})
    q = empirical_quantiles(ho, item_q, class_q, pd.Series({**classes, "new": "smooth"}))
    q = q.set_index("item_id")
    spread = q[0.95] - q[0.5]
    assert spread["b"] > 3 * spread["a"]  # errors scale with the item's level
    assert (np.diff(q[list(class_q.columns)].to_numpy(), axis=1) >= 0).all()
    assert q.loc["new", 0.95] > q.loc["new", 0.5]


def test_item_in_a_class_without_clean_windows_falls_back_to_the_pooled_quantiles():
    rng = np.random.default_rng(1)
    classes = pd.Series({"a": "smooth", "b": "smooth"})
    item_q, class_q = error_quantiles(_windows(rng), classes)
    ho = pd.DataFrame({"item_id": ["new"], "origin": 0, "forecast": [5.0]})
    q = empirical_quantiles(ho, item_q, class_q, pd.Series({**classes, "new": "no demand"}))
    taus = list(class_q.columns)
    assert not q[taus].isna().any().any()
    np.testing.assert_allclose(
        q[taus].to_numpy()[0], np.maximum.accumulate(np.maximum(5 + class_q.loc["all"] * 5, 0))
    )


def test_run_lengths():
    mask = np.array([[True, True, False, True, False, True, True, True]])
    np.testing.assert_array_equal(run_lengths(mask), [[2, 2, 0, 1, 0, 3, 3, 3]])


def test_imputed_demand_fills_only_short_runs_when_asked():
    rng = np.random.default_rng(2)
    values = rng.poisson(10, 200).astype(float)
    values[100:105] = 0.0  # short stock-out
    values[150:190] = 0.0  # long one
    demand = pd.DataFrame([values], index=["a"], columns=pd.date_range("2015-01-01", periods=200))
    full = imputed_demand(demand).iloc[0].to_numpy()
    short = imputed_demand(demand, max_run=28).iloc[0].to_numpy()
    assert (full[100:105] > 5).all() and (full[150:190] > 5).all()
    assert (short[100:105] > 5).all() and (short[150:190] == 0).all()
    np.testing.assert_array_equal(short[:100], values[:100])


def test_policy_summary_interpolates_and_flags_unreachable_fill():
    tradeoff = pd.DataFrame(
        {
            "policy": ["p"] * 3,
            "setting": [0.8, 0.9, 0.95],
            "fill_rate": [0.90, 0.94, 0.96],
            "avg_inventory_value": [100.0, 200.0, 300.0],
            "total_cost": [50.0, 40.0, 45.0],
        }
    )
    base = {"total_cost": 60.0, "fill_rate": 0.93, "avg_inventory_value": 250.0}
    out = policy_summary(tradeoff, base).set_index("policy")
    assert out.loc["p", "inventory_at_95.0%_fill"] == pytest.approx(250.0)
    assert np.isnan(out.loc["p", "inventory_at_97.4%_fill"])
    assert out.loc["p", "min_total_cost"] == 40.0
    assert out.loc["Today's rule", "fill_at_min_cost"] == 0.93


def test_contract_columns():
    q = pd.DataFrame(
        {"item_id": ["a"], "origin": [pd.Timestamp("2016-01-04")], "mean": [10.0]}
        | {t: [10.0 + 10 * t] for t in TAUS}
    )
    out = to_contract(q, "m", pd.Series({"a": "smooth"}))
    assert list(out.columns) == [
        "item_id", "store_id", "origin", "horizon_days", "mean", "std",
        "q50", "q80", "q90", "q95", "q98", "q99", "method", "demand_class",
    ]  # fmt: skip
    assert out.loc[0, "std"] == pytest.approx(4.0 / 1.2816)
