"""Run the full comparison and write results tables and charts.

* ``accuracy_table`` scores the cached backtest forecasts.
* ``PolicyLab`` simulates every replenishment policy on the hold-out year with the same
  demand, review days, lead time and costs, so the numbers are directly comparable.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from demand_replenishment.baseline import review_mask, weeks_of_supply_levels
from demand_replenishment.data import (
    COST_SHARE,
    HOLDING_RATE,
    PROCESSED_PATH,
    item_classes,
    item_economics,
    split_holdout,
    to_matrix,
)
from demand_replenishment.metrics import bias, mase, wape
from demand_replenishment.pipeline import MODELS
from demand_replenishment.policy import (
    allocate_safety_factors,
    blanket_factors,
    cycle_demand,
    forecast_sigma,
    order_up_to_levels,
    sigma_ratio,
)
from demand_replenishment.simulate import simulate, summarize

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("docs/figures")
WARMUP_DAYS = 28
BLANKET_LEVELS = (0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 0.995)
FILL_TARGETS = (0.95, 0.96, 0.97, 0.975, 0.98, 0.985, 0.99, 0.995)


def _scores(group: pd.DataFrame, model: str) -> dict[str, float]:
    daily = group.dropna(subset=["actual"])
    window = daily.groupby(["item_id", "origin"])[["actual", model]].sum()
    return {
        "wape_daily": wape(daily["actual"], daily[model]),
        "wape_10day": wape(window["actual"], window[model]),
        "bias": bias(daily["actual"], daily[model]),
    }


def accuracy_table(
    forecasts: pd.DataFrame,
    classes: pd.DataFrame,
    history: pd.DataFrame,
    models: tuple[str, ...] = MODELS,
) -> pd.DataFrame:
    """WAPE (daily and over each 10-day window), bias and median MASE per model and class.

    Args:
        forecasts: backtest forecasts with an ``actual`` column.
        classes: ``item_id`` and ``demand_class`` from ``data.item_classes``.
        history: training-period long table, the scale for MASE.
    """
    # Score every model on the same rows: drop any row a model could not forecast (items
    # too new for the weekly models) and rows with no actual yet.
    fc = forecasts.dropna(subset=[*models, "actual"])
    fc = fc.merge(classes[["item_id", "demand_class"]], on="item_id", how="inner")
    hist = {k: g.sort_values("date")["demand"].to_numpy() for k, g in history.groupby("item_id")}
    rows = []
    for model in models:
        item_mase = {
            item: mase(g["actual"], g[model], hist.get(item, np.array([])))
            for item, g in fc.dropna(subset=["actual"]).groupby("item_id")
        }
        fc["_mase"] = fc["item_id"].map(item_mase)
        for cls, group in [("all", fc), *fc.groupby("demand_class")]:
            rows.append(
                {
                    "model": model,
                    "demand_class": cls,
                    "items": group["item_id"].nunique(),
                    **_scores(group, model),
                    "mase_median": float(group.drop_duplicates("item_id")["_mase"].median()),
                }
            )
    return pd.DataFrame(rows)


@dataclass
class PolicyLab:
    """Everything needed to simulate policies on the hold-out year."""

    df: pd.DataFrame
    backtest: pd.DataFrame
    holdout_fc: pd.DataFrame
    cost_share: float = COST_SHARE
    holding_rate: float = HOLDING_RATE

    def __post_init__(self) -> None:
        train, hold = split_holdout(self.df)
        matrix = to_matrix(self.df)
        self.items = matrix.index
        self.dates = pd.DatetimeIndex(sorted(hold["date"].unique()))
        self.full_matrix = matrix
        self.demand = matrix.loc[:, self.dates].to_numpy()
        self.mask = review_mask(self.dates)
        # Costs come from training-period prices (what a planner knows when setting policy);
        # items launched in the hold-out year use their hold-out price.
        eco = item_economics(train, self.cost_share, self.holding_rate).reindex(self.items)
        late = item_economics(hold, self.cost_share, self.holding_rate).reindex(self.items)
        self.eco = eco.fillna(late)
        self.cycle_demand = cycle_demand(self.backtest, self.items)

    def _score(self, order_up_to: np.ndarray) -> dict[str, float]:
        result = simulate(self.demand, order_up_to, self.mask)
        e = self.eco
        return summarize(
            result,
            e["unit_cost"].to_numpy(),
            e["holding_cost"].to_numpy(),
            e["lost_margin"].to_numpy(),
            warmup=WARMUP_DAYS,
        )

    def baseline(self) -> dict[str, float]:
        levels = weeks_of_supply_levels(self.full_matrix).loc[:, self.dates]
        return self._score(levels.to_numpy())

    def sigma(self, model: str) -> np.ndarray:
        """Per-item sigma; new items get the median ratio times their forecast cover."""
        sig = forecast_sigma(self.backtest, model).reindex(self.items)
        cover = self.holdout_fc.groupby(["item_id", "origin"])[model].sum()
        cover = cover.groupby("item_id").mean().reindex(self.items)
        return sig.fillna(sigma_ratio(self.backtest, model) * cover).fillna(0.0).to_numpy()

    def run(self, model: str, z: np.ndarray) -> dict[str, float]:
        ss = pd.Series(z * self.sigma(model), index=self.items)
        return self._score(order_up_to_levels(self.holdout_fc, model, ss, self.items, self.dates))

    def blanket(self, model: str, level: float) -> dict[str, float]:
        return self.run(model, blanket_factors(len(self.items), level))

    def optimised(self, model: str, fill_target: float) -> dict[str, float]:
        z = allocate_safety_factors(
            self.sigma(model), self.eco["unit_cost"].to_numpy(), self.cycle_demand, fill_target
        )
        return self.run(model, z)


def tradeoff_curves(lab: PolicyLab) -> pd.DataFrame:
    """Fill rate vs inventory for the three forecast-based policy families."""
    rows = []
    families = [
        ("MA28 + blanket service level", "MA28", lab.blanket, BLANKET_LEVELS),
        ("LightGBM + blanket service level", "LightGBM", lab.blanket, BLANKET_LEVELS),
        ("LightGBM + optimised service levels", "LightGBM", lab.optimised, FILL_TARGETS),
    ]
    for family, model, fn, settings in families:
        for setting in settings:
            rows.append({"policy": family, "setting": setting, **fn(model, setting)})
    return pd.DataFrame(rows)


def inventory_at_fill(curves: pd.DataFrame, fill: float) -> pd.Series:
    """Average inventory each policy family needs to reach ``fill``, by interpolation."""
    out = {}
    for family, g in curves.groupby("policy"):
        g = g.sort_values("fill_rate")
        out[family] = float(np.interp(fill, g["fill_rate"], g["avg_inventory_value"]))
    return pd.Series(out, name="avg_inventory_value")


def cost_sensitivity(
    df: pd.DataFrame,
    backtest: pd.DataFrame,
    holdout_fc: pd.DataFrame,
    holding_rates: tuple[float, ...] = (0.15, 0.25, 0.35),
    cost_shares: tuple[float, ...] = (0.6, 0.7, 0.8),
) -> pd.DataFrame:
    """Total cost of the baseline and the best LightGBM policy under other cost assumptions."""
    rows = []
    for hr in holding_rates:
        for cs in cost_shares:
            lab = PolicyLab(df, backtest, holdout_fc, cost_share=cs, holding_rate=hr)
            base = lab.baseline()
            best = min(
                (lab.optimised("LightGBM", b) for b in FILL_TARGETS),
                key=lambda r: r["total_cost"],
            )
            rows.append(
                {
                    "holding_rate": hr,
                    "cost_share": cs,
                    "baseline_cost": base["total_cost"],
                    "best_cost": best["total_cost"],
                    "best_fill_rate": best["fill_rate"],
                    "saving": 1 - best["total_cost"] / base["total_cost"],
                }
            )
    return pd.DataFrame(rows)


def policy_table(lab: PolicyLab, curves: pd.DataFrame) -> pd.DataFrame:
    """Headline comparison: today's rule against the forecast-based policies."""
    base = lab.baseline()
    opt = curves[curves["policy"] == "LightGBM + optimised service levels"]
    matched = opt[opt["fill_rate"] >= base["fill_rate"]].sort_values("setting").iloc[0]
    cheapest = curves.loc[curves["total_cost"].idxmin()]
    rows = [
        {"policy": "Today's rule: 17 days of 28-day average", **base},
        {"policy": "28-day average + 95% service level", **lab.blanket("MA28", 0.95)},
        {"policy": "LightGBM + 95% service level", **lab.blanket("LightGBM", 0.95)},
        {
            "policy": f"LightGBM + optimised levels (target {matched.setting:.1%})",
            **matched.drop(["policy", "setting"]).to_dict(),
        },
        {
            "policy": f"Lowest total cost: {cheapest.policy} ({cheapest.setting:.1%})",
            **cheapest.drop(["policy", "setting"]).to_dict(),
        },
    ]
    return pd.DataFrame(rows)


def main() -> None:
    from demand_replenishment.plots import plot_accuracy, plot_tradeoff

    parser = argparse.ArgumentParser(description="Score forecasts and compare policies.")
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)
    args.figures.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data, parse_dates=["date"])
    train, _ = split_holdout(df)
    dates = ["origin", "date"]
    backtest = pd.read_csv(args.data.parent / "forecasts_backtest.csv.gz", parse_dates=dates)
    holdout = pd.read_csv(args.data.parent / "forecasts_holdout.csv.gz", parse_dates=dates)

    acc = accuracy_table(backtest, item_classes(train), train)
    acc.round(3).to_csv(args.results / "forecast_accuracy.csv", index=False)
    plot_accuracy(acc, args.figures / "forecast_accuracy.png")

    lab = PolicyLab(df, backtest, holdout)
    base = lab.baseline()
    curves = tradeoff_curves(lab)
    curves.round(4).to_csv(args.results / "tradeoff_curves.csv", index=False)
    plot_tradeoff(curves, base, args.figures / "tradeoff.png")

    table = policy_table(lab, curves)
    table.round(4).to_csv(args.results / "policy_comparison.csv", index=False)
    need = inventory_at_fill(curves, base["fill_rate"])
    need["Today's rule"] = base["avg_inventory_value"]
    need.round(0).to_csv(args.results / "inventory_at_todays_fill_rate.csv")

    sens = cost_sensitivity(df, backtest, holdout)
    sens.round(4).to_csv(args.results / "cost_sensitivity.csv", index=False)

    cols = ["policy", "fill_rate", "avg_inventory_value", "total_cost"]
    print(table[cols].round(4).to_string(index=False))
    print(need.round(0).to_string())
    print(sens.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
