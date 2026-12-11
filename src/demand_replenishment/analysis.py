"""Run the full comparison and write results tables and charts.

``accuracy_table`` scores the cached backtest forecasts. The policy comparison is added
in the next milestone.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from demand_replenishment.data import PROCESSED_PATH, item_classes, split_holdout
from demand_replenishment.metrics import bias, mase, wape
from demand_replenishment.pipeline import MODELS

RESULTS_DIR = Path("results")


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


def main() -> None:
    parser = argparse.ArgumentParser(description="Score forecasts and compare policies.")
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    args.results.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.data, parse_dates=["date"])
    train, _ = split_holdout(df)
    classes = item_classes(train)
    backtest = pd.read_csv(
        args.data.parent / "forecasts_backtest.csv.gz", parse_dates=["origin", "date"]
    )
    acc = accuracy_table(backtest, classes, train)
    acc.round(3).to_csv(args.results / "forecast_accuracy.csv", index=False)
    print(acc[acc["demand_class"] == "all"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
