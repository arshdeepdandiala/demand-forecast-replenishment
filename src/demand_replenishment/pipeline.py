"""Produce every model's forecasts for the backtest and the hold-out year, and cache them.

Two sets of weekly origins (Mondays, after that day's sales):

* **Backtest**: the last 26 Mondays of the training period whose 10-day window still ends
  inside training. Used for accuracy metrics and to measure each item's forecast error
  over the protection period (sigma, used for safety stock).
* **Hold-out**: the 52 Mondays of the hold-out year. These forecasts drive the policy
  simulation.

LightGBM is trained twice, each time on 52 weeks of origins whose targets all fall before
the first origin it will forecast, so it never sees the future.

Run with ``python -m demand_replenishment.pipeline``. The statistical models take about
20 seconds per origin (AutoETS dominates), so a full run is roughly half an hour on a laptop.
Results are written to ``data/processed/`` and re-used by the analysis.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd

from demand_replenishment.data import (
    CALENDAR_PATH,
    HOLDOUT_DAYS,
    PROCESSED_PATH,
    split_holdout,
    to_matrix,
)
from demand_replenishment.forecast import (
    HORIZON,
    STAT_MODELS,
    build_features,
    fit_lightgbm,
    predict_lightgbm,
    stat_forecasts,
    weekly_origins,
)

BACKTEST_WEEKS = 26
LGB_TRAIN_WEEKS = 52
MODELS = (*STAT_MODELS, "LightGBM")
OUT_DIR = PROCESSED_PATH.parent


def backtest_origins(train_end: pd.Timestamp, weeks: int = BACKTEST_WEEKS, h: int = HORIZON):
    """The last ``weeks`` Mondays whose h-day window ends on or before ``train_end``."""
    last = train_end - pd.Timedelta(days=h)
    candidates = weekly_origins(last - pd.Timedelta(days=7 * weeks + 7), last)
    return candidates[-weeks:]


def lgb_train_origins(first_forecast_origin: pd.Timestamp, weeks: int = LGB_TRAIN_WEEKS):
    """Mondays whose whole h-day target window ends before ``first_forecast_origin``."""
    last = first_forecast_origin - pd.Timedelta(days=HORIZON + 1)
    return weekly_origins(last - pd.Timedelta(days=7 * weeks + 7), last)[-weeks:]


def forecasts_for(
    df: pd.DataFrame,
    calendar: pd.DataFrame,
    origins: list[pd.Timestamp],
    n_jobs: int = -1,
) -> pd.DataFrame:
    """All models' forecasts from ``origins``, with the actual demand where it is known."""
    demand = to_matrix(df)
    price = to_matrix(df, "sell_price")
    stat = stat_forecasts(df, origins, n_jobs=n_jobs)

    train_rows = build_features(demand, price, calendar, lgb_train_origins(origins[0]))
    model = fit_lightgbm(train_rows)
    rows = build_features(demand, price, calendar, origins)
    lgb = predict_lightgbm(model, rows)

    keys = ["item_id", "origin", "step", "date"]
    out = stat.merge(lgb, on=keys, how="outer")
    actual = df[["item_id", "date", "demand"]].rename(columns={"demand": "actual"})
    return out.merge(actual, on=["item_id", "date"], how="left").sort_values(keys)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all forecast models and cache results.")
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--calendar", type=Path, default=CALENDAR_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    df = pd.read_csv(args.data, parse_dates=["date"])
    calendar = pd.read_csv(args.calendar, parse_dates=["date"], index_col="date")
    train, hold = split_holdout(df, HOLDOUT_DAYS)

    bt_origins = backtest_origins(train["date"].max())
    ho_origins = weekly_origins(hold["date"].min(), hold["date"].max())
    for name, origins in (("backtest", bt_origins), ("holdout", ho_origins)):
        fc = forecasts_for(df, calendar, origins)
        path = args.out_dir / f"forecasts_{name}.csv.gz"
        fc.to_csv(path, index=False)
        print(f"{name}: {len(origins)} origins, {len(fc):,} rows -> {path}")


if __name__ == "__main__":
    main()
