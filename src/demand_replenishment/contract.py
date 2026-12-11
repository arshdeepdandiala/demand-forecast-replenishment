"""Write the inventory library's contract for several stores: ``forecasts/quantiles.csv.gz``.

The method is the one M5 chose on CA_1 by pinball loss on stock-out-free windows:
seasonal exponential smoothing on cleaned history, plus empirical error quantiles shrunk
towards the item's demand class (see ``quantiles.py`` and ``docs/quantiles.md``). It needs
only the demand table, not the slow v1 pipeline, so each store takes a few minutes.

Series: the four California stores and their total ("CA"), which stands in for the regional
DC's demand in ``inventory-optimization``. Prepare each one first with
``python -m demand_replenishment.data --store CA_2 --out data/processed/stores/CA_2/demand.csv.gz``.

Run with ``python -m demand_replenishment.contract``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from demand_replenishment.data import item_classes, split_holdout, to_matrix
from demand_replenishment.evaluation import censored_days, seasonal_es_cleaned
from demand_replenishment.forecast import HORIZON, weekly_origins
from demand_replenishment.pipeline import backtest_origins
from demand_replenishment.quantiles import (
    empirical_quantiles,
    error_quantiles,
    to_contract,
    window_sums,
)

METHOD = "Cleaned ES + error quantiles"
MODEL = "SeasonalES_clean"
STORES = ("CA_1", "CA_2", "CA_3", "CA_4", "CA")
STORES_DIR = Path("data/processed/stores")
CONTRACT_PATH = Path("forecasts/quantiles.csv.gz")


def with_actuals(fc: pd.DataFrame, demand: pd.DataFrame) -> pd.DataFrame:
    """Add each forecast day's date and actual demand (NaN past the data or before launch)."""
    out = fc.copy()
    out["date"] = pd.to_datetime(out["origin"]) + pd.to_timedelta(out["step"], unit="D")
    actual = demand.stack().rename("actual")
    actual.index.names = ["item_id", "date"]
    return out.join(actual, on=["item_id", "date"])


def store_contract(df: pd.DataFrame, store: str) -> pd.DataFrame:
    """Contract rows for one store: every complete 10-day window of the hold-out year."""
    train, hold = split_holdout(df)
    demand = to_matrix(df).astype(float)
    dates = pd.DatetimeIndex(demand.columns)
    bt_origins = backtest_origins(train["date"].max())
    ho_origins = weekly_origins(hold["date"].min(), hold["date"].max())
    fit_end = dates.get_loc(bt_origins[0])
    flags = censored_days(demand)
    classes = item_classes(train).set_index("item_id")["demand_class"]

    windows = {}
    for name, origins in (("backtest", bt_origins), ("holdout", ho_origins)):
        fc = with_actuals(seasonal_es_cleaned(demand, origins, fit_end, HORIZON), demand)
        windows[name] = window_sums(fc, MODEL, flags)
    item_q, class_q = error_quantiles(windows["backtest"], classes)
    q = empirical_quantiles(windows["holdout"], item_q, class_q, classes)
    return to_contract(q, METHOD, classes, store=store)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write quantiles.csv.gz for several stores.")
    parser.add_argument("--stores", nargs="+", default=list(STORES))
    parser.add_argument("--stores-dir", type=Path, default=STORES_DIR)
    parser.add_argument("--out", type=Path, default=CONTRACT_PATH)
    args = parser.parse_args()

    parts = []
    for store in args.stores:
        df = pd.read_csv(args.stores_dir / store / "demand.csv.gz", parse_dates=["date"])
        part = store_contract(df, store)
        print(f"{store}: {part['item_id'].nunique()} items, {len(part):,} rows", flush=True)
        parts.append(part)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_csv(args.out, index=False, float_format="%.2f")


if __name__ == "__main__":
    main()
