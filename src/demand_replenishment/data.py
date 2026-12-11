"""Download the public M5 data, select the item slice and build daily demand series.

The M5 dataset (Walmart daily unit sales, Jan 2011 to May 2016) is public. This module
downloads a mirror of it, keeps one store and one department, and returns a long table
with one row per item and day:

    item_id, date, demand, sell_price, weekday, event, snap

Days before an item's first recorded price are dropped: the item was not on sale yet,
so its zeros are not real demand.
"""

from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

M5_URL = "https://raw.githubusercontent.com/Nixtla/m5-forecasts/main/datasets/m5.zip"
M5_FILES = ("sales_train_evaluation.csv", "calendar.csv", "sell_prices.csv")
STORE = "CA_1"
DEPT = "FOODS_3"
HOLDOUT_DAYS = 364

RAW_DIR = Path("data/raw")
PROCESSED_PATH = Path("data/processed/demand.csv.gz")
CALENDAR_PATH = Path("data/processed/calendar.csv")

# Cost assumptions (M5 has prices but no costs). Varied in the sensitivity analysis.
COST_SHARE = 0.70  # unit cost as a share of the selling price
HOLDING_RATE = 0.25  # annual holding cost as a share of unit cost

# Syntetos-Boylan cut-offs for demand classification.
ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49


def download_m5(raw_dir: Path = RAW_DIR, url: str = M5_URL) -> Path:
    """Download and extract the three M5 files we need. Skips files already present."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    if all((raw_dir / f).exists() for f in M5_FILES):
        return raw_dir
    zip_path = raw_dir / "m5.zip"
    if not zip_path.exists():
        with urllib.request.urlopen(url) as resp, open(zip_path, "wb") as out:
            shutil.copyfileobj(resp, out)
    with zipfile.ZipFile(zip_path) as zf:
        for name in M5_FILES:
            zf.extract(name, raw_dir)
    zip_path.unlink()
    return raw_dir


def state_of(store: str) -> str:
    """ "CA_1" -> "CA"; a state code on its own ("CA") means the total of its stores."""
    return store.split("_")[0]


def _store_mask(chunk: pd.DataFrame, store: str) -> pd.Series:
    """Rows for one store, or for every store in a state when ``store`` is a state code."""
    if "_" in store:
        return chunk["store_id"] == store
    return chunk["store_id"].str.startswith(store + "_")


def _read_calendar(raw_dir: Path, store: str = STORE) -> pd.DataFrame:
    cal = pd.read_csv(raw_dir / "calendar.csv", parse_dates=["date"])
    if "d" not in cal.columns:  # some mirrors drop the d_ column; rows are in day order
        cal["d"] = [f"d_{k}" for k in range(1, len(cal) + 1)]
    snap_col = f"snap_{state_of(store)}"
    if "event_type_1" not in cal.columns:
        cal["event_type_1"] = np.nan
    return cal.rename(
        columns={"event_name_1": "event", "event_type_1": "event_type", snap_col: "snap"}
    )[["d", "date", "wm_yr_wk", "weekday", "event", "event_type", "snap"]]


def load_calendar(raw_dir: Path = RAW_DIR, store: str = STORE) -> pd.DataFrame:
    """Daily calendar indexed by date with ``snap``, ``event`` and ``event_type``.

    It runs past the last sales day, so forecasts made near the end know upcoming events.
    """
    return _read_calendar(raw_dir, store).set_index("date")[["snap", "event", "event_type"]]


def _read_sales(raw_dir: Path, store: str, dept: str) -> pd.DataFrame:
    chunks = []
    for chunk in pd.read_csv(raw_dir / "sales_train_evaluation.csv", chunksize=2000):
        chunks.append(chunk[_store_mask(chunk, store) & (chunk["dept_id"] == dept)])
    sales = pd.concat(chunks, ignore_index=True)
    day_cols = [c for c in sales.columns if c.startswith("d_")]
    sales = sales.groupby("item_id", as_index=False)[day_cols].sum()  # a state = its stores
    return sales.melt(id_vars="item_id", value_vars=day_cols, var_name="d", value_name="demand")


def _read_prices(raw_dir: Path, store: str, dept: str) -> pd.DataFrame:
    chunks = []
    for chunk in pd.read_csv(raw_dir / "sell_prices.csv", chunksize=500_000):
        keep = _store_mask(chunk, store) & chunk["item_id"].str.startswith(dept + "_")
        chunks.append(chunk.loc[keep, ["item_id", "wm_yr_wk", "sell_price"]])
    prices = pd.concat(chunks, ignore_index=True)
    return prices.groupby(["item_id", "wm_yr_wk"], as_index=False)["sell_price"].mean()


def load_slice(raw_dir: Path = RAW_DIR, store: str = STORE, dept: str = DEPT) -> pd.DataFrame:
    """Return the long daily demand table for one store and department.

    ``store`` is an M5 store id ("CA_2"), or a state code ("CA") for the sum of its stores,
    which stands in for the regional DC's demand. Prices are then averaged across stores.
    """
    cal = _read_calendar(raw_dir, store)
    sales = _read_sales(raw_dir, store, dept).merge(cal, on="d", how="left")
    prices = _read_prices(raw_dir, store, dept)
    df = sales.merge(prices, on=["item_id", "wm_yr_wk"], how="left")
    first_priced = df.dropna(subset=["sell_price"]).groupby("item_id")["date"].min()
    df = df[df["date"] >= df["item_id"].map(first_priced)]
    # A few weeks inside an item's life have no price row; carry the last known price.
    df = df.sort_values(["item_id", "date"])
    df["sell_price"] = df.groupby("item_id")["sell_price"].ffill()
    df["demand"] = df["demand"].astype(int)
    df["snap"] = df["snap"].astype(int)
    cols = ["item_id", "date", "demand", "sell_price", "weekday", "event", "snap"]
    return df[cols].reset_index(drop=True)


def split_holdout(
    df: pd.DataFrame, holdout_days: int = HOLDOUT_DAYS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by date: everything before the last ``holdout_days`` days is training."""
    cutoff = df["date"].max() - pd.Timedelta(days=holdout_days - 1)
    return df[df["date"] < cutoff].copy(), df[df["date"] >= cutoff].copy()


def classify_demand(demand: np.ndarray) -> tuple[float, float, str]:
    """Syntetos-Boylan class of one demand series.

    ADI is the average number of days between non-zero demands, and CV^2 is the squared
    coefficient of variation of the non-zero demand sizes.
    """
    demand = np.asarray(demand, dtype=float)
    nonzero = demand[demand > 0]
    if len(nonzero) == 0:
        return float("inf"), float("nan"), "no demand"
    adi = len(demand) / len(nonzero)
    cv2 = float((nonzero.std() / nonzero.mean()) ** 2)
    if adi < ADI_CUTOFF:
        label = "smooth" if cv2 < CV2_CUTOFF else "erratic"
    else:
        label = "intermittent" if cv2 < CV2_CUTOFF else "lumpy"
    return adi, cv2, label


def item_classes(train: pd.DataFrame) -> pd.DataFrame:
    """ADI, CV^2 and demand class for every item, computed on the training period only."""
    rows = []
    for item, grp in train.groupby("item_id"):
        adi, cv2, label = classify_demand(grp["demand"].to_numpy())
        rows.append({"item_id": item, "adi": adi, "cv2": cv2, "demand_class": label})
    return pd.DataFrame(rows)


def item_economics(
    df: pd.DataFrame, cost_share: float = COST_SHARE, holding_rate: float = HOLDING_RATE
) -> pd.DataFrame:
    """Unit cost v, daily holding cost h and lost margin g per item, from the mean price."""
    price = df.groupby("item_id")["sell_price"].mean().sort_index()
    unit_cost = cost_share * price
    return pd.DataFrame(
        {
            "price": price,
            "unit_cost": unit_cost,
            "holding_cost": holding_rate * unit_cost / 365,
            "lost_margin": price - unit_cost,
        }
    )


def to_matrix(df: pd.DataFrame, value: str = "demand") -> pd.DataFrame:
    """Pivot the long table to items x dates. Days before an item launched are NaN."""
    return df.pivot(index="item_id", columns="date", values=value).sort_index()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download M5 and build the demand table.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--store", default=STORE, help='M5 store ("CA_2") or state total ("CA")')
    args = parser.parse_args()
    download_m5(args.raw_dir)
    df = load_slice(args.raw_dir, args.store)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    load_calendar(args.raw_dir, args.store).to_csv(args.out.parent / CALENDAR_PATH.name)
    train, _ = split_holdout(df)
    classes = item_classes(train)
    start, end = df["date"].min(), df["date"].max()
    print(f"{df['item_id'].nunique()} items, {start:%Y-%m-%d} to {end:%Y-%m-%d}")
    print(classes["demand_class"].value_counts().to_string())


if __name__ == "__main__":
    main()
