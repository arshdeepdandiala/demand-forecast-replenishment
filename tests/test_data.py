import numpy as np
import pandas as pd
import pytest

from demand_replenishment.data import (
    classify_demand,
    item_economics,
    load_slice,
    split_holdout,
)


@pytest.fixture
def raw_dir(tmp_path):
    """Tiny files in the M5 layout: 2 items in the slice, 1 outside it, 14 days."""
    dates = pd.date_range("2016-01-04", periods=14)  # Monday
    weeks = [11601] * 7 + [11602] * 7
    pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "wm_yr_wk": weeks,
            "weekday": dates.day_name(),
            "event_name_1": [None] * 13 + ["SuperBowl"],
            "snap_CA": [1, 0] * 7,
        }
    ).to_csv(tmp_path / "calendar.csv", index=False)
    sales = pd.DataFrame(
        {
            "item_id": ["FOODS_3_001", "FOODS_3_002", "HOBBIES_1_001"],
            "dept_id": ["FOODS_3", "FOODS_3", "HOBBIES_1"],
            "store_id": ["CA_1"] * 3,
        }
    )
    for k in range(1, 15):
        sales[f"d_{k}"] = [k, 0 if k <= 7 else 3, 1]
    sales.to_csv(tmp_path / "sales_train_evaluation.csv", index=False)
    pd.DataFrame(
        {
            "store_id": ["CA_1"] * 4,
            "item_id": ["FOODS_3_001", "FOODS_3_001", "FOODS_3_002", "HOBBIES_1_001"],
            "wm_yr_wk": [11601, 11602, 11602, 11601],
            "sell_price": [2.0, 2.5, 4.0, 9.0],
        }
    ).to_csv(tmp_path / "sell_prices.csv", index=False)
    return tmp_path


def test_load_slice_filters_and_drops_prelaunch(raw_dir) -> None:
    df = load_slice(raw_dir)
    assert set(df["item_id"]) == {"FOODS_3_001", "FOODS_3_002"}
    counts = df.groupby("item_id").size()
    assert counts["FOODS_3_001"] == 14
    assert counts["FOODS_3_002"] == 7  # not priced in week 1, so not on sale yet
    assert df.loc[df["item_id"] == "FOODS_3_001", "sell_price"].tolist() == [2.0] * 7 + [2.5] * 7
    assert df["snap"].iloc[0] == 1 and df["event"].iloc[13] == "SuperBowl"


def test_split_holdout_by_date(raw_dir) -> None:
    train, hold = split_holdout(load_slice(raw_dir), holdout_days=5)
    assert hold["date"].nunique() == 5
    assert train["date"].max() < hold["date"].min()


def test_item_economics(raw_dir) -> None:
    eco = item_economics(load_slice(raw_dir), cost_share=0.7, holding_rate=0.25)
    row = eco.loc["FOODS_3_002"]
    assert row["unit_cost"] == pytest.approx(2.8)
    assert row["lost_margin"] == pytest.approx(1.2)
    assert row["holding_cost"] == pytest.approx(0.25 * 2.8 / 365)


@pytest.mark.parametrize(
    ("series", "label"),
    [
        ([5, 6, 5, 6, 5, 6], "smooth"),
        ([1, 20, 1, 30, 2, 40], "erratic"),
        ([0, 0, 5, 0, 0, 5, 0, 0, 6], "intermittent"),
        ([0, 0, 1, 0, 0, 30, 0, 0, 2], "lumpy"),
        ([0, 0, 0], "no demand"),
    ],
)
def test_classify_demand(series, label) -> None:
    assert classify_demand(np.array(series))[2] == label


def test_state_code_sums_its_stores(raw_dir) -> None:
    sales = pd.read_csv(raw_dir / "sales_train_evaluation.csv")
    other = sales.assign(store_id="CA_2")
    other.loc[:, [f"d_{k}" for k in range(1, 15)]] *= 10
    tx = sales.assign(store_id="TX_1")  # another state: must be left out
    pd.concat([sales, other, tx]).to_csv(raw_dir / "sales_train_evaluation.csv", index=False)
    prices = pd.read_csv(raw_dir / "sell_prices.csv")
    pd.concat([prices, prices.assign(store_id="CA_2", sell_price=prices["sell_price"] + 1)]).to_csv(
        raw_dir / "sell_prices.csv", index=False
    )
    one = load_slice(raw_dir, "CA_1").set_index(["item_id", "date"])
    total = load_slice(raw_dir, "CA").set_index(["item_id", "date"])
    assert (total["demand"] == 11 * one["demand"]).all()
    assert (total["sell_price"] == one["sell_price"] + 0.5).all()  # mean across stores
