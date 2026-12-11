import pandas as pd
import pytest

from demand_replenishment.analysis import accuracy_table


def test_accuracy_table_by_class() -> None:
    origin = pd.Timestamp("2016-01-04")
    dates = pd.date_range("2016-01-05", periods=2)
    fc = pd.DataFrame(
        {
            "item_id": ["A", "A", "B", "B"],
            "origin": origin,
            "step": [1, 2, 1, 2],
            "date": list(dates) * 2,
            "actual": [2.0, 2.0, 0.0, 4.0],
            "M": [2.0, 2.0, 2.0, 2.0],
        }
    )
    classes = pd.DataFrame({"item_id": ["A", "B"], "demand_class": ["smooth", "lumpy"]})
    history = pd.DataFrame(
        {"item_id": ["A"] * 8 + ["B"] * 8, "date": list(range(8)) * 2, "demand": [1, 2] * 8}
    )
    out = accuracy_table(fc, classes, history, models=("M",)).set_index("demand_class")
    assert out.loc["smooth", "wape_daily"] == pytest.approx(0.0)
    assert out.loc["lumpy", "wape_daily"] == pytest.approx(4 / 4)
    assert out.loc["lumpy", "wape_10day"] == pytest.approx(0.0)  # 4 vs 4 over the window
    assert out.loc["all", "bias"] == pytest.approx(0.0)
    assert out.loc["all", "items"] == 2


def test_inventory_at_fill_interpolates() -> None:
    from demand_replenishment.analysis import inventory_at_fill

    curves = pd.DataFrame(
        {
            "policy": ["P", "P", "Q", "Q"],
            "fill_rate": [0.96, 0.98, 0.97, 0.99],
            "avg_inventory_value": [100.0, 200.0, 50.0, 70.0],
        }
    )
    out = inventory_at_fill(curves, 0.97)
    assert out["P"] == pytest.approx(150.0)
    assert out["Q"] == pytest.approx(50.0)
