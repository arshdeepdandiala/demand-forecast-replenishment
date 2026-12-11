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
