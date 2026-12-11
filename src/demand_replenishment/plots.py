"""Charts for the README. Static PNGs, light background, direct labels instead of legends."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE = "#257de0"  # LightGBM + optimised (categorical slot 1)
ORANGE = "#f47230"  # LightGBM + blanket (categorical slot 2)
GREY = "#8c8c8c"  # MA28 reference line
INK = "#191919"
QUIET = "#666666"
GRID = "#e6e6e6"

FAMILY_STYLE = {
    "LightGBM + optimised service levels": (BLUE, "LightGBM + optimised\nservice levels"),
    "LightGBM + blanket service level": (ORANGE, "LightGBM + one\nservice level"),
    "MA28 + blanket service level": (GREY, "28-day average +\none service level"),
}


def _style(ax: plt.Axes, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=QUIET, labelsize=10, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_tradeoff(curves: pd.DataFrame, baseline: dict[str, float], path: Path) -> None:
    """Average inventory needed for each fill rate, per policy family, with today's rule."""
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200)
    for family, (color, label) in FAMILY_STYLE.items():
        g = curves[curves["policy"] == family].sort_values("fill_rate")
        x, y = g["fill_rate"] * 100, g["avg_inventory_value"] / 1e3
        ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, zorder=3)
        ax.text(x.iloc[-1] + 0.08, y.iloc[-1], label, color=INK, fontsize=9, va="center", ha="left")
    bx, by = baseline["fill_rate"] * 100, baseline["avg_inventory_value"] / 1e3
    ax.scatter([bx], [by], s=70, color=INK, zorder=4)
    ax.annotate(
        "Today's rule\n(17 days of average sales)",
        (bx, by),
        xytext=(bx - 1.6, by + 6),
        fontsize=9,
        color=INK,
        arrowprops={"arrowstyle": "-", "color": QUIET, "linewidth": 0.8},
    )
    ax.axvline(bx, color=QUIET, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
    _style(ax, "both")
    ax.set_xlabel("Fill rate on the hold-out year, %", color=QUIET, fontsize=10)
    ax.set_ylabel("Average inventory value, $ thousands", color=QUIET, fontsize=10)
    lo = min(curves["fill_rate"].min(), baseline["fill_rate"]) * 100 - 0.3
    hi = curves["fill_rate"].max() * 100
    ax.set_xlim(lo, hi + 1.6)
    ax.set_ylim(0, max(curves["avg_inventory_value"].max(), by * 1e3) / 1e3 * 1.15)
    ax.set_title(
        "Lower and to the right is better: same fill rate, less stock",
        loc="left",
        fontsize=12,
        color=INK,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_accuracy(accuracy: pd.DataFrame, path: Path) -> None:
    """10-day WAPE per model over all items, best model highlighted."""
    t = accuracy[accuracy["demand_class"] == "all"].set_index("model")["wape_10day"]
    t = t.sort_values(ascending=False)
    labels = {
        "MA28": "28-day average",
        "SeasonalNaive": "Seasonal naive",
        "TSB": "TSB",
        "AutoETS": "AutoETS",
        "LightGBM": "LightGBM",
    }
    fig, ax = plt.subplots(figsize=(8, 3.0), dpi=200)
    colors = [BLUE if m == t.idxmin() else "#b8b8b8" for m in t.index]
    ax.barh([labels.get(m, m) for m in t.index], t * 100, color=colors, height=0.55)
    _style(ax, "x")
    for y, v in enumerate(t):
        ax.text(v * 100 + 0.6, y, f"{v:.1%}", va="center", fontsize=10, color=INK)
    ax.set_xlim(0, t.max() * 100 * 1.18)
    ax.set_xlabel("Forecast error over each 10-day window (WAPE), %", color=QUIET, fontsize=10)
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)
    ax.set_title(
        "LightGBM has the lowest error over the window that drives safety stock",
        loc="left",
        fontsize=12,
        color=INK,
        pad=12,
    )
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_cleaning_example(matrix: pd.DataFrame, cleaned, path: Path, days: int = 182) -> None:
    """One item's recent sales with censored stock-out runs shaded and capped outliers marked."""
    import numpy as np

    recent = matrix.columns[-days:]
    cen = cleaned.censored[recent]
    cap = cleaned.capped[recent]
    runs = cen.astype(int).diff(axis=1).clip(lower=0).sum(axis=1)  # runs started in window
    score = runs.where(cap.sum(axis=1) > 0, 0) * (matrix[recent].mean(axis=1) > 2)
    item = score.idxmax()
    sales = matrix.loc[item, recent]
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    flagged = cen.loc[item].to_numpy()
    starts = np.flatnonzero(np.diff(np.r_[0, flagged.astype(int)]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[flagged.astype(int), 0]) == -1)
    for k, (s, e) in enumerate(zip(starts, ends, strict=True)):
        ax.axvspan(
            recent[s] - pd.Timedelta(hours=12),
            recent[e] + pd.Timedelta(hours=12),
            color="#f4b9a0",
            alpha=0.6,
            linewidth=0,
            label="Suspected stock-out (censored)" if k == 0 else None,
        )
    ax.plot(recent, sales, color=GREY, linewidth=1.2, label="Sales")
    capped = cap.loc[item].to_numpy()
    ax.scatter(
        recent[capped],
        sales[capped],
        color=ORANGE,
        s=28,
        zorder=3,
        label="Outlier, capped for training",
    )
    ax.scatter(
        recent[capped],
        cleaned.demand.loc[item, recent][capped],
        color=BLUE,
        s=28,
        marker="_",
        linewidths=2,
        zorder=3,
        label="Value used for training",
    )
    ax.set_title(f"{item}: sales are not demand", loc="left", fontsize=11, color=INK)
    ax.set_ylabel("Units per day", color=QUIET)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
