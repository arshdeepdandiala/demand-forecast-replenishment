"""Evaluation and forecast value added (FVA) for the whole forecasting engine.

What is measured (Vandeput DSSCF ch. 2 and 27; DFBP ch. 3, 6 and 8-10):

* **Error metrics:** bias, MAE, RMSE, WAPE (= MAE / mean demand) and RMSE% at daily level and
  on **risk-horizon sums** D^H = d_{o+1} + ... + d_{o+H}, H = 10 days (review 7 + lead time 3).
  Inventory feels the risk-horizon error, so that is the headline.
* **Portfolio KPI:** WAPE in dollars, each item's errors weighted by its price, so a miss on an
  expensive fast seller counts more than one on a cheap slow item (DSSCF 27.1).
* **Uncensored scoring:** windows that contain a suspected stock-out day (hindsight, from M1's
  censoring) are also scored separately. Sales are not demand on those days, so a forecast of
  true demand looks wrong there (DFBP ch. 3).
* **FVA:** each step of the pipeline against the one before it and against seasonal naive,
  in points of risk-horizon WAPE. A step that adds nothing is reported as such (DSSCF ch. 27).

Run with ``python -m demand_replenishment.evaluation`` after the v1 pipeline, smoothing and ml.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from demand_replenishment.cleaning import RATE_WINDOW, clean
from demand_replenishment.data import PROCESSED_PATH, item_economics, to_matrix
from demand_replenishment.forecast import FIT_WINDOW_DAYS, HORIZON
from demand_replenishment.pipeline import OUT_DIR
from demand_replenishment.smoothing import fit, forecast, run

KEYS = ["item_id", "origin", "step"]

# The FVA chain, in pipeline order: (label, column)
CHAIN = [
    ("Seasonal naive (benchmark)", "SeasonalNaive"),
    ("28-day moving average (current rule)", "MA28"),
    ("Seasonal ES, raw sales", "SeasonalES"),
    ("Seasonal ES, cleaned history", "SeasonalES_clean"),
    ("LightGBM v1", "LightGBM"),
    ("LightGBM v2", "LightGBMv2"),
]
REFERENCES = [("AutoETS (statsforecast)", "AutoETS"), ("TSB (Croston family)", "TSB")]


# --------------------------------------------------------------------------- metrics


def scores(actual: pd.Series, fc: pd.Series, weight: pd.Series | None = None) -> dict:
    """Bias, MAE, RMSE, WAPE and RMSE% (DSSCF ch. 2); value-weighted WAPE if ``weight`` given."""
    a, f = actual.to_numpy(float), fc.to_numpy(float)
    e = f - a
    mean = a.mean()
    out = {
        "bias_pct": e.sum() / a.sum(),
        "mae": np.abs(e).mean(),
        "rmse": np.sqrt((e**2).mean()),
        "wape": np.abs(e).sum() / a.sum(),
        "rmse_pct": np.sqrt((e**2).mean()) / mean,
    }
    if weight is not None:
        w = weight.to_numpy(float)
        out["wape_value"] = (w * np.abs(e)).sum() / (w * a).sum()
    return out


def risk_horizon(fc: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Sum each (item, origin) window over its H days: one row per window."""
    agg = {m: "sum" for m in [*models, "actual"]}
    agg["censored"] = "max"
    return fc.groupby(["item_id", "origin"], as_index=False).agg(agg)


def evaluation_table(daily: pd.DataFrame, models: list[str], price: pd.Series) -> pd.DataFrame:
    """Every metric for every model at daily and risk-horizon level, all and uncensored rows."""
    windows = risk_horizon(daily, models)
    rows = []
    for level, frame in (("daily", daily), (f"{HORIZON}-day", windows)):
        for subset, part in (("all", frame), ("uncensored", frame[~frame["censored"]])):
            weight = part["item_id"].map(price)
            for m in models:
                rows.append(
                    {
                        "level": level,
                        "rows": subset,
                        "model": m,
                        "n": len(part),
                        **scores(part["actual"], part[m], weight),
                    }
                )
    return pd.DataFrame(rows)


def fva_table(table: pd.DataFrame, chain=CHAIN, rows: str = "all") -> pd.DataFrame:
    """Risk-horizon WAPE along the chain, with the value each step adds (in points)."""
    t = table[(table["level"] == f"{HORIZON}-day") & (table["rows"] == rows)].set_index("model")
    out = pd.DataFrame(
        {
            "step": [label for label, _ in chain],
            "model": [m for _, m in chain],
            "wape": [t.loc[m, "wape"] for _, m in chain],
            "wape_value": [t.loc[m, "wape_value"] for _, m in chain],
            "bias_pct": [t.loc[m, "bias_pct"] for _, m in chain],
        }
    )
    # Positive FVA = the step lowered the error.
    out["fva_vs_previous_pts"] = -out["wape"].diff() * 100
    out["fva_vs_naive_pts"] = (out["wape"].iloc[0] - out["wape"]) * 100
    return out


# --------------------------------------------------------------------------- cleaned ES


def seasonal_es_cleaned(
    demand: pd.DataFrame, origins: list[pd.Timestamp], fit_end: int, h: int = HORIZON
) -> pd.DataFrame:
    """Seasonal ES on cleaned history, with the cleaning redone at every origin.

    Stock-out censoring judges a zero run by its length, so a run still open at an origin can
    only be judged on the days seen so far. Re-cleaning up to each origin keeps the forecast
    free of hindsight. Parameters are fitted once, on the cleaned 730 days before ``fit_end``.
    """
    dates = pd.DatetimeIndex(demand.columns)
    fit_start = max(0, fit_end - FIT_WINDOW_DAYS)
    lo = max(0, fit_start - RATE_WINDOW)  # censoring needs some history before the window
    window = clean(demand.iloc[:, lo:fit_end], method="none").demand.to_numpy()
    params, _ = fit(window[:, fit_start - lo :], "SeasonalES")
    frames = []
    for origin in origins:
        o = dates.get_loc(origin)
        cleaned = clean(demand.iloc[:, lo : o + 1], method="none").demand.to_numpy()
        _, state = run(cleaned[:, fit_start - lo :], params, "SeasonalES")
        fc = forecast(state, params, "SeasonalES", h)
        for k in range(h):
            frames.append(
                pd.DataFrame(
                    {
                        "item_id": demand.index,
                        "origin": origin,
                        "step": k + 1,
                        "SeasonalES_clean": fc[:, k],
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- assembly


def assemble(out_dir: Path, name: str) -> pd.DataFrame:
    """All cached forecasts for one origin set on the same keys, with the actual demand."""
    base = pd.read_csv(out_dir / f"forecasts_{name}.csv.gz", parse_dates=["origin", "date"])
    es = pd.read_csv(out_dir / f"forecasts_es_{name}.csv.gz", parse_dates=["origin"])
    ml = pd.read_csv(out_dir / f"forecasts_ml_{name}.csv.gz", parse_dates=["origin"])
    out = base.merge(es.drop(columns="date"), on=KEYS, how="left")
    return out.merge(ml[[*KEYS, "LightGBMv2"]], on=KEYS, how="left")


def censored_days(demand: pd.DataFrame) -> pd.Series:
    """Hindsight stock-out flags for every (item, date), for scoring only."""
    mask = clean(demand, method="none").censored
    s = mask.stack()
    s.index.names = ["item_id", "date"]
    return s.rename("censored")


def plot_fva(panels: dict[str, pd.DataFrame], path: Path) -> None:
    """One horizontal bar panel per row subset: risk-horizon WAPE along the chain."""
    import matplotlib.pyplot as plt

    ink, muted, accent = "#1f2328", "#6e7781", "#2f6fbd"
    fig, axes = plt.subplots(1, len(panels), figsize=(12, 4.2), sharey=True)
    top = max(f["wape"].max() for f in panels.values()) * 100 * 1.3  # one scale for all panels
    for ax, (title, fva) in zip(np.atleast_1d(axes), panels.items(), strict=True):
        y = np.arange(len(fva))[::-1]
        values = fva["wape"].to_numpy() * 100
        ax.barh(y, values, color=accent, height=0.6)
        for k, (yi, v) in enumerate(zip(y, values, strict=True)):
            note = "" if k == 0 else f"   {fva['fva_vs_previous_pts'].iloc[k]:+.1f} pts"
            ax.text(v + 0.4, yi, f"{v:.1f}%{note}", va="center", color=ink, fontsize=9)
        ax.set_yticks(y, fva["step"])
        ax.set_xlim(0, top)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(f"{HORIZON}-day WAPE (lower is better)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=muted)
        ax.grid(axis="x", color="#d0d7de", lw=0.6)
        ax.set_axisbelow(True)
    fig.suptitle("Forecast value added, hold-out year", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation and forecast value added.")
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    df = pd.read_csv(args.data, parse_dates=["date"])
    demand = to_matrix(df).astype(float)
    dates = pd.DatetimeIndex(demand.columns)
    price = item_economics(df)["price"]
    flags = censored_days(demand)

    backtest = pd.read_csv(args.out_dir / "forecasts_backtest.csv.gz", parse_dates=["origin"])
    fit_end = dates.get_loc(backtest["origin"].min())  # same fit window as smoothing.py
    fc = assemble(args.out_dir, "holdout")
    origins = sorted(fc["origin"].unique())
    fc = fc.merge(seasonal_es_cleaned(demand, origins, fit_end), on=KEYS, how="left")
    fc = fc.join(flags, on=["item_id", "date"])
    fc["censored"] = fc["censored"].eq(True)  # days outside the flag table were not censored

    models = [m for _, m in CHAIN + REFERENCES]
    fc = fc.dropna(subset=[*models, "actual"])
    table = evaluation_table(fc, models, price)
    fva = fva_table(table)
    fva_unc = fva_table(table, rows="uncensored")
    refs = fva_table(table, chain=REFERENCES)

    args.results.mkdir(exist_ok=True)
    table.to_csv(args.results / "evaluation.csv", index=False, float_format="%.4f")
    fva.to_csv(args.results / "fva.csv", index=False, float_format="%.4f")
    fva_unc.to_csv(args.results / "fva_uncensored.csv", index=False, float_format="%.4f")
    plot_fva(
        {
            "All windows (scored against sales)": fva,
            "Windows without a suspected stock-out": fva_unc,
        },
        args.figures / "fva.png",
    )
    share = fc["censored"].mean()
    win_share = risk_horizon(fc, models)["censored"].mean()
    print(f"censored days {share:.1%}, windows with a censored day {win_share:.1%}")
    print(fva.to_string(index=False))
    print(fva_unc.to_string(index=False))
    print(refs.to_string(index=False))


if __name__ == "__main__":
    main()
