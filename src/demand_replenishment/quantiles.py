"""Quantile forecasts of risk-horizon demand, the contract columns, and a rerun.

For each item i and weekly origin o, the target is the 10-day demand
D^H_io = d_{i,o+1} + ... + d_{i,o+10} (review period 7 + lead time 3, DFBP ch. 6), and the
output is its quantiles q_tau for tau in {0.50, 0.80, 0.90, 0.95, 0.98, 0.99}.

Two methods (IOMS ch. 4 and 9 on going beyond the normal assumption):

1. **Empirical error quantiles.** Point forecast F_io plus a quantile of the item's past
   10-day errors. With 26 backtest windows an item's own 99th percentile is mostly noise, so
   errors are scaled by the item's mean window demand and the item's quantile is shrunk towards
   its demand class: r_tau = w r_item + (1 - w) r_class, with w = n / (n + N0). Applied to two
   point forecasts: LightGBM v2 and seasonal ES on cleaned history.
2. **LightGBM quantile regression.** One model per tau with the pinball loss, trained directly
   on 10-day sums, so no error distribution is assumed.

Errors are measured only on windows without a suspected stock-out: on the others, sales are not
demand (DFBP ch. 3).

Judged by **pinball loss** and **coverage** (share of outcomes at or below q_tau). Then each
quantile set drives the v1 replenishment simulation with S_io = q_tau, under two views of demand:
sales as recorded (v1), and sales with suspected stock-out days filled in with the item's
recent rate. The truth lies between the two.

Run with ``python -m demand_replenishment.quantiles`` after the other stages.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from demand_replenishment.analysis import PolicyLab
from demand_replenishment.cleaning import RATE_WINDOW, clean
from demand_replenishment.data import (
    CALENDAR_PATH,
    PROCESSED_PATH,
    STORE,
    item_classes,
    split_holdout,
    to_matrix,
)
from demand_replenishment.evaluation import censored_days, seasonal_es_cleaned
from demand_replenishment.forecast import HORIZON
from demand_replenishment.ml import prepare
from demand_replenishment.pipeline import OUT_DIR

TAUS = (0.50, 0.80, 0.90, 0.95, 0.98, 0.99)  # the contract
CURVE_TAUS = (0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99)  # for trade-off curves
ALL_TAUS = tuple(sorted(set(TAUS) | set(CURVE_TAUS)))
SHRINK_N0 = 20  # windows: an item with 20 clean windows gets half its own, half its class
Z90 = 1.2816  # standard normal 90% point, for the normal-equivalent std
QUANTILE_ROUNDS = 300
WINDOW_FEATURES = [
    "ma7",
    "ma28",
    "ma91",
    "same_weekday_4w",
    "zero_share_28",
    "days_since_sale",
    "price_ratio",
    "promo_days",
    "event_days",
    "snap_days",
    "month",
    "demand_class",
    "season_cluster",
]
WINDOW_CATEGORICAL = ["demand_class", "season_cluster"]


# --------------------------------------------------------------------------- windows


def window_sums(fc: pd.DataFrame, model: str, censored: pd.Series) -> pd.DataFrame:
    """One row per (item, origin): forecast and actual 10-day sums, and a stock-out flag.

    Only complete windows (all H days present) are kept.
    """
    part = fc[["item_id", "origin", "date", "step", model, "actual"]].copy()
    part = part.join(censored, on=["item_id", "date"])
    part["censored"] = part["censored"].eq(True)
    g = part.groupby(["item_id", "origin"])
    out = g.agg(
        forecast=(model, "sum"),
        actual=("actual", "sum"),
        days=("actual", "count"),
        censored=("censored", "max"),
    ).reset_index()
    return out[out["days"] == HORIZON].drop(columns="days")


# --------------------------------------------------------------------------- method 1


def error_quantiles(
    backtest: pd.DataFrame, classes: pd.Series, taus=ALL_TAUS, n0: int = SHRINK_N0
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Shrunk relative error quantiles per item, and the class quantiles as a fallback.

    ``backtest`` comes from ``window_sums``. Relative error = (actual - forecast) / scale,
    scale = the item's mean clean-window demand.
    """
    clean_w = backtest[~backtest["censored"]].copy()
    scale = clean_w.groupby("item_id")["actual"].mean().clip(lower=0.5)
    clean_w["rel"] = (clean_w["actual"] - clean_w["forecast"]) / clean_w["item_id"].map(scale)
    clean_w["demand_class"] = clean_w["item_id"].map(classes)
    by_class = clean_w.groupby("demand_class")["rel"].quantile(list(taus)).unstack()
    by_class.loc["all"] = clean_w["rel"].quantile(list(taus)).to_numpy()
    by_item = clean_w.groupby("item_id")["rel"].quantile(list(taus)).unstack()
    n = clean_w.groupby("item_id").size()
    w = (n / (n + n0)).reindex(by_item.index)
    cls = classes.reindex(by_item.index).fillna("all")
    prior = by_class.reindex(cls.to_numpy()).set_axis(by_item.index)
    shrunk = by_item.mul(w, axis=0) + prior.mul(1 - w, axis=0)
    shrunk["scale"] = scale.reindex(shrunk.index)
    return shrunk, by_class


def empirical_quantiles(
    windows: pd.DataFrame, item_q: pd.DataFrame, class_q: pd.DataFrame, classes: pd.Series
) -> pd.DataFrame:
    """q_tau = max(0, F + r_tau * scale). Items without backtest windows use their class
    quantile (or the pooled one, if their class has no clean windows either) and their own
    forecast as the scale."""
    taus = [t for t in class_q.columns]
    out = windows[["item_id", "origin", "forecast"]].copy()
    rel = item_q.reindex(out["item_id"])[taus].to_numpy(copy=True)
    cls = classes.reindex(out["item_id"]).fillna("all")
    cls = cls.where(cls.isin(class_q.index), "all").to_numpy()
    fallback = class_q.reindex(cls)[taus].to_numpy()
    missing = np.isnan(rel).any(axis=1)
    rel[missing] = fallback[missing]
    scale = item_q["scale"].reindex(out["item_id"]).to_numpy()
    scale = np.where(np.isnan(scale), np.maximum(out["forecast"].to_numpy(), 0.5), scale)
    q = np.maximum(out["forecast"].to_numpy()[:, None] + rel * scale[:, None], 0.0)
    q = np.maximum.accumulate(q, axis=1)  # never let a higher tau fall below a lower one
    for k, tau in enumerate(taus):
        out[tau] = q[:, k]
    return out.rename(columns={"forecast": "mean"})


# --------------------------------------------------------------------------- method 2


def window_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Collapse step-level feature rows (``ml.prepare``) to one row per (item, origin)."""
    first = rows[rows["step"] == 1].set_index(["item_id", "origin"])
    g = rows.groupby(["item_id", "origin"])
    out = first[
        [
            "ma7",
            "ma28",
            "ma91",
            "same_weekday_4w",
            "zero_share_28",
            "days_since_sale",
            "price_ratio",
            "demand_class",
            "season_cluster",
        ]
    ].copy()
    out["promo_days"] = g["promo"].sum()
    out["event_days"] = g["event_type"].apply(lambda s: int((s > 0).sum()))
    out["snap_days"] = g["snap"].sum()
    out["month"] = pd.DatetimeIndex(out.index.get_level_values("origin")).month
    full = g["y"].count() == HORIZON
    out["y"] = g["y"].sum().where(full)
    return out.reset_index()


def fit_quantile_models(train: pd.DataFrame, taus=ALL_TAUS, seed: int = 42) -> dict:
    import lightgbm as lgb

    rows = train.dropna(subset=["y"])
    models = {}
    for tau in taus:
        params = {
            "objective": "quantile",
            "alpha": tau,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_data_in_leaf": 40,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "seed": seed,
            "verbose": -1,
        }
        data = lgb.Dataset(
            rows[WINDOW_FEATURES], label=rows["y"], categorical_feature=WINDOW_CATEGORICAL
        )
        models[tau] = lgb.train(params, data, num_boost_round=QUANTILE_ROUNDS)
    return models


def lgb_quantiles(models: dict, rows: pd.DataFrame) -> pd.DataFrame:
    taus = sorted(models)
    q = np.column_stack([np.clip(models[t].predict(rows[WINDOW_FEATURES]), 0, None) for t in taus])
    q = np.sort(q, axis=1)  # remove quantile crossing
    out = rows[["item_id", "origin"]].copy()
    for k, tau in enumerate(taus):
        out[tau] = q[:, k]
    return out


# --------------------------------------------------------------------------- scoring


def pinball(actual: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    """Pinball (quantile) loss: tau * (y - q) if y >= q, else (1 - tau) * (q - y)."""
    diff = actual - q
    return np.where(diff >= 0, tau * diff, (tau - 1) * diff)


def score_quantiles(q: pd.DataFrame, outcomes: pd.DataFrame, classes: pd.Series, taus=TAUS):
    """Coverage and pinball loss (scaled by mean demand) per tau, demand class and subset."""
    m = q.merge(outcomes[["item_id", "origin", "actual", "censored"]], on=["item_id", "origin"])
    m["demand_class"] = m["item_id"].map(classes)
    rows = []
    for subset, part in (("all", m), ("uncensored", m[~m["censored"]])):
        for cls, g in [("all", part), *part.groupby("demand_class")]:
            mean = g["actual"].mean()
            for tau in taus:
                rows.append(
                    {
                        "rows": subset,
                        "demand_class": cls,
                        "tau": tau,
                        "coverage": float((g["actual"] <= g[tau]).mean()),
                        "pinball_scaled": float(pinball(g["actual"], g[tau], tau).mean() / mean),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- replenishment


def run_lengths(mask: np.ndarray) -> np.ndarray:
    """For each True cell, the length of the run of Trues it belongs to (row-wise)."""
    out = np.zeros(mask.shape, dtype=int)
    for i, row in enumerate(mask):
        t = 0
        while t < len(row):
            if row[t]:
                end = t
                while end < len(row) and row[end]:
                    end += 1
                out[i, t:end] = end - t
                t = end
            else:
                t += 1
    return out


def imputed_demand(demand: pd.DataFrame, max_run: int | None = None) -> pd.DataFrame:
    """Sales with suspected stock-out days replaced by the item's recent uncensored rate.

    With ``max_run``, only runs up to that many days are filled. Longer runs are left at
    zero, as if the item was off the shelf on purpose (delisted or out of season).
    """
    cleaned = clean(demand, method="none").demand
    rate = cleaned.T.rolling(RATE_WINDOW, min_periods=7).mean().shift(1).ffill().T
    censored = (cleaned.isna() & demand.notna()).to_numpy()
    if max_run is not None:
        censored = censored & (run_lengths(censored) <= max_run)
    return demand.where(~censored, rate)


def policy_summary(tradeoff: pd.DataFrame, base: dict, fills=(0.95, 0.974)) -> pd.DataFrame:
    """Inventory each policy needs for a few fill rates, and its lowest total cost."""
    rows = []
    for policy, g in tradeoff.groupby("policy", sort=False):
        g = g.sort_values("fill_rate")
        best = g.loc[g["total_cost"].idxmin()]
        row = {"policy": policy}
        for f in fills:
            reach = g["fill_rate"].max() >= f
            value = np.interp(f, g["fill_rate"], g["avg_inventory_value"]) if reach else np.nan
            row[f"inventory_at_{f:.1%}_fill"] = value
        row |= {
            "min_total_cost": best["total_cost"],
            "fill_at_min_cost": best["fill_rate"],
            "inventory_at_min_cost": best["avg_inventory_value"],
        }
        rows.append(row)
    rows.append(
        {
            "policy": "Today's rule",
            **{f"inventory_at_{f:.1%}_fill": np.nan for f in fills},
            "min_total_cost": base["total_cost"],
            "fill_at_min_cost": base["fill_rate"],
            "inventory_at_min_cost": base["avg_inventory_value"],
        }
    )
    return pd.DataFrame(rows)


def quantile_levels(q: pd.DataFrame, tau: float, items: pd.Index, dates: pd.DatetimeIndex):
    """Order-up-to matrix S (items x dates) from one quantile; NaN on non-review days."""
    s = q.pivot_table(index="item_id", columns="origin", values=tau)
    return s.reindex(index=items, columns=dates).to_numpy()


def curves(lab: PolicyLab, families: dict[str, pd.DataFrame], taus=CURVE_TAUS) -> pd.DataFrame:
    rows = []
    for name, q in families.items():
        for tau in taus:
            levels = quantile_levels(q, tau, lab.items, lab.dates)
            rows.append({"policy": name, "setting": tau, **lab._score(levels)})
    for level in taus:
        rows.append(
            {"policy": "v1: LightGBM + normal safety stock", "setting": level}
            | lab.blanket("LightGBM", level)
        )
    return pd.DataFrame(rows)


def to_contract(q: pd.DataFrame, method: str, classes: pd.Series, store: str = STORE):
    """The contract columns that the inventory library reads (see ``contract.py``)."""
    out = pd.DataFrame(
        {
            "item_id": q["item_id"],
            "store_id": store,
            "origin": pd.to_datetime(q["origin"]).dt.date,
            "horizon_days": HORIZON,
            "mean": q["mean"],
            # normal-equivalent spread, for consumers that want a sigma
            "std": (q[0.90] - q[0.50]).clip(lower=0) / Z90,
        }
    )
    for tau in TAUS:
        out[f"q{round(tau * 100)}"] = q[tau]
    out["method"] = method
    out["demand_class"] = q["item_id"].map(classes).fillna("new")
    return out


def plot_quantiles(scores: pd.DataFrame, tradeoff: dict[str, pd.DataFrame], base: dict, path):
    import matplotlib.pyplot as plt

    ink, muted = "#1f2328", "#6e7781"
    palette = ["#2f6fbd", "#d4762c", "#2e9e6a", "#8a5cc2"]
    fig, grid = plt.subplots(2, 2, figsize=(12, 9))
    axes = grid.ravel()
    s = scores[(scores["rows"] == "uncensored") & (scores["demand_class"] == "all")]
    ax = axes[0]
    ax.plot([0.5, 1], [0.5, 1], color=muted, lw=1, ls="--")
    for color, (method, g) in zip(palette, s.groupby("method", sort=False), strict=False):
        ax.plot(g["tau"], g["coverage"], color=color, lw=2, marker="o", ms=5, label=method)
    ax.set(
        title="Coverage on stock-out-free windows",
        xlabel="target quantile τ",
        ylabel="share of outcomes ≤ q_τ",
    )
    ax.legend(frameon=False, fontsize=8)
    for ax, (title, curves_df) in zip(axes[1:], tradeoff.items(), strict=True):
        for color, (policy, g) in zip(
            palette, curves_df.groupby("policy", sort=False), strict=False
        ):
            g = g.sort_values("fill_rate")
            ax.plot(
                g["avg_inventory_value"] / 1000,
                g["fill_rate"] * 100,
                color=color,
                lw=2,
                marker="o",
                ms=3.5,
                label=policy,
            )
        b = base[title]
        ax.scatter(b["avg_inventory_value"] / 1000, b["fill_rate"] * 100, color=ink, s=50, zorder=3)
        ax.annotate(
            "today's rule",
            (b["avg_inventory_value"] / 1000, b["fill_rate"] * 100),
            xytext=(6, -12),
            textcoords="offset points",
            fontsize=8,
            color=ink,
        )
        ax.set(title=title, xlabel="average inventory ($K)", ylabel="fill rate (%)")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=muted)
        ax.grid(color="#d0d7de", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantile forecasts and the replenishment rerun.")
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--calendar", type=Path, default=CALENDAR_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("docs/figures"))
    parser.add_argument(
        "--contract",
        type=Path,
        default=None,
        help="also write CA_1 quantiles here (contract.py owns the shared file)",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.data, parse_dates=["date"])
    calendar = pd.read_csv(args.calendar, parse_dates=["date"], index_col="date")
    train, _ = split_holdout(df)
    classes = item_classes(train).set_index("item_id")["demand_class"]
    demand = to_matrix(df).astype(float)
    dates = pd.DatetimeIndex(demand.columns)
    flags = censored_days(demand)

    sets = {}
    for name in ("backtest", "holdout"):
        base = pd.read_csv(
            args.out_dir / f"forecasts_{name}.csv.gz", parse_dates=["origin", "date"]
        )
        ml = pd.read_csv(args.out_dir / f"forecasts_ml_{name}.csv.gz", parse_dates=["origin"])
        sets[name] = base.merge(ml[["item_id", "origin", "step", "LightGBMv2"]], how="left")
    fit_end = dates.get_loc(sets["backtest"]["origin"].min())
    for name, fc in sets.items():
        es = seasonal_es_cleaned(demand, sorted(fc["origin"].unique()), fit_end)
        sets[name] = fc.merge(es, on=["item_id", "origin", "step"], how="left")
    print("point forecasts ready", flush=True)

    # Method 1 on two point forecasts
    quantile_sets, outcomes = {}, None
    for label, model in (
        ("LightGBM v2 + error quantiles", "LightGBMv2"),
        ("Cleaned ES + error quantiles", "SeasonalES_clean"),
    ):
        bt = window_sums(sets["backtest"], model, flags)
        ho = window_sums(sets["holdout"], model, flags)
        item_q, class_q = error_quantiles(bt, classes)
        quantile_sets[label] = empirical_quantiles(ho, item_q, class_q, classes)
        outcomes = ho if outcomes is None else outcomes

    # Method 2
    origins = sorted(sets["holdout"]["origin"].unique())
    train_rows, fc_rows, _ = prepare(df, calendar, origins)
    models = fit_quantile_models(window_features(train_rows))
    lq = lgb_quantiles(models, window_features(fc_rows))
    lq = lq.merge(quantile_sets["LightGBM v2 + error quantiles"][["item_id", "origin", "mean"]])
    quantile_sets["LightGBM quantile regression"] = lq
    print("quantiles ready", flush=True)

    scores = pd.concat(
        [score_quantiles(q, outcomes, classes).assign(method=m) for m, q in quantile_sets.items()]
    )
    args.results.mkdir(exist_ok=True)
    scores.to_csv(args.results / "quantile_scores.csv", index=False, float_format="%.4f")

    # Replenishment rerun under two views of demand
    lab = PolicyLab(df, sets["backtest"], sets["holdout"])
    full = lab.full_matrix.astype(float)
    views = {
        "Recorded sales (v1)": ("sales", lab.demand.copy()),
        "Short stock-outs filled (runs up to 28 days)": (
            "short",
            imputed_demand(full, max_run=28).loc[:, lab.dates].to_numpy(),
        ),
        "All suspected stock-outs filled": (
            "all",
            imputed_demand(full).loc[:, lab.dates].to_numpy(),
        ),
    }
    tradeoff, base, summaries = {}, {}, []
    for view, (tag, matrix) in views.items():
        lab.demand = matrix
        base[view] = lab.baseline()
        tradeoff[view] = curves(lab, quantile_sets)
        summaries.append(policy_summary(tradeoff[view], base[view]).assign(demand_view=view))
        tradeoff[view].assign(demand_view=view).to_csv(
            args.results / f"quantile_tradeoff_{tag}.csv", index=False, float_format="%.4f"
        )
    summary = pd.concat(summaries, ignore_index=True)
    summary.to_csv(args.results / "quantile_policy_summary.csv", index=False, float_format="%.4f")
    plot_quantiles(scores, tradeoff, base, args.figures / "quantiles.png")

    # The method for the contract: lowest pinball loss on stock-out-free windows.
    # contract.py writes the shared file for all stores with that method.
    s = scores[(scores["rows"] == "uncensored") & (scores["demand_class"] == "all")]
    best = s.groupby("method")["pinball_scaled"].mean().idxmin()
    if args.contract is not None:
        args.contract.parent.mkdir(parents=True, exist_ok=True)
        to_contract(quantile_sets[best], best, classes).to_csv(
            args.contract, index=False, float_format="%.2f"
        )
    print(
        s.pivot_table(index="tau", columns="method", values=["coverage", "pinball_scaled"]).round(3)
    )
    print(summary.round(3).to_string(index=False))
    print("contract method:", best)


if __name__ == "__main__":
    main()
