"""LightGBM v2: early stopping, promotion and event drivers, item categoricals, ablation.

Each upgrade follows Vandeput, *Data Science for Supply Chain Forecasting* (DSSCF):

* **Early stopping** on the last 8 weeks of training origins, split by time (ch. 21.3).
* **Demand drivers** (ch. 20): a promotion flag, price below 95% of the item's trailing 91-day
  median price, and the M5 event type (sporting, cultural, national, religious).
* **Categoricals** (ch. 22): the item's demand class and its seasonality cluster, passed to
  LightGBM as native categorical features. FOODS_3 has no sub-categories in M5, so these two
  item-level codes take the place the plan gave to sub-category codes.
* **Seasonality clusters** (ch. 23.1): k-means on each item's weekday and month profile,
  with k picked at the elbow of the inertia curve.
* **Feature importance** (ch. 16): total gain per feature group.

The ablation adds one upgrade at a time, so each one's value is measured on its own:
``python -m demand_replenishment.ml``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.vq import kmeans2

from demand_replenishment.analysis import accuracy_table
from demand_replenishment.data import (
    CALENDAR_PATH,
    PROCESSED_PATH,
    item_classes,
    split_holdout,
    to_matrix,
)
from demand_replenishment.forecast import FEATURES, build_features
from demand_replenishment.pipeline import OUT_DIR, lgb_train_origins

PROMO_RATIO = 0.95
PROMO_WINDOW = 91
EVENT_TYPES = ("Sporting", "Cultural", "National", "Religious")
DEMAND_CLASSES = ("smooth", "erratic", "intermittent", "lumpy")
PROFILE_DAYS = 730  # two years of history for the seasonal profile
VALID_WEEKS = 8
MAX_ROUNDS = 2000
V1_ROUNDS = 400
K_RANGE = range(2, 11)

DRIVERS = ["promo", "event_type"]
ITEM_CODES = ["demand_class", "season_cluster"]
CATEGORICAL = ["event_type", *ITEM_CODES]

GROUPS = {
    "recent sales level": ["ma7", "ma28", "ma91", "same_weekday_4w"],
    "intermittency": ["zero_share_28", "days_since_sale"],
    "price and promotion": ["price", "price_ratio", "promo"],
    "calendar and events": ["step", "weekday", "month", "snap", "event", "event_type"],
    "item class and cluster": ITEM_CODES,
}

# name: (features, early stopping)
VARIANTS = {
    "v1": (FEATURES, False),
    "+early stopping": (FEATURES, True),
    "+drivers": ([*FEATURES, *DRIVERS], True),
    "+categoricals": ([*FEATURES, *DRIVERS, *ITEM_CODES], True),
}


# --------------------------------------------------------------------------- drivers


def promo_reference(price: pd.DataFrame) -> pd.DataFrame:
    """Trailing 91-day median price per item and date (items x dates)."""
    return price.T.rolling(PROMO_WINDOW, min_periods=28).median().T


def add_drivers(
    rows: pd.DataFrame, reference: pd.DataFrame, calendar: pd.DataFrame
) -> pd.DataFrame:
    """Promotion flag and event type for feature rows from ``forecast.build_features``.

    The reference price is the median up to the origin, so a future promotion is judged
    against prices the planner already knew. Planned prices and published events are
    treated as known in advance, as in v1.
    """
    out = rows.copy()
    ref = reference.stack().rename("ref_price")
    ref.index.names = ["item_id", "origin"]
    out = out.join(ref, on=["item_id", "origin"])
    out["promo"] = (out["price"] < PROMO_RATIO * out["ref_price"]).astype(int)
    codes = {name: k + 1 for k, name in enumerate(EVENT_TYPES)}
    event_type = calendar["event_type"] if "event_type" in calendar else pd.Series(dtype=object)
    out["event_type"] = out["date"].map(event_type).map(codes).fillna(0).astype(int)
    return out.drop(columns="ref_price")


# --------------------------------------------------------------------------- clusters


def seasonal_profiles(demand: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Weekday (7) and month (12) indices per item: mean demand on that day / overall mean.

    Uses the two years before ``cutoff``. Items without sales in that window get NaN.
    """
    dates = pd.DatetimeIndex(demand.columns)
    keep = (dates < cutoff) & (dates >= cutoff - pd.Timedelta(days=PROFILE_DAYS))
    window = demand.loc[:, keep]
    days = dates[keep]
    overall = window.mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        wd = window.T.groupby(days.day_of_week).mean().T.div(overall, axis=0)
        mo = window.T.groupby(days.month).mean().T.div(overall, axis=0)
    wd.columns = [f"wd{k}" for k in wd.columns]
    mo.columns = [f"m{k}" for k in mo.columns]
    prof = pd.concat([wd, mo], axis=1)
    return prof.where(overall > 0)


def elbow(profiles: pd.DataFrame, ks: Iterable[int] = K_RANGE, seed: int = 0) -> pd.Series:
    """k-means inertia (within-cluster sum of squares) for each k."""
    x = profiles.dropna().to_numpy()
    out = {}
    for k in ks:
        centres, labels = kmeans2(x, k, minit="++", seed=seed)
        out[k] = float(((x - centres[labels]) ** 2).sum())
    return pd.Series(out, name="inertia")


def pick_k(inertia: pd.Series) -> int:
    """The elbow: the point farthest from the straight line joining the curve's ends."""
    k = inertia.index.to_numpy(float)
    y = inertia.to_numpy(float)
    kn = (k - k[0]) / (k[-1] - k[0])
    yn = (y - y[-1]) / (y[0] - y[-1])
    distance = np.abs(yn - (1 - kn))  # line from (0, 1) to (1, 0)
    return int(k[distance.argmax()])


def season_clusters(profiles: pd.DataFrame, k: int, seed: int = 0) -> pd.Series:
    """Cluster label per item; items with no profile get their own label ``k``."""
    known = profiles.dropna()
    _, labels = kmeans2(known.to_numpy(), k, minit="++", seed=seed)
    # Order clusters by size so the labels are stable and readable (0 = largest).
    order = pd.Series(labels).value_counts().index
    relabel = {old: new for new, old in enumerate(order)}
    out = pd.Series(k, index=profiles.index, name="season_cluster")
    out[known.index] = [relabel[label] for label in labels]
    return out


def item_codes(classes: pd.DataFrame, clusters: pd.Series) -> pd.DataFrame:
    """Integer codes for the two item-level categoricals."""
    codes = classes.set_index("item_id")["demand_class"].map(
        {c: k for k, c in enumerate(DEMAND_CLASSES)}
    )
    return pd.DataFrame({"demand_class": codes, "season_cluster": clusters}).fillna(-1).astype(int)


# --------------------------------------------------------------------------- model


def _params(seed: int) -> dict:
    return {
        "objective": "tweedie",
        "tweedie_variance_power": 1.2,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 50,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "feature_fraction": 0.8,
        "seed": seed,
        "verbose": -1,
    }


def fit(
    rows: pd.DataFrame,
    features: list[str],
    early_stopping: bool,
    valid_weeks: int = VALID_WEEKS,
    seed: int = 42,
):
    """Train the global Tweedie model; returns (booster, number of rounds).

    With early stopping, the last ``valid_weeks`` origins are held out (a time split, never
    random), the best round count is found on them, and the model is refitted on all rows
    with that many rounds.
    """
    import lightgbm as lgb

    rows = rows.dropna(subset=["y"])
    cats = [c for c in CATEGORICAL if c in features]
    params = _params(seed)

    def dataset(part: pd.DataFrame, reference=None):
        return lgb.Dataset(
            part[features], label=part["y"], categorical_feature=cats, reference=reference
        )

    rounds = V1_ROUNDS
    if early_stopping:
        origins = np.sort(rows["origin"].unique())
        valid = rows["origin"] >= origins[-valid_weeks]
        train_set = dataset(rows[~valid])
        booster = lgb.train(
            params,
            train_set,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[dataset(rows[valid], train_set)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        rounds = booster.best_iteration
    return lgb.train(params, dataset(rows), num_boost_round=rounds), rounds


def predict(booster, rows: pd.DataFrame, features: list[str], name: str) -> pd.Series:
    return pd.Series(np.clip(booster.predict(rows[features]), 0, None), index=rows.index, name=name)


def importance_by_group(booster, features: list[str]) -> pd.Series:
    """Share of total gain per feature group."""
    gain = pd.Series(booster.feature_importance("gain"), index=features)
    owner = {f: g for g, members in GROUPS.items() for f in members}
    by_group = gain.groupby(gain.index.map(owner)).sum()
    return (by_group / by_group.sum()).sort_values(ascending=False).rename("gain_share")


# --------------------------------------------------------------------------- experiment


def prepare(
    df: pd.DataFrame, calendar: pd.DataFrame, origins: list[pd.Timestamp]
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Training and forecast feature rows with every v2 column, plus what was learned.

    Item classes and clusters use only data before the first forecast origin.
    """
    demand = to_matrix(df)
    price = to_matrix(df, "sell_price")
    cutoff = pd.Timestamp(origins[0])
    history = df[df["date"] <= cutoff]
    profiles = seasonal_profiles(demand, cutoff + pd.Timedelta(days=1))
    inertia = elbow(profiles)
    k = pick_k(inertia)
    codes = item_codes(item_classes(history), season_clusters(profiles, k))
    reference = promo_reference(price)

    def rows_for(origin_list):
        rows = build_features(demand, price, calendar, origin_list)
        rows = add_drivers(rows, reference, calendar)
        return rows.join(codes, on="item_id")

    train_rows = rows_for(lgb_train_origins(cutoff))
    fc_rows = rows_for(origins)
    return train_rows, fc_rows, {"inertia": inertia, "k": k, "codes": codes}


def run_variants(train_rows: pd.DataFrame, fc_rows: pd.DataFrame, variants: dict = VARIANTS):
    """Fit each variant and forecast; returns forecasts, rounds used and the last booster."""
    out = fc_rows[["item_id", "origin", "step", "date"]].copy()
    rounds, booster = {}, None
    for name, (features, stop) in variants.items():
        booster, rounds[name] = fit(train_rows, features, stop)
        out[name] = predict(booster, fc_rows, features, name)
    return out, rounds, booster


def plot_ml(inertia: pd.Series, k: int, importance: pd.Series, path: Path) -> None:
    import matplotlib.pyplot as plt

    ink, muted, accent = "#1f2328", "#6e7781", "#2f6fbd"
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.3]})
    a.plot(inertia.index, inertia.values, color=accent, lw=2, marker="o", ms=5)
    a.scatter([k], [inertia[k]], s=110, facecolors="none", edgecolors=ink, lw=1.5, zorder=3)
    a.annotate(f"elbow: k = {k}", (k, inertia[k]), xytext=(12, 12), textcoords="offset points")
    a.set(title="Seasonality clusters: k-means inertia", xlabel="k", ylabel="inertia")
    imp = importance.sort_values()
    b.barh(imp.index, imp.values * 100, color=accent, height=0.6)
    for y, v in enumerate(imp.values):
        b.text(v * 100 + 0.8, y, f"{v:.0%}", va="center", color=ink, fontsize=9)
    b.set(title="LightGBM v2: share of total gain", xlabel="% of gain")
    b.set_xlim(0, imp.max() * 100 * 1.18)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=muted)
        ax.grid(axis="x" if ax is b else "y", color="#d0d7de", lw=0.6)
        ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="LightGBM v2 upgrades, one at a time.")
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--calendar", type=Path, default=CALENDAR_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    df = pd.read_csv(args.data, parse_dates=["date"])
    calendar = pd.read_csv(args.calendar, parse_dates=["date"], index_col="date")
    train, _ = split_holdout(df)
    keys = ["item_id", "origin", "step"]
    args.results.mkdir(exist_ok=True)

    for name in ("backtest", "holdout"):
        cached = pd.read_csv(args.out_dir / f"forecasts_{name}.csv.gz", parse_dates=["origin"])
        origins = sorted(cached["origin"].unique())
        train_rows, fc_rows, learned = prepare(df, calendar, origins)
        # The ablation runs on the hold-out year; the backtest only needs the final model.
        variants = VARIANTS if name == "holdout" else {"+categoricals": VARIANTS["+categoricals"]}
        fc, rounds, booster = run_variants(train_rows, fc_rows, variants)
        fc = fc.rename(columns={"+categoricals": "LightGBMv2"})
        fc.to_csv(args.out_dir / f"forecasts_ml_{name}.csv.gz", index=False)
        print(name, "rounds:", rounds, "k:", learned["k"], flush=True)
        if name != "holdout":
            continue

        merged = cached[[*keys, "actual"]].merge(fc, on=keys, how="left")
        models = tuple(c if c != "+categoricals" else "LightGBMv2" for c in variants)
        table = accuracy_table(merged, item_classes(train), train, models)
        table.insert(
            1,
            "rounds",
            table["model"].map(
                {("LightGBMv2" if k == "+categoricals" else k): v for k, v in rounds.items()}
            ),
        )
        table.to_csv(args.results / "ml_ablation.csv", index=False, float_format="%.3f")
        features = VARIANTS["+categoricals"][0]
        importance = importance_by_group(booster, features)
        importance.to_csv(args.results / "feature_importance.csv", float_format="%.3f")
        learned["inertia"].to_csv(args.results / "season_cluster_elbow.csv", index_label="k")
        counts = learned["codes"]["season_cluster"].value_counts().sort_index()
        counts.rename("items").to_csv(args.results / "season_cluster_sizes.csv")
        plot_ml(learned["inertia"], learned["k"], importance, args.figures / "ml_upgrades.png")
        print(table[table["demand_class"] == "all"].to_string(index=False))
        print(importance.to_string())


if __name__ == "__main__":
    main()
