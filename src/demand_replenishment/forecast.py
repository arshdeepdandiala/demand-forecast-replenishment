"""Forecast models, run from many origins so the policy and the backtest see the same thing.

Every model answers one question: standing at the end of review day ``o`` with sales up to
and including ``o`` known, what is demand on each of the next ``h`` days? ``h = R + L = 10``
because that is the protection period an order has to cover.

Models:

* ``MA28``: average of the last 28 days, repeated (what the current rule uses)
* ``SeasonalNaive``: the same weekday last week
* ``TSB``: Teunter-Syntetos-Babai, made for intermittent demand
* ``AutoETS``: exponential smoothing with weekly seasonality, model chosen by AICc
* ``LightGBM``: one global gradient-boosted model across all items (``fit_lightgbm``)

The statistical models come from ``statsforecast``. LightGBM is a *direct* model: one
model predicts every step ``k = 1..h`` from features known at the origin, with ``k`` as a
feature, so there is no recursion and no leakage from the future.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

HORIZON = 10
STAT_MODELS = ("MA28", "SeasonalNaive", "TSB", "AutoETS")
# Fitting on the last two years keeps AutoETS fast; older history adds little.
FIT_WINDOW_DAYS = 730


def _stat_models(names: Iterable[str]):
    from statsforecast.models import TSB, AutoETS, SeasonalNaive, WindowAverage

    factory = {
        "MA28": lambda: WindowAverage(window_size=28, alias="MA28"),
        "SeasonalNaive": lambda: SeasonalNaive(season_length=7, alias="SeasonalNaive"),
        "TSB": lambda: TSB(alpha_d=0.1, alpha_p=0.1, alias="TSB"),
        "AutoETS": lambda: AutoETS(season_length=7, alias="AutoETS"),
    }
    return [factory[n]() for n in names]


def stat_forecasts(
    df: pd.DataFrame,
    origins: Iterable[pd.Timestamp],
    models: Iterable[str] = STAT_MODELS,
    h: int = HORIZON,
    fit_window: int = FIT_WINDOW_DAYS,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Forecast every item from every origin with the statistical models.

    Args:
        df: long table with ``item_id``, ``date``, ``demand``.
        origins: review days. Data up to and including each origin is used.

    Returns:
        Long table ``item_id, origin, step, date, <one column per model>``.
    """
    from statsforecast import StatsForecast

    models = list(models)
    base = df.rename(columns={"item_id": "unique_id", "date": "ds", "demand": "y"})[
        ["unique_id", "ds", "y"]
    ]
    out = []
    for origin in origins:
        origin = pd.Timestamp(origin)
        start = origin - pd.Timedelta(days=fit_window - 1)
        window = base[(base["ds"] <= origin) & (base["ds"] >= start)]
        # Items need two full weeks for the weekly models; younger items are skipped.
        counts = window.groupby("unique_id")["y"].transform("size")
        window = window[counts >= 14]
        sf = StatsForecast(models=_stat_models(models), freq="D", n_jobs=n_jobs)
        fc = sf.forecast(df=window, h=h)
        if "unique_id" not in fc.columns:
            fc = fc.reset_index()
        fc["origin"] = origin
        fc["step"] = (fc["ds"] - origin).dt.days
        out.append(fc)
    res = pd.concat(out, ignore_index=True).rename(columns={"unique_id": "item_id", "ds": "date"})
    res[models] = res[models].clip(lower=0)
    return res[["item_id", "origin", "step", "date", *models]]


# --------------------------------------------------------------------------- LightGBM

FEATURES = [
    "step",
    "ma7",
    "ma28",
    "ma91",
    "same_weekday_4w",
    "zero_share_28",
    "days_since_sale",
    "price",
    "price_ratio",
    "snap",
    "event",
    "weekday",
    "month",
]


def _trailing_mean(values: np.ndarray, cums: np.ndarray, end: int, window: int) -> np.ndarray:
    """Mean of columns (end-window, end] per row, ignoring NaN (pre-launch days)."""
    lo = max(end - window + 1, 0)
    total = cums[0][:, end + 1] - cums[0][:, lo]
    count = cums[1][:, end + 1] - cums[1][:, lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def build_features(
    demand: pd.DataFrame,
    price: pd.DataFrame,
    calendar: pd.DataFrame,
    origins: Iterable[pd.Timestamp],
    h: int = HORIZON,
) -> pd.DataFrame:
    """Feature rows for every (item, origin, step), all computed from data up to the origin.

    Args:
        demand: items x dates matrix, NaN before launch (``data.to_matrix``).
        price: items x dates matrix of selling prices, same shape.
        calendar: indexed by date with columns ``snap`` and ``event`` (event name or NaN).
            Must cover origin + h. Prices and calendar for future days are treated as
            known in advance (planned prices, published events).
    """
    dates = pd.DatetimeIndex(demand.columns)
    vals = demand.to_numpy(dtype=float)
    present = ~np.isnan(vals)
    zero = np.where(present, (vals == 0).astype(float), 0.0)
    filled = np.nan_to_num(vals)
    pad = np.zeros((vals.shape[0], 1))
    cums = (
        np.hstack([pad, np.cumsum(filled, axis=1)]),
        np.hstack([pad, np.cumsum(present, axis=1)]),
    )
    zero_cums = (np.hstack([pad, np.cumsum(zero, axis=1)]), cums[1])
    sold_idx = np.where(filled > 0, np.arange(vals.shape[1])[None, :], -1)
    last_sale = np.maximum.accumulate(sold_idx, axis=1)
    price_vals = price.reindex(index=demand.index, columns=dates).to_numpy(dtype=float)
    pcums = (
        np.hstack([pad, np.cumsum(np.nan_to_num(price_vals), axis=1)]),
        np.hstack([pad, np.cumsum(~np.isnan(price_vals), axis=1)]),
    )
    pos = {d: i for i, d in enumerate(dates)}

    frames = []
    for origin in origins:
        o = pos[pd.Timestamp(origin)]
        ma7 = _trailing_mean(filled, cums, o, 7)
        ma28 = _trailing_mean(filled, cums, o, 28)
        ma91 = _trailing_mean(filled, cums, o, 91)
        zero_share = _trailing_mean(zero, zero_cums, o, 28)
        since = np.where(last_sale[:, o] >= 0, o - last_sale[:, o], o + 1).astype(float)
        price_91 = _trailing_mean(price_vals, pcums, o, 91)
        alive = present[:, o]
        for k in range(1, h + 1):
            target = pd.Timestamp(dates[o]) + pd.Timedelta(days=k)
            # Same weekday as the target, over the last four weeks up to the origin.
            back = [o + k - 7 * j for j in range(1, 6) if 0 <= o + k - 7 * j <= o][:4]
            swd = np.nanmean(vals[:, back], axis=1) if back else np.full(len(vals), np.nan)
            t = o + k
            p = price_vals[:, t] if t < price_vals.shape[1] else price_vals[:, o]
            cal = calendar.loc[target]
            frames.append(
                pd.DataFrame(
                    {
                        "item_id": demand.index,
                        "origin": dates[o],
                        "step": k,
                        "date": target,
                        "ma7": ma7,
                        "ma28": ma28,
                        "ma91": ma91,
                        "same_weekday_4w": swd,
                        "zero_share_28": zero_share,
                        "days_since_sale": since,
                        "price": p,
                        "price_ratio": p / price_91,
                        "snap": int(cal["snap"]),
                        "event": int(pd.notna(cal["event"])),
                        "weekday": target.day_of_week,
                        "month": target.month,
                        "y": vals[:, t] if t < vals.shape[1] else np.nan,
                    }
                )[alive]
            )
    return pd.concat(frames, ignore_index=True)


def fit_lightgbm(train_rows: pd.DataFrame, seed: int = 42, n_estimators: int = 400):
    """Fit the global model with a Tweedie loss (suits many zeros plus a long right tail)."""
    import lightgbm as lgb

    rows = train_rows.dropna(subset=["y"])
    params = {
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
    data = lgb.Dataset(rows[FEATURES], label=rows["y"])
    return lgb.train(params, data, num_boost_round=n_estimators)


def predict_lightgbm(model, rows: pd.DataFrame) -> pd.DataFrame:
    """Add a ``LightGBM`` column to feature rows."""
    out = rows[["item_id", "origin", "step", "date"]].copy()
    out["LightGBM"] = np.clip(model.predict(rows[FEATURES]), 0, None)
    return out


def weekly_origins(start: pd.Timestamp, end: pd.Timestamp, weekday: int = 0) -> list[pd.Timestamp]:
    """Review days (default Mondays) between start and end inclusive."""
    days = pd.date_range(start, end, freq="D")
    return list(days[days.day_of_week == weekday])
