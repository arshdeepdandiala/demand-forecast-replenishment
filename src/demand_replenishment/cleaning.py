"""Demand cleaning: shortage censoring and outlier rules (DFBP ch. 3, DSSCF ch. 10).

Sales are not demand. When a shelf is empty, sales drop to zero while customers still want the
item. M5 has no stock data, so stock-outs are inferred from zero-sale runs that are too long to
be bad luck under the item's own recent demand distribution. Those days are *censored* (left
out of training and scoring), not imputed.

Outlier rules only change the training data; scoring always uses real sales.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

STOCKOUT_P = 0.01  # flag a zero run that a fitted negative binomial gives under 1%
RATE_WINDOW = 56  # days of uncensored history used to fit the demand distribution
MIN_HISTORY = 14  # uncensored days needed before a run can be judged
WINSOR_Q = 0.99
ERROR_K = 3.0


def zero_runs(series: np.ndarray) -> list[tuple[int, int]]:
    """(start, length) of every run of exact zeros; NaN (not yet launched) breaks runs."""
    zero = series == 0
    runs, start = [], None
    for t, z in enumerate(zero):
        if z and start is None:
            start = t
        elif not z and start is not None:
            runs.append((start, t - start))
            start = None
    if start is not None:
        runs.append((start, len(series) - start))
    return runs


def zero_probability(past: np.ndarray) -> float:
    """Chance of a zero-sale day, from a negative binomial fitted to recent demand.

    Sales are overdispersed (variance above the mean), so a Poisson rate would call ordinary
    quiet days stock-outs. The method-of-moments fit uses r = mean^2 / (var - mean), and falls
    back to Poisson when the variance does not exceed the mean.
    """
    mean, var = float(past.mean()), float(past.var())
    if mean <= 0:
        return 1.0
    if var <= mean:
        return float(np.exp(-mean))
    r = mean**2 / (var - mean)
    return float((r / (r + mean)) ** r)


def suspected_stockouts(
    series: np.ndarray,
    p_threshold: float = STOCKOUT_P,
    window: int = RATE_WINDOW,
    min_history: int = MIN_HISTORY,
) -> np.ndarray:
    """Boolean mask of days inside zero runs that are unlikely to be chance.

    For a run of k zero days, a negative binomial is fitted to the last ``window`` uncensored
    days before it, and the run is flagged when P(zero)^k < p_threshold. Runs are judged in time
    order, so an earlier flagged run does not drag down the rate used for a later one.
    """
    series = np.asarray(series, dtype=float)
    censored = np.zeros(len(series), dtype=bool)
    for start, length in zero_runs(series):
        past = series[:start][~censored[:start] & ~np.isnan(series[:start])]
        if len(past) < min_history:
            continue
        if zero_probability(past[-window:]) ** length < p_threshold:
            censored[start : start + length] = True
    return censored


def winsorize(train: np.ndarray, q: float = WINSOR_Q) -> np.ndarray:
    """Cap each item's demand at its own q-quantile (rows = items, NaN ignored), DSSCF 10.1."""
    cap = np.nanquantile(train, q, axis=1, keepdims=True)
    return np.where(np.isnan(train), train, np.minimum(train, cap))


def error_outliers(train: np.ndarray, k: float = ERROR_K, window: int = 7) -> np.ndarray:
    """Clip days whose error against a trailing mean exceeds k error-sigmas, DSSCF 10.3.

    The reference forecast is the mean of the previous ``window`` days; sigma is the item's
    standard deviation of those one-step errors. Values are clipped into
    [forecast - k sigma, forecast + k sigma] and never below zero.
    """
    df = pd.DataFrame(train)
    forecast = df.T.rolling(window, min_periods=1).mean().shift(1).T.to_numpy()
    error = train - forecast
    sigma = np.nanstd(error, axis=1, keepdims=True)
    lower = np.maximum(forecast - k * sigma, 0.0)
    upper = forecast + k * sigma
    clipped = np.clip(train, lower, upper)
    return np.where(np.isnan(forecast) | np.isnan(train), train, clipped)


@dataclass
class Cleaned:
    demand: pd.DataFrame  # training demand after outlier rules, NaN on censored days
    censored: pd.DataFrame  # True where a stock-out is suspected
    capped: pd.DataFrame  # True where an outlier rule changed the value


def clean(train: pd.DataFrame, method: str = "winsor") -> Cleaned:
    """Censor suspected stock-outs, then apply one outlier rule ("winsor", "error" or "none")."""
    values = train.to_numpy(dtype=float)
    censored = np.vstack([suspected_stockouts(row) for row in values])
    masked = np.where(censored, np.nan, values)
    if method == "winsor":
        fixed = winsorize(masked)
    elif method == "error":
        fixed = error_outliers(masked)
    elif method == "none":
        fixed = masked
    else:
        raise ValueError(f"unknown outlier method {method!r}")
    capped = ~np.isnan(masked) & (fixed != masked)
    frame = lambda a: pd.DataFrame(a, index=train.index, columns=train.columns)  # noqa: E731
    return Cleaned(frame(fixed), frame(censored), frame(capped))


def summary(train: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    """Censoring and outlier counts by demand class, and how much sales understate demand."""
    rows = []
    cleaned = {m: clean(train, m) for m in ("winsor", "error")}
    alive = train.notna()
    censored = cleaned["winsor"].censored
    label = classes.set_index("item_id")["demand_class"].reindex(train.index)
    groups = [("all", train.index)] + [(c, label.index[label == c]) for c in sorted(label.unique())]
    for name, items in groups:
        days = alive.loc[items].to_numpy().sum()
        sales = train.loc[items].to_numpy(dtype=float)
        cen = censored.loc[items].to_numpy()
        rows.append(
            {
                "demand_class": name,
                "items": len(items),
                "censored_share": cen.sum() / days,
                "censored_in_runs_28d_plus": _long_run_share(sales, cen),
                "winsor_capped_share": cleaned["winsor"].capped.loc[items].to_numpy().sum() / days,
                "error_capped_share": cleaned["error"].capped.loc[items].to_numpy().sum() / days,
                "sales_per_day": np.nanmean(sales),
                "demand_per_open_day": np.nanmean(np.where(cen, np.nan, sales)),
            }
        )
    return pd.DataFrame(rows)


def _long_run_share(sales: np.ndarray, censored: np.ndarray, days: int = 28) -> float:
    long_days = 0
    for row, cen in zip(sales, censored, strict=True):
        for start, length in zero_runs(row):
            if cen[start] and length >= days:
                long_days += length
    return long_days / max(censored.sum(), 1)


def main() -> None:
    from pathlib import Path

    from demand_replenishment.data import PROCESSED_PATH, item_classes, split_holdout, to_matrix
    from demand_replenishment.plots import plot_cleaning_example

    df = pd.read_csv(PROCESSED_PATH, parse_dates=["date"])
    train, _ = split_holdout(df)
    matrix = to_matrix(train)
    table = summary(matrix, item_classes(train))
    Path("results").mkdir(exist_ok=True)
    table.to_csv("results/cleaning_summary.csv", index=False)
    print(table.round(3).to_string(index=False))
    plot_cleaning_example(matrix, clean(matrix), Path("docs/figures/cleaning_example.png"))


if __name__ == "__main__":
    main()
