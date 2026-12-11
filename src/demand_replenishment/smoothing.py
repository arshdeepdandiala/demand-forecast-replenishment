"""Exponential smoothing from scratch: simple, double (Holt), damped and triple additive.

Follows Vandeput, *Data Science for Supply Chain Forecasting*: ch. 3 (simple), 5 (double),
7 (damped trend), 9 and 11 (triple additive, here with a weekly season), and ch. 6 for the
parameter search. Everything is vectorised across items, so one call smooths the whole catalogue.

Missing days (NaN: not launched yet, or censored as a suspected stock-out) carry no
information: the model keeps its forecast and does not update on them.
"""

from __future__ import annotations

import argparse
import itertools
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from demand_replenishment.analysis import accuracy_table
from demand_replenishment.data import PROCESSED_PATH, item_classes, split_holdout, to_matrix
from demand_replenishment.forecast import FIT_WINDOW_DAYS, HORIZON
from demand_replenishment.pipeline import OUT_DIR

SEASON = 7  # weekly pattern in daily retail sales
INIT_DAYS = 28  # four weeks to initialise level and season, excluded from the fit error

# Parameter grids (DSSCF ch. 6 uses the same idea: try a grid, keep the lowest error).
ALPHAS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)
BETAS = (0.01, 0.05, 0.1, 0.2)
PHIS = (0.8, 0.9, 0.95, 0.98)
GAMMAS = (0.02, 0.05, 0.1, 0.2, 0.3)

MODELS = {
    # name: (uses trend, damped, seasonal)
    "SES": (False, False, False),
    "Holt": (True, False, False),
    "Damped": (True, True, False),
    "SeasonalES": (False, False, True),
    "HoltWinters": (True, True, True),
}


@dataclass(frozen=True)
class Params:
    alpha: np.ndarray
    beta: np.ndarray
    phi: np.ndarray
    gamma: np.ndarray


@dataclass
class State:
    level: np.ndarray
    trend: np.ndarray
    season: np.ndarray  # (n, SEASON), indexed by day-of-cycle
    t: int  # number of days consumed


def initial_state(d: np.ndarray, seasonal: bool, m: int = SEASON) -> State:
    """Level = mean of the first 4 weeks, trend 0, season = weekday means minus the level."""
    head = d[:, :INIT_DAYS]
    season = np.zeros((len(d), m))
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN head: item not launched yet
        level = np.nan_to_num(np.nanmean(head, axis=1)) if head.size else np.zeros(len(d))
        if seasonal:
            for j in range(m):
                season[:, j] = np.nan_to_num(np.nanmean(head[:, j::m], axis=1) - level)
    return State(level, np.zeros(len(d)), season, 0)


def run(
    d: np.ndarray, p: Params, model: str, state: State | None = None, m: int = SEASON
) -> tuple[np.ndarray, State]:
    """One-step-ahead forecasts for every day of ``d`` (n x T), and the final state.

    Additive damped Holt-Winters; the other models switch parts off:
        f_t   = a_{t-1} + phi * b_{t-1} + s_{t-m}
        a_t   = alpha (d_t - s_{t-m}) + (1 - alpha)(a_{t-1} + phi b_{t-1})
        b_t   = beta (a_t - a_{t-1}) + (1 - beta) phi b_{t-1}
        s_t   = gamma (d_t - a_t) + (1 - gamma) s_{t-m}
    """
    trend, damped, seasonal = MODELS[model]
    st = state or initial_state(d, seasonal, m)
    a, b, s = st.level.copy(), st.trend.copy(), st.season.copy()
    phi = p.phi if damped else np.ones_like(p.alpha)
    beta = p.beta if trend else np.zeros_like(p.alpha)
    gamma = p.gamma if seasonal else np.zeros_like(p.alpha)
    rows = np.arange(len(d))
    f = np.empty_like(d, dtype=float)
    for k in range(d.shape[1]):
        j = (st.t + k) % m
        fc = a + phi * b + s[:, j]
        f[:, k] = fc
        obs = d[:, k]
        seen = ~np.isnan(obs)
        x = np.where(seen, obs, fc)  # a missing day changes nothing
        a_new = p.alpha * (x - s[:, j]) + (1 - p.alpha) * (a + phi * b)
        b = np.where(seen, beta * (a_new - a) + (1 - beta) * phi * b, phi * b)
        if seasonal:
            s[rows, j] = np.where(seen, gamma * (x - a_new) + (1 - gamma) * s[:, j], s[:, j])
        a = np.where(seen, a_new, a + phi * b)
    return f, State(a, b, s, st.t + d.shape[1])


def forecast(state: State, p: Params, model: str, h: int, m: int = SEASON) -> np.ndarray:
    """h-step forecasts (n x h) from a state, never below zero."""
    trend, damped, seasonal = MODELS[model]
    phi = p.phi if damped else np.ones_like(p.alpha)
    steps = np.arange(1, h + 1)
    if trend:
        damp = np.cumsum(phi[:, None] ** steps[None, :], axis=1)
        out = state.level[:, None] + damp * state.trend[:, None]
    else:
        out = np.repeat(state.level[:, None], h, axis=1)
    if seasonal:
        out = out + state.season[:, (state.t + steps - 1) % m]
    return np.clip(out, 0, None)


def _grid(model: str) -> list[tuple[float, float, float, float]]:
    trend, damped, seasonal = MODELS[model]
    return list(
        itertools.product(
            ALPHAS,
            BETAS if trend else (0.0,),
            PHIS if damped else (1.0,),
            GAMMAS if seasonal else (0.0,),
        )
    )


def fit(d: np.ndarray, model: str, chunk: int = 40) -> tuple[Params, np.ndarray]:
    """Grid search per item on in-sample one-step MAE (after the 4-week warm-up).

    Each grid point for a chunk of items runs in one vectorised pass (rows = items x grid
    points). Returns the best parameters per item and that best MAE.
    """
    grid = np.array(_grid(model))
    g = len(grid)
    best_params, best_mae = [], []
    for lo in range(0, len(d), chunk):
        part = d[lo : lo + chunk]
        n = len(part)
        rep = np.repeat(part, g, axis=0)
        p = Params(*(np.tile(grid[:, k], n) for k in range(4)))
        f, _ = run(rep, p, model)
        err = np.abs(rep - f)[:, INIT_DAYS:]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mae = np.nanmean(err, axis=1).reshape(n, g)
        mae = np.where(np.isnan(mae), np.inf, mae)
        best = mae.argmin(axis=1)
        best_params.append(grid[best])
        best_mae.append(mae[np.arange(n), best])
    chosen = np.vstack(best_params)
    return Params(*(chosen[:, k] for k in range(4))), np.concatenate(best_mae)


def forecasts_at_origins(
    demand: pd.DataFrame,
    params: dict[str, Params],
    fit_start: int,
    origins: list[pd.Timestamp],
    h: int,
) -> pd.DataFrame:
    """Each model's h-day forecasts at every origin, with parameters fixed from ``fit``.

    The state is rolled forward day by day from ``fit_start`` to each origin (inclusive),
    so a forecast never uses data after its origin.
    """
    dates = pd.DatetimeIndex(demand.columns)
    values = demand.to_numpy(dtype=float)[:, fit_start:]
    pos = [dates.get_loc(o) - fit_start for o in origins]
    frames = []
    for model, p in params.items():
        state, done = None, 0
        for origin, end in zip(origins, pos, strict=True):
            _, state = run(values[:, done : end + 1], p, model, state)
            done = end + 1
            fc = forecast(state, p, model, h)
            for k in range(h):
                frames.append(
                    pd.DataFrame(
                        {
                            "item_id": demand.index,
                            "origin": origin,
                            "step": k + 1,
                            "model": model,
                            "forecast": fc[:, k],
                        }
                    )
                )
    long = pd.concat(frames, ignore_index=True)
    return long.pivot_table(
        index=["item_id", "origin", "step"], columns="model", values="forecast"
    ).reset_index()


def pick_best(backtest: pd.DataFrame, models: tuple[str, ...] = tuple(MODELS)) -> pd.Series:
    """Each item's ES model with the lowest absolute error summed over its 10-day windows.

    Choosing on the backtest and scoring on the hold-out year keeps the choice honest.
    """
    scored = backtest.dropna(subset=[*models, "actual"])
    window = scored.groupby(["item_id", "origin"])[[*models, "actual"]].sum()
    err = pd.DataFrame({m: (window[m] - window["actual"]).abs() for m in models})
    return err.groupby(level="item_id").sum().idxmin(axis=1).rename("es_model")


def add_es_best(fc: pd.DataFrame, choice: pd.Series) -> pd.DataFrame:
    out = fc.merge(choice, left_on="item_id", right_index=True, how="left")
    pick = out["es_model"].fillna("SES")
    out["ESBest"] = np.select([pick == m for m in MODELS], [out[m] for m in MODELS])
    return out.drop(columns="es_model")


def main() -> None:
    parser = argparse.ArgumentParser(description="Exponential smoothing from scratch vs AutoETS.")
    parser.add_argument("--data", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()

    df = pd.read_csv(args.data, parse_dates=["date"])
    train, _ = split_holdout(df)
    demand = to_matrix(df).astype(float)
    dates = pd.DatetimeIndex(demand.columns)
    cached = {
        name: pd.read_csv(args.out_dir / f"forecasts_{name}.csv.gz", parse_dates=["origin", "date"])
        for name in ("backtest", "holdout")
    }
    origins = {k: sorted(v["origin"].unique()) for k, v in cached.items()}

    # Fit on the two years that end the day before the first backtest origin: no leakage.
    fit_end = dates.get_loc(origins["backtest"][0])
    fit_start = max(0, fit_end - FIT_WINDOW_DAYS)
    window = demand.to_numpy()[:, fit_start:fit_end]
    params = {m: fit(window, m)[0] for m in MODELS}

    keys = ["item_id", "origin", "step"]
    merged = {}
    for name, fc in cached.items():
        es = forecasts_at_origins(demand, params, fit_start, origins[name], HORIZON)
        merged[name] = fc.merge(es, on=keys, how="left")
    choice = pick_best(merged["backtest"])
    for name in merged:
        merged[name] = add_es_best(merged[name], choice)
        cols = [*keys, "date", *MODELS, "ESBest"]
        merged[name][cols].to_csv(args.out_dir / f"forecasts_es_{name}.csv.gz", index=False)

    classes = item_classes(train)
    compare = ("MA28", "AutoETS", *MODELS, "ESBest", "LightGBM")
    table = accuracy_table(merged["holdout"], classes, train, compare)
    args.results.mkdir(exist_ok=True)
    table.to_csv(args.results / "smoothing_accuracy.csv", index=False, float_format="%.3f")
    choice.value_counts().rename("items").to_csv(args.results / "smoothing_model_choice.csv")
    print(table[table["demand_class"] == "all"].to_string(index=False))
    print(choice.value_counts().to_string())


if __name__ == "__main__":
    main()
