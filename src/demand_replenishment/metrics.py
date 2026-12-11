"""Forecast accuracy metrics.

* WAPE (weighted absolute percentage error) = sum|y - f| / sum y. Unlike MAPE it survives
  zero-demand days, which is most days for intermittent items.
* Bias = sum(f - y) / sum y. Positive means over-forecasting (excess stock), negative means
  under-forecasting (stockouts).
* MASE = mean|y - f| / mean|y_t - y_{t-7}| over the training history, so 1.0 means "as good
  as the weekly seasonal naive forecast in-sample".
"""

from __future__ import annotations

import numpy as np


def wape(actual: np.ndarray, forecast: np.ndarray) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    total = actual.sum()
    return float(np.abs(actual - forecast).sum() / total) if total > 0 else float("nan")


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    total = actual.sum()
    return float((forecast - actual).sum() / total) if total > 0 else float("nan")


def mase(actual: np.ndarray, forecast: np.ndarray, history: np.ndarray, season: int = 7) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    history = np.asarray(history, float)
    history = history[~np.isnan(history)]
    if len(history) <= season:
        return float("nan")
    scale = np.abs(history[season:] - history[:-season]).mean()
    return float(np.abs(actual - forecast).mean() / scale) if scale > 0 else float("nan")
