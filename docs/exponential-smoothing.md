# Exponential smoothing from scratch (v2, milestone M2)

`src/demand_replenishment/smoothing.py` implements the exponential smoothing family by hand,
following Vandeput, *Data Science for Supply Chain Forecasting* (DSSCF):

| Model | Parts | DSSCF |
|---|---|---|
| `SES` | level | ch. 3 |
| `Holt` | level + trend | ch. 5 |
| `Damped` | level + damped trend | ch. 7 |
| `SeasonalES` | level + weekly season | ch. 9, 11 |
| `HoltWinters` | level + damped trend + weekly season (additive) | ch. 9, 11 |

All five are one recursion with parts switched off (additive damped Holt-Winters, season $m = 7$):

$$
\begin{aligned}
\hat d_{t+1} &= a_t + \phi b_t + s_{t+1-m} \\
a_t &= \alpha (d_t - s_{t-m}) + (1-\alpha)(a_{t-1} + \phi b_{t-1}) \\
b_t &= \beta (a_t - a_{t-1}) + (1-\beta)\,\phi\, b_{t-1} \\
s_t &= \gamma (d_t - a_t) + (1-\gamma)\, s_{t-m} \\
\hat d_{t+h} &= a_t + \textstyle\sum_{k=1}^{h} \phi^k b_t + s_{t+h-m}
\end{aligned}
$$

**Initialisation.** Level = mean of the first 28 days, trend = 0, season = weekday means minus the level.
**Missing days.** A day with no observation (item not launched yet, or a suspected stock-out once M1's
censoring is switched on) does not update the state: the model keeps its own forecast.
**Vectorised.** Each step updates all items at once, so the whole catalogue (819 items × 2 years) smooths
in well under a second per parameter set.

## Parameter search (DSSCF ch. 6)

Per item, a grid over $\alpha \in \{.02,.05,.1,.2,.3,.5\}$, $\beta \in \{.01,.05,.1,.2\}$,
$\phi \in \{.8,.9,.95,.98\}$, $\gamma \in \{.02,.05,.1,.2,.3\}$ (up to 480 points), keeping the lowest
in-sample one-step MAE after the 28-day warm-up. Every grid point runs in the same vectorised pass.

The plan said `scipy.optimize.minimize` after the grid. The grid alone was kept: the MAE surface is flat
near the optimum for these noisy daily series, so refining to the third decimal changes little and costs
an optimiser call per item.

**No leakage.** Parameters are fitted once on the 730 days before the first backtest origin. The state then
rolls forward day by day to each weekly origin, so a forecast only uses sales up to its origin (tested).

## Results: hold-out year, CA_1 FOODS_3, 819 items, 52 weekly origins

10-day WAPE is the window that drives safety stock (review 7 + lead time 3).

| Model | 10-day WAPE | Daily WAPE | Bias | Median MASE |
|---|---|---|---|---|
| MA28 (v1 baseline rule) | 33.4% | 66.5% | +4.2% | 0.78 |
| SES | 34.2% | 66.3% | +8.6% | 0.79 |
| Holt | 35.9% | 67.1% | +10.0% | 0.79 |
| Damped | 34.4% | 66.3% | +8.6% | 0.79 |
| **SeasonalES** | **32.2%** | 62.4% | **+0.4%** | 0.75 |
| HoltWinters | 32.2% | 62.4% | +0.5% | 0.75 |
| ES best per item | 32.5% | 63.3% | +2.6% | 0.75 |
| AutoETS (statsforecast) | 31.3% | 61.8% | +0.6% | 0.74 |
| LightGBM (v1) | 28.7% | 59.9% | −2.7% | 0.73 |

Full table by demand class: `results/smoothing_accuracy.csv`. Reproduce with
`python -m demand_replenishment.smoothing` (about 50 seconds, after the v1 pipeline has cached its forecasts).

What the numbers say:

1. **The weekly season is the whole game.** Without it, every model over-forecasts by 9–10%. The origins are
   Mondays, so each 10-day window covers Tuesday to Thursday twice and the weekend once. A flat forecast is
   22–24% too high on Tuesday to Thursday and 16–22% too low at the weekend, and the window is weighted to
   the slow days. Adding the season removes the bias (+0.4%).
2. **Trend does not help daily grocery sales.** Holt is the worst model, and the damped trend only gets
   close to SES. HoltWinters and SeasonalES tie.
3. **Picking the best model per item loses to one model for everyone** (32.5% vs 32.2%). With 26 backtest
   weeks of mostly 0–3 units a day, the per-item winner is partly noise. That is the usual over-fitting
   of model selection, and the reason M4 will report forecast value added per demand class, not per item.
4. **The hand-built model is within 0.9 points of AutoETS** in about 50 seconds for all 78 origins, versus
   roughly 25 minutes for AutoETS, which re-fits every item at every origin by maximum likelihood.
   LightGBM stays the most accurate model.

## Tests

`tests/test_smoothing.py`: SES against a hand calculation and against statsforecast, Holt exact on a
straight line, damped with $\phi = 1$ equal to Holt, damped forecasts flattening to $b\,\phi/(1-\phi)$,
Holt-Winters exact on a pure weekly pattern, missing days leaving the state alone, the optimiser choosing a
small $\alpha$ for noise and a large one for a level shift, and no future data leaking into a forecast.
