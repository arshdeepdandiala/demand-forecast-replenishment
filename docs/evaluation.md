# Evaluation and forecast value added (v2, milestone M4)

`src/demand_replenishment/evaluation.py` scores every forecast in the engine on the same rows of the hold-out
year (CA_1 FOODS_3, 819 items, 52 weekly origins, 42,682 item-windows). Method references: Vandeput, *Data
Science for Supply Chain Forecasting* (DSSCF) ch. 2 and 27, and *Demand Forecasting Best Practices* (DFBP)
ch. 3, 6 and 8–10.

**Metrics.** Bias, MAE, RMSE, WAPE (MAE divided by mean demand) and RMSE% at daily level and on the
**risk-horizon sum** $D^H_{io} = \sum_{k=1}^{10} d_{i,o+k}$ (review period 7 + lead time 3, DFBP ch. 6).
Safety stock covers the error on $D^H$, so the 10-day numbers are the headline.
**Portfolio KPI** (DSSCF 27.1): WAPE in dollars, each item's error weighted by its price.
**Forecast value added** (DSSCF ch. 27): each pipeline step against the step before it and against seasonal
naive, in points of 10-day WAPE. Positive means the step helped.

**Two ways to score.** M1 flags suspected stock-outs: zero runs that a negative binomial fitted to the item's
recent sales makes very unlikely. In the hold-out year, 23% of item-days and **33% of the 10-day windows** contain
one. Sales there are not demand (DFBP ch. 3), so every model is scored twice: against all windows, and against
the windows with no suspected stock-out. The new step, **Seasonal ES on cleaned history**, is the M2 model fed
with stock-out days removed. The cleaning is redone at every origin with data up to that origin, so it never
uses hindsight (tested).

## Results

![Forecast value added](figures/fva.png)

| Step | All windows: WAPE | Bias | Stock-out-free windows: WAPE | Bias |
|---|---|---|---|---|
| Seasonal naive (benchmark) | 34.6% | −0.4% | 28.6% | −3.1% |
| 28-day moving average (current rule) | 33.4% | +4.2% | 25.3% | −1.8% |
| Seasonal ES, raw sales | 32.2% | +0.4% | 25.6% | −3.5% |
| Seasonal ES, cleaned history | 46.5% | +24.7% | 23.0% | **−0.2%** |
| LightGBM v1 | **28.7%** | −2.7% | 22.7% | −7.0% |
| LightGBM v2 | 28.9% | −1.9% | **22.5%** | −6.8% |
| *AutoETS (reference)* | 31.3% | +0.6% | 25.0% | −3.2% |
| *TSB (reference)* | 31.8% | +6.7% | 24.6% | +2.1% |

The dollar-weighted WAPE tells the same story within a point (29.5% for LightGBM v1 on all windows). The full
table, with MAE, RMSE and RMSE% at both levels, is in `results/evaluation.csv`. The chain is in
`results/fva.csv` and `results/fva_uncensored.csv`.

What the numbers say:

1. **Against sales, LightGBM adds the most value.** It is 5.8 points better than seasonal naive and 4.7 points
   better than the moving average the current rule uses. Exponential smoothing adds 1.2 points over the moving
   average. The M3 upgrades add nothing (−0.2 points).
2. **The cleaned model looks worst against sales and is the least biased against demand.** On a window with a
   stock-out, the cleaned model keeps forecasting what customers wanted, while the shelf sold zero. That shows up
   as +25% bias. On the windows with no stock-out, it is unbiased (−0.2%) and within half a point of LightGBM.
3. **Models trained on raw sales under-forecast demand.** On stock-out-free windows, LightGBM is 7% low. It has
   learned stock-out zeros as low demand. Planning to that forecast orders too little, which causes the next
   stock-out. This is DFBP ch. 3's self-fulfilling loop, and the reason the cleaning step exists.

**Caveats, stated plainly.**
- The stock-out-free subset is picked with hindsight. Dropping windows with zero runs keeps the higher-demand
  windows, which flatters forecasts that run high. The truth is somewhere between the two panels.
- M5 has no inventory data, so a "suspected stock-out" is a statistical judgement. 63% of flagged days sit in runs
  of four weeks or more, and some of those are probably delisted or seasonal items, not empty shelves.
- LightGBM was not retrained on cleaned targets, so its cleaned version is a next step, not a result.

**What this means for M5.** Neither panel alone decides which forecast to plan with. M5 builds quantiles from
both LightGBM v2 and the cleaned seasonal ES and reruns the replenishment simulation. That result, in dollars and
fill rate, makes the call.

Reproduce with `python -m demand_replenishment.evaluation` (about 1.5 minutes, after `pipeline`, `smoothing` and
`ml` have cached their forecasts).

## Tests

`tests/test_evaluation.py`: every metric on hand-computed numbers, including the dollar-weighted WAPE; risk-horizon
sums and the "any stock-out day" window flag; the FVA sign convention; the cleaned model holding its level through
a stock-out, where raw ES would decay; and no data after the origin reaching a forecast.
