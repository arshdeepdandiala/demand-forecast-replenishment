# Quantile forecasts and the replenishment rerun (v2, milestone M5)

`src/demand_replenishment/quantiles.py` forecasts the **distribution** of 10-day risk-horizon demand
$D^H_{io}$ (review 7 + lead time 3), writes the `forecasts/quantiles.csv.gz` contract that the `inventory-optimization` library
reads, and reruns the v1 replenishment simulation with order-up-to levels $S_{io} = q_\tau$. References:
DFBP ch. 3 and 6, IOMS ch. 4 and 9, DSSCF ch. 2.

## Two methods, three quantile sets

1. **Empirical error quantiles** (IOMS ch. 9: drop the normal assumption). Point forecast plus a quantile of the
   item's past 10-day errors, scaled by its mean window demand. 26 backtest windows can't pin down an item's own
   99th percentile, so each item's quantile is shrunk towards its demand class: $r_\tau = w\,r^{item}_\tau +
   (1-w)\,r^{class}_\tau$ with $w = n/(n+20)$. This method is applied to **LightGBM v2** and to **seasonal ES on
   cleaned history** (M4).
2. **LightGBM quantile regression.** One model per $\tau$ with the pinball loss, trained directly on 10-day sums,
   from origin-level features (trailing means, intermittency, price ratio, promotion, event and SNAP days in the
   window, month, demand class, seasonality cluster).

Errors are learned only from windows **without a suspected stock-out**, because sales there are not demand
(DFBP ch. 3).

## Are the quantiles right? Coverage and pinball loss

The hold-out year has 41,878 windows. Pinball loss is scaled by mean demand (lower is better), and coverage is
the share of outcomes at or below $q_\tau$ (ideal = $\tau$).

| | Coverage of q95 (all / stock-out-free) | Coverage of q99 | Pinball (all / stock-out-free) |
|---|---|---|---|
| LightGBM v2 + error quantiles | 92.9% / 91.2% | 97.0% / 96.3% | 0.078 / 0.059 |
| **Cleaned ES + error quantiles** | **95.3%** / **93.4%** | 98.3% / 97.6% | 0.099 / **0.058** |
| LightGBM quantile regression | 94.2% / 93.0% | **98.4% / 98.2%** | **0.075** / 0.058 |

All three are slightly over-confident at the top on stock-out-free windows. On those windows the cleaned ES
model is the best calibrated, and the three are tied on pinball loss. Against recorded sales, the cleaned model
loses on pinball because it keeps forecasting demand through stock-outs. Full table by demand class:
`results/quantile_scores.csv`.

## Do they lower cost? The replenishment rerun

**The catch.** The v1 simulator uses recorded sales as demand. On a stock-out day that demand is zero, which
rewards forecasts that under-forecast. M5 has no inventory data to settle it, so the rerun uses three views
of demand:

- **Recorded sales (v1):** the lower bound, and the view v1 was judged on.
- **Short stock-outs filled:** suspected stock-out runs of up to 28 days are filled with the item's recent
  rate. Longer runs stay at zero, as if the item was delisted or out of season. This is the central case.
- **All suspected stock-outs filled:** the upper bound.

![Quantile calibration and fill rate vs inventory](figures/quantiles.png)

Inventory needed for a fill rate, and the lowest total cost (holding + lost margin) each policy reaches:

| Policy | Recorded sales: inventory at 97.4% fill | Recorded sales: lowest cost | Short stock-outs filled: inventory at 97.4% | Short stock-outs filled: lowest cost | All filled: inventory at 95% | All filled: lowest cost |
|---|---|---|---|---|---|---|
| Today's rule (17 days of supply) | $46.0K (97.4%) | $23.9K | $43.4K (96.1%) | $31.4K | $34.7K (84.0%) | $122.4K |
| v1: LightGBM + normal safety stock | **$35.7K** | **$16.0K** | $38.2K | $18.6K | $35.7K | $34.7K |
| LightGBM v2 + error quantiles | $37.4K | $16.7K | $39.7K | $19.0K | $35.4K | $30.6K |
| LightGBM quantile regression | $38.0K | $16.9K | $38.6K | $17.4K | $38.6K | $40.4K |
| **Cleaned ES + error quantiles** | $38.5K | $16.4K | **$37.4K** | **$16.2K** | **$23.6K** | **$15.1K** |

Data: `results/quantile_policy_summary.csv` and `results/quantile_tradeoff_*.csv`.

What this says:

1. **In v1's own world, v1 stays best.** If recorded sales are the truth, the new quantile methods need
   5–8% more inventory than v1's normal safety stock. Better calibration does not pay there.
2. **Once stock-outs are real demand, only the cleaned model holds up.** Raw-sales models learned stock-outs as low
   demand. When even short stock-outs are filled, cleaned ES has the lowest cost ($16.2K vs $18.6K for v1, −13%).
   When all are filled, the raw-sales policies top out near 96% fill even at $\tau = 0.99$. Cleaned ES reaches
   95% with **34% less inventory** ($23.6K vs $35.7K) and costs less than half as much.
3. **Cleaned ES is the robust choice.** Its worst case is +3% cost (in the recorded-sales view). Every raw-sales
   policy has a worst case of +100% or more. When the truth is uncertain, pick the policy with the smallest regret.
4. **Against today's rule,** in the central view, cleaned ES cuts the total cost by about half ($31.4K → $16.2K)
   and raises the fill rate from 96.1% to 99.3%.

## The contract: `forecasts/quantiles.csv.gz`

The method with the lowest pinball loss on stock-out-free windows on CA_1 was **cleaned ES + error quantiles**.
`python -m demand_replenishment.contract` applies it to five series with the same 52 hold-out origins:
- CA_1 to CA_4 (FOODS_3);
- **CA**, the sum of the four stores, which stands in for the regional DC.

That gives about 41,900 rows per series, 209,492 in all. This method needs only each series' demand table, not the
slow v1 pipeline, so a series takes about 3 minutes. Rerun on CA_1, it reproduces the M5 quantiles exactly.

The columns follow the v2 plan:
- `item_id`, `store_id`, `origin`, `horizon_days`;
- `mean`, `std`, `q50` … `q99`;
- `method`, `demand_class`.

`std` is the normal-equivalent spread $(q_{90} - q_{50})/1.2816$, for a consumer that wants a sigma.

**A caveat the inventory library has to handle.** The CA total's mean forecast (95.7 units per 10 days per item)
is about 11% below the sum of the four stores' (107.0). Stock-outs are censored store by store, so each store's
forecast includes demand lost on its own empty shelves. The total rarely has a full zero run, so little of it
gets censored. The DC's view of demand is "what the stores ordered", which is closer to the total.

Reproduce with `python -m demand_replenishment.quantiles` (about 10 minutes, after the other stages).

## Tests

`tests/test_quantiles.py`:
- pinball loss on hand numbers, and its minimum sits at the true quantile;
- error quantiles ignore stock-out windows, scale with the item and never cross, and new items fall back to their class;
- run lengths are computed correctly, and imputation fills only short runs when asked;
- the policy summary interpolates and flags an unreachable fill rate;
- the contract has the right columns and sigma.
