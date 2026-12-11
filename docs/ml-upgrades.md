# LightGBM upgrades (v2, milestone M3)

`src/demand_replenishment/ml.py` adds the machine-learning upgrades from the v2 plan to v1's global
LightGBM model (Tweedie loss, 13 features), one at a time, so each one's value is measured on its own.
References are to Vandeput, *Data Science for Supply Chain Forecasting* (DSSCF).

| Step | What it adds | DSSCF |
|---|---|---|
| v1 | 400 trees, trailing sales levels, intermittency, price and price ratio, SNAP, event flag, weekday, month | ch. 14–16 |
| + early stopping | best tree count on the last 8 training weeks (a time split, never random), then refit on all 52 weeks | 21.3 |
| + drivers | **promotion flag** (price < 95% of the item's trailing 91-day median, known at the origin) and **event type** (sporting, cultural, national, religious) | ch. 20 |
| + categoricals | the item's **demand class** and **seasonality cluster** as native LightGBM categoricals | ch. 22, 23.1 |

**Seasonality clusters.** Each item's profile is 19 numbers: the mean demand on each weekday and in each
month, divided by its overall mean (two years before the first forecast origin). k-means (`scipy`) for
k = 2…10, with k at the elbow, the point farthest from the line joining the ends of the inertia curve.
The curve has no sharp elbow, so the rule picks k = 5 for the hold-out year (4 for the backtest).
**Deviation from the plan:** FOODS_3 has no sub-categories in M5, so the item-level categoricals are the
demand class and the cluster instead of sub-category codes.

## Results: hold-out year, CA_1 FOODS_3, 819 items, 52 weekly origins

| Model | Trees | 10-day WAPE | Daily WAPE | Bias |
|---|---|---|---|---|
| v1 | 400 | 28.7% | 59.9% | −2.7% |
| + early stopping | 180 | 28.8% | 60.2% | −2.1% |
| + drivers | 122 | 29.0% | 60.5% | −1.8% |
| + categoricals (v2) | 155 | 28.9% | 60.4% | −1.9% |

Re-running v1 and v2 with three more seeds gives 28.9–29.0% for v1 and 28.9% for v2. **None of the
upgrades changes accuracy beyond seed noise (about 0.15 points).**

![Elbow curve and feature importance](figures/ml_upgrades.png)

Why they don't help here:

1. **v1 already has the information.** Promotions are a price cut, and v1 already has the price and its ratio
   to the trailing mean. Only 1.5% of forecast days are promotion days. On those days all variants
   under-forecast by about 18–21%, and the flag only moves that from −20.8% to −17.6%.
2. **Recent sales carry the model.** 90% of the total gain comes from the trailing means (7, 28, 91 days and
   same weekday). Intermittency adds 4%, calendar and events 3%, price and promotion 3%, and the class and
   cluster codes 1%. The weekly pattern that the clusters describe is already in the same-weekday mean.
3. **Event days are hard for everyone.** They are 8% of days, and the event type did not lower their error.

What the upgrades do give:
- **Early stopping halves the model** (155–180 trees instead of 400) at the same accuracy, so training is faster.
  The v2 model is also more stable: the three re-runs span 0.03 points against 0.14 for v1.
- **Slightly lower bias** (−1.9% vs −2.7%). That matters for safety stock more than WAPE does.

**Decision.** v2 (early stopping, drivers and categoricals) is kept as the engine's LightGBM for M4 and M5,
because it is cheaper and more stable at the same accuracy. M4's forecast value added will report LightGBM
v1 and v2 side by side, so this "no accuracy gain" result stays visible.

Full table by demand class: `results/ml_ablation.csv`. Feature gain: `results/feature_importance.csv`.
Cluster sizes and inertia: `results/season_cluster_*.csv`. Reproduce with `python -m demand_replenishment.ml`
(about 12 minutes; it re-uses the item and origin keys cached by the v1 pipeline).

## Tests

`tests/test_ml.py`: the promotion flag turns on exactly when a price cut starts and only for that item,
event type codes, weekend items have weekday indices above 1 and land in a different cluster from flat items,
items without sales get their own cluster, the elbow rule finds k on a known curve and on three blobs,
and early stopping with categoricals trains and reports gain shares that sum to 1.
