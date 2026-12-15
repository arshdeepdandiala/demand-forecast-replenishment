# v2 plan: from forecast-and-replenish to a forecasting engine

**Status:** plan for review. No code changes yet.

> Plan written before the v2 build; kept as written. Repo numbers and the capstone mentioned here are from an earlier portfolio plan.

This repo becomes **core repo 1** of the portfolio: the demand forecasting engine whose
**risk-horizon quantile forecasts** feed the `inventory-optimization` library (core repo 2) and, through
it, risk-aware sourcing and the planning app. The v1 replenishment study stays as the worked
example of a consumer of the forecasts until `inventory-optimization` exists, then moves there.

Book references:
**DSSCF** = Vandeput, *Data Science for Supply Chain Forecasting* (2nd ed.).
**DFBP** = Vandeput, *Demand Forecasting Best Practices* (MEAP, ch. 1–10).
**IOMS** = Vandeput, *Inventory Optimization: Models and Simulations*.

## 1. What v1 already has, and what v2 adds

| Spec item | v1 today | v2 work | Read first |
| --- | --- | --- | --- |
| Moving average, seasonal naive | MA28, seasonal naive (statsforecast) | kept as **benchmarks** for FVA | DSSCF ch. 1 |
| Exponential smoothing family | AutoETS (statsforecast), TSB | **from scratch:** simple, double (Holt), damped, triple additive (weekly season), with parameter optimisation; checked against statsforecast | DSSCF ch. 3, 5, 6, 7, 9, 11 |
| ML with lags | global LightGBM, Tweedie loss, lag/rolling features | **early stopping** on a time-based validation set, feature importance | DSSCF ch. 14, 16, 21 |
| Demand drivers | price, price ratio, SNAP, events | **promotion flag** (price below the item's regular price), event types | DSSCF ch. 20 |
| Categorical features | none | item category/sub-category codes, LightGBM native categoricals | DSSCF ch. 22 |
| Seasonality clusters | none | **k-means** on each item's normalised weekday × month profile, used as a feature | DSSCF ch. 23 |
| Outliers | none | **winsorisation** and **error-based** detection, applied to training data only | DSSCF ch. 10 |
| Unconstrained demand | none (sales = demand) | **shortage censoring:** flag suspected stock-out runs and exclude them from training and scoring | DFBP ch. 3 |
| KPIs | WAPE, bias, MASE | add **MAE, RMSE**, value-weighted **portfolio KPI** | DSSCF ch. 2, 27.1; DFBP ch. 8–9 |
| Forecast value added | none | **FVA** of each step (cleaning, ES, ML) against naive benchmarks | DSSCF ch. 27; DFBP ch. 10 |
| Risk horizon | errors over 10 days (R + L) | made explicit, configurable R and L | DFBP ch. 6; IOMS ch. 4.3 |
| Output for inventory | mean + sigma per item | **quantile forecasts** of risk-horizon demand, as a documented file | IOMS ch. 4, 9 |

So about half of the spec is in place. The new work is data cleaning, exponential smoothing from scratch, ML upgrades, FVA and the quantile output.

## 2. Formulation

Notation: item $i$, day $t$, forecast origin $o$, review period $R = 7$, lead time $L = 3$, risk horizon $H = R + L$ days.

### 2.1 Unconstrained demand (shortage censoring), DFBP ch. 3

M5 has sales but no stock levels, so stock-outs must be inferred. A run of $k$ consecutive zero-sale days is flagged as a **suspected stock-out** when it is very unlikely under the item's recent selling rate $\lambda_i$ (trailing 28-day mean outside earlier flagged runs):

$$P(k \text{ zeros} \mid \text{Poisson}(\lambda_i)) = e^{-\lambda_i k} < 1\%$$

Flagged days get weight 0 when models are trained and are left out of every accuracy metric. Sales on those days measure availability, not demand. They are **censored, not imputed**: imputing would make the model learn from its own guesses.

### 2.2 Outliers, DSSCF ch. 10

- **Winsorisation (10.1):** cap each item's training demand at its 99th percentile over a trailing window.
- **Error-based (10.3):** flag a day when $|d_{it} - \hat d_{it}| > 3\,\sigma^e_i$ for the one-step error of a simple model, and cap it at that bound.

Both rules apply only to training data. Scoring always uses real sales (minus censored days).

### 2.3 Exponential smoothing from scratch, DSSCF ch. 3–11

Simple, double (Holt), damped trend and triple additive (season $m = 7$), for example damped:

$$\hat d_{t+h} = a_t + \textstyle\sum_{k=1}^{h}\phi^k b_t,\quad a_t = \alpha d_t + (1-\alpha)(a_{t-1} + \phi b_{t-1}),\quad b_t = \beta(a_t - a_{t-1}) + (1-\beta)\phi b_{t-1}$$

Parameters $(\alpha, \beta, \phi, \gamma)$ per item minimise in-sample one-step **MAE** (DSSCF ch. 6) over a grid. The model with the lowest validation MAE is picked per item. A test checks the implementation against statsforecast. **Done in M2:** see [exponential-smoothing.md](exponential-smoothing.md) (a seasonal ES within 0.9 points of AutoETS, and the per-item pick loses to one model for all).

### 2.4 Machine learning, DSSCF ch. 14–23

One global LightGBM model (v1), plus these additions:
- **Early stopping** on the last 8 weeks before each training cut-off (time-based, never random), DSSCF 21.3.
- **Promotion flag** $= 1$ if price $< 0.95 \times$ trailing-91-day median price, and **event type** (sporting, cultural, national, religious) from the M5 calendar, DSSCF ch. 20.
- **Categoricals:** M5 sub-category codes as native LightGBM categoricals, DSSCF ch. 22.
- **Seasonality cluster:** k-means ($k$ chosen by elbow plot) on each item's normalised weekday × month profile, DSSCF 23.1.
- Feature importance (gain), reported per feature group, DSSCF ch. 16.

**Done in M3:** see [ml-upgrades.md](ml-upgrades.md). No upgrade beats v1 beyond seed noise (28.9% vs 28.7–29.0% 10-day WAPE), but early stopping halves the model and lowers bias. FOODS_3 has no sub-categories, so the demand class and the seasonality cluster are the categoricals.

### 2.5 Evaluation, DSSCF ch. 2 and 27, DFBP ch. 6 and 8–10

- **Per model:** bias, MAE, RMSE, WAPE (MAE %), MASE, at daily level **and on risk-horizon sums** $D^H_{io} = \sum_{k=1}^{H} d_{i,o+k}$. Inventory feels the risk-horizon error, so that is the headline number.
- **Portfolio KPI:** errors weighted by item value (price × volume), DSSCF 27.1.
- **FVA:** each pipeline step against the naive benchmarks, in percentage points of risk-horizon MAE. Raw sales → MA28 → cleaned → ES → LightGBM. A step that does not add value is reported as such.

**Done in M4:** see [evaluation.md](evaluation.md). LightGBM adds 5.8 points over seasonal naive. Against sales, ES on cleaned history looks worst (+25% bias). On stock-out-free windows it is unbiased, while raw-sales LightGBM is 7% low.

### 2.6 Quantile forecasts: the contract with `inventory-optimization`

For each item and origin, quantiles of risk-horizon demand $q_\tau = \hat F^{-1}_{D^H_{io}}(\tau)$, with $\tau \in \{0.50, 0.80, 0.90, 0.95, 0.98, 0.99\}$. Two methods are compared:

1. **Empirical error quantiles:** point forecast plus the $\tau$-quantile of the item's past risk-horizon errors. Items with few windows are shrunk towards their demand class.
2. **LightGBM quantile objective:** one model per $\tau$, trained on risk-horizon sums.

They are judged by **pinball loss** and **coverage** (does $q_{0.95}$ cover 95% of outcomes?), by demand class. The output file `forecasts/quantiles.csv` has these columns:

| column | meaning |
| --- | --- |
| `item_id`, `store_id`, `origin` | key |
| `horizon_days` | $H$ |
| `mean`, `std` | point forecast and error sigma over $H$ |
| `q50` … `q99` | quantiles of $D^H$ |
| `method`, `demand_class` | provenance |

The inventory library reads only this file, so the two repos stay independent.

**Done in M5:** see [quantiles.md](quantiles.md). Cleaned ES + error quantiles won on pinball loss and fills the file. It is the robust replenishment choice: +3% cost if recorded sales are the truth, and −13% to −56% vs v1 once stock-outs count as demand. `contract.py` writes the file for CA_1–4 and the CA total.

## 3. Baselines

Seasonal naive and MA28 remain the benchmarks for accuracy and FVA. The replenishment comparison keeps v1's current-practice rule (17 days of supply) and its $ and service results. v2 reruns it with the new forecasts, so the business impact is again in dollars and fill rate.

## 4. Milestones (one PR each)

1. **Data quality:** shortage censoring, outlier rules, before/after charts and counts.
2. **Exponential smoothing from scratch:** four models, optimiser, tests against statsforecast.
3. **ML upgrades:** early stopping, promotion and event drivers, categoricals, k-means clusters, feature importance.
4. **Evaluation:** MAE/RMSE, portfolio KPI, risk-horizon metrics, FVA table and chart.
5. **Quantile output:** both methods, pinball loss and coverage, `quantiles.csv`, and the replenishment rerun.
6. **README v2 + release v2.0.0** and an updated career kit.

## 5. Scope guard

Out of scope, on purpose: neural networks (DSSCF ch. 25), judgmental forecasting (ch. 26), XGBoost next to LightGBM (same idea, so one is enough), hierarchical reconciliation (DFBP ch. 5 and 7), and multiplicative seasonality. Each can be a "next step" line.

## 6. Decisions for review

1. **Slice:** v1 uses store CA_1 (823 items). The capstone and the multi-echelon module use CA_1 to CA_4. Proposal: make the store a parameter, keep CA_1 as the headline, and run CA_1 to CA_4 once for `inventory-optimization`.
2. **Promotion proxy:** M5 has no promotion field. Is "price at least 5% below the trailing median" acceptable?
3. **Repo name:** keep `demand-forecast-replenishment` to preserve links and the v1.0.0 release; the README calls it the forecasting engine.
