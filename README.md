# demand-forecast-replenishment

Forecast daily demand for retail items, turn the forecasts into safety stock and a reorder plan,
and show what that is worth against a simple current-practice policy.

> **Result:** on a year of held-out Walmart data, forecasting each item and sizing safety stock from its forecast error gives the same 97.4% availability with **27% less inventory** than a 17-days-of-supply rule. Alternatively, it lifts availability to 99.1% and cuts total cost by a third.

> **v2 in progress:** this repo is becoming the portfolio's forecasting engine: data cleaning, exponential smoothing from scratch, an upgraded ML model, forecast value added and quantile forecasts for the inventory library. See the [v2 plan](docs/forecasting-engine.md). Done so far: [data cleaning](docs/data-cleaning.md), [exponential smoothing from scratch](docs/exponential-smoothing.md), [LightGBM upgrades](docs/ml-upgrades.md), [evaluation and forecast value added](docs/evaluation.md), [quantile forecasts and the replenishment rerun](docs/quantiles.md). v1 results below are unchanged.

## 1. Business problem

A grocery store replenishes about 800 food items from its distribution centre once a week. Today each item's order brings stock up to "average sales until the next delivery arrives, plus one extra week as a buffer", the same rule for every item. Fast, steady sellers end up overstocked, while slow and lumpy items still run out, because one week of *average* sales says nothing about how *uncertain* an item's demand is.

**Question:** if we forecast each item properly and size safety stock from the forecast's own error, how much inventory can we free up at the same or better availability? And which service level is worth paying for on which item?

## 2. Mathematical formulation

Periodic-review, order-up-to policy, evaluated item by item on historical daily demand.

### Data

Public **M5** dataset (Walmart unit sales, Jan 2011 to Jun 2016). Slice: store **CA_1**, department **FOODS_3**, all items (about 820). This slice mixes fast movers with intermittent items, which is what a real store looks like. The last 364 days are held out for the policy simulation. Everything before is used for training and backtesting.

### Sets and indices

| Symbol | Meaning |
| --- | --- |
| $I$ | items, indexed by $i$ |
| $T$ | days in the simulation horizon, indexed by $t$ |
| $\mathcal{R} \subset T$ | review days (every Monday) |

### Parameters

| Symbol | Meaning | Unit |
| --- | --- | --- |
| $D_{it}$ | actual demand of item $i$ on day $t$ | units |
| $\hat{D}_{it}$ | forecast of $D_{it}$ made at the last review day | units |
| $R$ | review period, 7 | days |
| $L$ | replenishment lead time, 3 (assumed) | days |
| $p_i$ | selling price of item $i$ (from M5 `sell_prices`) | \$/unit |
| $v_i$ | unit cost, assumed $0.7\,p_i$ | \$/unit |
| $h_i$ | daily holding cost, $0.25\,v_i / 365$ | \$/unit/day |
| $g_i$ | lost margin per unit short, $p_i - v_i$ (used only for scoring) | \$/unit |
| $\sigma_i$ | standard deviation of item $i$'s forecast error over $R+L$ days, measured in the backtest | units |

### Decision variables

| Symbol | Meaning |
| --- | --- |
| $z_i \ge 0$ | safety factor of item $i$ (its cycle service level is $\Phi(z_i)$) |
| $SS_i$ | safety stock of item $i$ |
| $S_{it}$ | order-up-to level of item $i$ set on review day $t$ |
| $Q_{it}$ | order quantity placed on review day $t$ |

### Policy

On each review day $t \in \mathcal{R}$, raise the inventory position to $S_{it}$:

```math
\begin{aligned}
S_{it} &= \textstyle\sum_{u=t+1}^{t+R+L} \hat{D}_{iu} \;+\; SS_i, \qquad SS_i = z_i\,\sigma_i \\
Q_{it} &= \max\!\left(0,\; S_{it} - \mathit{IP}_{it}\right)
\end{aligned}
```

Here $\mathit{IP}_{it}$ is on-hand stock plus orders on the way. Demand that cannot be met from stock is lost, not backordered. That is realistic for a grocery shelf, and it is why the simulation is needed instead of a closed form.

### Choosing the service levels (the optimisation)

A blanket "95% for every item" target is easy to say, but it is not what the business cares about. The business wants a high **overall fill rate** for the least money tied up in stock. That is a resource-allocation problem across items:

```math
\begin{aligned}
\min_{z_i}\quad & \sum_{i \in I} v_i\, \sigma_i\, z_i && \text{(safety stock value)} \\
\text{s.t.}\quad & \sum_{i \in I} \sigma_i\, G(z_i) \;\le\; (1-\beta) \sum_{i \in I} \mu_i R && \text{(overall fill rate} \ge \beta) \\
& 0 \le z_i \le z_{\max}
\end{aligned}
```

$G(z) = \varphi(z) - z\,(1-\Phi(z))$ is the standard normal loss function, so $\sigma_i G(z_i)$ is the expected number of units item $i$ is short per review cycle, and $\mu_i R$ is its expected demand per cycle ($\mu_i$ is average daily demand in the backtest). $\beta$ is the fill-rate target, e.g. 98%, and $z_{\max} = 3$.

The objective is linear and $G$ is convex, so the problem is convex. Setting the derivative of the Lagrangian to zero gives a clean rule:

```math
1 - \Phi(z_i^{*}) = \frac{v_i}{\lambda}
```

Each item's stockout probability is proportional to its unit cost. Cheap items get very high service, and expensive items carry less buffer. The single multiplier $\lambda$ is found by bisection until the fill-rate constraint is met. This is solved in closed form per item, so no MILP solver is needed. Three policies are compared: the weeks-of-supply baseline, forecast-based safety stock at a blanket 95% cycle service level, and forecast-based safety stock with optimised $z_i^{*}$.

### Objective for scoring

Every policy is run through the same daily simulation on the 364 held-out days and scored on

```math
\text{Cost} = \sum_{i}\sum_{t} \left( h_i\,\mathit{OnHand}_{it} + g_i\,\mathit{Lost}_{it} \right),
\qquad
\text{Fill rate} = 1 - \frac{\sum_{i,t} \mathit{Lost}_{it}}{\sum_{i,t} D_{it}}
```

Average inventory value $\sum_i v_i\,\overline{\mathit{OnHand}}_i$ is also reported, because that is the number a finance team reads.

### Forecast models

| Model | Why it is here |
| --- | --- |
| Moving average, 28 days | what the current rule implicitly uses |
| Seasonal naive, weekly | the honest benchmark every model must beat |
| AutoETS | a strong classical model for smooth items |
| Croston / TSB | made for intermittent demand (many zero days) |
| LightGBM, one global model | learns calendar, price and SNAP effects across all items |

Items are classified as smooth, erratic, intermittent or lumpy with the Syntetos–Boylan scheme (ADI and CV²). Accuracy is reported per class with **WAPE**, **bias** and **MASE**, using a rolling-origin backtest on the training period: 26 weekly origins, each forecasting the next 10 days (the protection period $R+L$). The same windows give each item's $\sigma_i$.

### Baseline (current practice)

Weeks-of-supply rule: $S_{it} = (R + L)\,\bar{D}^{28}_{it} + 7\,\bar{D}^{28}_{it}$, where $\bar{D}^{28}_{it}$ is the item's average daily sales over the last 28 days. That is 17 days of average sales, a buffer a planner would recognise, not a straw man. It is simulated with the same review day, lead time and lost-sales logic.

### Modelling choices

- **Periodic review, order-up-to.** Store replenishment runs on a fixed weekly delivery schedule, so the decision is "how much on Monday", not "when". An $(R, S)$ policy matches that, and it has one parameter per item instead of two.
- **Safety stock from forecast error, not demand variability.** Using the standard deviation of demand would penalise items whose swings are predictable (weekends, promotions). Only the part the forecast misses needs buffering, so a better forecast directly means less safety stock. That link is the main story of this project.
- **Error over $R+L$ days, measured directly.** Errors are summed over each 10-day window in the backtest instead of scaling a daily $\sigma$ by $\sqrt{R+L}$, because daily retail errors are autocorrelated and the square-root rule understates risk.
- **Lost sales and simulation.** Classic safety-stock formulas assume backorders. The simulation measures what really happens on a shelf, and the gap between the target and the achieved service level is reported, not hidden.
- **Why not the newsvendor critical ratio per item?** With margin a fixed share of price, $g_i/(g_i + h_i R)$ comes out at about 98.9% for every item, because price cancels. Without real item margins it cannot tell items apart. The fill-rate-constrained allocation can, because it trades off unit cost against units short.
- **Assumed costs.** M5 has prices but no costs, so unit cost, holding rate and lead time are stated assumptions, and the sensitivity analysis varies them.

### Scope guard

Out of scope: multi-store or DC-level (multi-echelon) planning, which is repo 3; pack sizes and MOQs; shelf-capacity limits; and promotion planning.

## 3. Approach and solver choice

**Forecasting.** The statistical models (moving average, seasonal naive, TSB, AutoETS) come from Nixtla's `statsforecast`, which fits all 823 series in parallel. Each one is refitted at every weekly origin on the last two years of data. LightGBM is one *global* model across all items, trained with a Tweedie loss, which suits many zero days with occasional large sales. It is a *direct* model: the forecast step $k = 1..10$ is a feature, and every other feature (moving averages, same-weekday average, share of zero days, days since the last sale, price relative to its 13-week average, SNAP days, events, weekday) is computed from data up to the origin. So there is no recursion and no look-ahead. A unit test checks this by changing all future demand and confirming the features do not move. LightGBM is trained on 52 weeks of origins whose targets end before the first origin it forecasts.

**Backtest accuracy** (26 weekly origins, last half-year of training, 818 items):

| Model | WAPE daily | WAPE over 10 days | Bias | Median MASE |
| --- | ---: | ---: | ---: | ---: |
| MA28 (current rule) | 71.0% | 37.3% | +6.1% | 0.78 |
| Seasonal naive | 79.3% | 38.0% | +0.1% | 0.90 |
| TSB | 69.4% | 35.2% | +8.8% | 0.78 |
| AutoETS | 65.3% | 34.3% | +1.9% | 0.75 |
| **LightGBM** | **62.9%** | **31.1%** | −2.7% | **0.74** |

LightGBM is best in every demand class. Over the 10-day window that drives safety stock, its error is 17% lower than the moving average the current rule uses (31.1% vs 37.3%). Daily WAPE looks high because most items sell zero or one unit on a given day. The 10-day number is the one that matters for replenishment. TSB over-forecasts (+8.8% bias), which is the known cost of smoothing demand probability for slow items. The full table by class is in `results/forecast_accuracy.csv`.

## 4. Results

All policies are simulated day by day on the same hold-out year (2015-05-25 to 2016-05-22, 823 items) with the same Monday reviews, 3-day lead time, lost sales and costs. The first 28 days are warm-up and are not scored.

![Fill rate vs inventory](docs/figures/tradeoff.png)

**Inventory needed to match today's 97.4% fill rate:**

| Policy | Average inventory | vs today |
| --- | ---: | ---: |
| Today's rule: 17 days of 28-day average sales | $46.0K | |
| Same 28-day average, safety stock sized from forecast error | $38.0K | −17% |
| LightGBM forecast, one service level for all items | $35.5K | −23% |
| **LightGBM forecast, optimised service levels** | **$33.4K** | **−27%** |

The same availability needs **$12.6K (27%) less stock**. The steps show where the saving comes from:

1. **Sizing safety stock from forecast error ($8.0K).** This is the biggest win, even with the same simple forecast. Today's rule gives every item one week of buffer. Steady sellers do not need it, and erratic items need more.
2. **A better forecast ($2.5K).** Lower error means a smaller σ, which means less safety stock.
3. **Optimised service levels ($2.1K).** Cheap items get very high service and expensive items less, for the same overall fill rate.

**Headline policies:**

| Policy | Fill rate | Avg inventory | Total cost |
| --- | ---: | ---: | ---: |
| Today's rule | 97.4% | $46.0K | $23.9K |
| LightGBM + optimised levels (target 98%) | 97.5% | $34.0K | $23.3K |
| LightGBM + 95% service level for all | 97.9% | $38.3K | $18.7K |
| **Lowest total cost: LightGBM + 99.5% for all** | **99.1%** | $51.6K | **$15.9K (−34%)** |

There are two ways to use the gain. Finance can take the same service with a quarter less stock. Or, because a lost sale (30% margin) costs far more than holding a unit for a week, the store can spend about 12% more on stock to lift the fill rate from 97.4% to 99.1% and cut total cost by a third. Which one is right depends on the store's real margins and cash constraints. The model makes that trade-off explicit instead of hiding it in a rule of thumb.

![Forecast accuracy](docs/figures/forecast_accuracy.png)

## 5. Sensitivity and scenario analysis

**Cost assumptions.** Unit cost (60/70/80% of price) and holding rate (15/25/35% a year) were varied. Under all nine combinations, the cheapest LightGBM policy beats today's rule on total cost by **20% to 35%** (`results/cost_sensitivity.csv`). The saving shrinks when margins are thin and holding is expensive, as it should. In every case the cheapest setting is the highest service target tested, so the conclusion "today's buffer is too thin for slow, erratic items and too fat for steady ones" holds across the range.

**Formula vs reality.** The safety-stock maths assumes unmet demand is backordered. Under lost sales the achieved fill rate differs from the target:

| Target fill rate | 95.0% | 97.0% | 98.0% | 99.0% | 99.5% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Achieved in simulation | 95.8% | 96.9% | 97.5% | 98.2% | 98.6% |

Above about 97%, the formula is optimistic by up to a point. That is why every number above comes from simulation rather than the formula, and why a planner should calibrate the target, for example by asking for 98.5% to get 98%.

## 6. Limitations and next steps

- **Costs are assumed.** M5 has prices but no costs or lead times. With real margins, per-item lost-sale costs would let the newsvendor ratio set service levels directly.
- **Lost sales are only partly observed.** M5 records sales, not demand, so the "actuals" already contain Walmart's own stockouts, and true demand is slightly higher.
- **One store, one department, no pack sizes or shelf limits.** Case-pack rounding and shelf capacity would add integer constraints, which turns this into a MILP.
- **Normal approximation.** σ is from 26 windows per item. For very slow items an empirical or negative-binomial error distribution would size buffers better.
- **The optimisation's gain over one blanket level is modest here ($2.1K).** Most of the value comes from using forecast error at all. That is a useful finding in itself.
- **Next:** a multi-echelon version (store and DC together) is repo 3 of this portfolio.

## 7. How to run

```bash
git clone https://github.com/arshdeepdandiala/demand-forecast-replenishment
cd demand-forecast-replenishment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m demand_replenishment.data        # download M5 (~50 MB) and build the slice
python -m demand_replenishment.pipeline    # all forecasts, ~30 min (AutoETS is the slow part)
python -m demand_replenishment.analysis    # tables in results/, charts in docs/figures/ (~1 min)
```

`pytest` runs the tests on small hand-made data, with no download needed.
