# demand-forecast-replenishment

Forecast daily demand for retail items, turn the forecasts into safety stock and a reorder plan,
and show what that is worth against a simple current-practice policy.

> Status: formulation under review. Data, models and analysis come next.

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
\text{s.t.}\quad & \sum_{i \in I} n\, \sigma_i\, G(z_i) \;\le\; (1-\beta) \sum_{i \in I} \sum_{t} \hat{D}_{it} && \text{(overall fill rate} \ge \beta) \\
& 0 \le z_i \le z_{\max}
\end{aligned}
```

$G(z) = \varphi(z) - z\,(1-\Phi(z))$ is the standard normal loss function, so $\sigma_i G(z_i)$ is the expected number of units item $i$ is short per cycle, and $n$ is the number of review cycles. $\beta$ is the fill-rate target, e.g. 98%, and $z_{\max} = 3$.

The objective is linear and $G$ is convex, so the problem is convex. Setting the derivative of the Lagrangian to zero gives a clean rule:

```math
1 - \Phi(z_i^{*}) = \frac{v_i}{n\,\lambda}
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

Items are classified as smooth, erratic, intermittent or lumpy with the Syntetos–Boylan scheme (ADI and CV²). Accuracy is reported per class with **WAPE**, **bias** and **MASE**, using a rolling-origin backtest (4 origins, 28-day horizon) on the training period.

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
_TBD after the formulation is reviewed._

## 4. Results
_TBD._

## 5. Sensitivity and scenario analysis
_TBD._

## 6. Limitations and next steps
_TBD._

## 7. How to run

```bash
git clone https://github.com/arshdeepdandiala/demand-forecast-replenishment
cd demand-forecast-replenishment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest
```
