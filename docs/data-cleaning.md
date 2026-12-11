# Data cleaning: sales are not demand (v2, milestone 1)

`python -m demand_replenishment.cleaning` writes `results/cleaning_summary.csv` and
`docs/figures/cleaning_example.png`. It uses the training period only (store CA_1, FOODS_3, 819 items).

## Shortage censoring (DFBP ch. 3)

M5 has sales but no stock levels, so a stock-out has to be inferred. For every run of $k$ zero-sale days, a negative binomial is fitted to the item's last 56 uncensored days (method of moments). The run is flagged when

$$P(\text{zero day})^k < 1\%$$

The negative binomial matters. With a Poisson fit, a lumpy item that sells 0, 0, 0, 20 looks like it "should" almost never have a zero day, so its normal quiet days get flagged. The negative binomial knows that lumpy items have many zeros.

Flagged days are **censored, not imputed**: they are left out of model training and out of every accuracy score.

| Demand class | Items | Item-days censored | of which in runs of 4+ weeks | Sales per day | Sales per open day |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 819 | **21.3%** | 63% | 3.30 | 4.19 |
| Smooth | 131 | 7.9% | 42% | 7.29 | 7.91 |
| Erratic | 51 | 11.5% | 41% | 7.28 | 8.22 |
| Intermittent | 418 | 22.4% | 65% | 1.79 | 2.31 |
| Lumpy | 219 | 30.3% | 67% | 2.32 | 3.33 |

- **One item-day in five is a suspected stock-out or delisting.** Most of it (63%) sits in runs of four weeks or more, when the item was effectively off the shelf. A model trained on raw sales learns those zeros as demand, so it under-forecasts, and the inventory policy then under-stocks the next time.
- **The problem is concentrated in slow and lumpy items**, the same items where v1's fill rate was weakest.

![Cleaning example](figures/cleaning_example.png)

## Outliers (DSSCF ch. 10), training data only

| Rule | Item-days changed |
| --- | ---: |
| Winsorisation at each item's 99th percentile (10.1) | 0.6% |
| Error-based: more than 3 error-sigmas from a 7-day mean (10.3) | 0.9% |

Both rules touch about 1% of days. Winsorisation uses one cap for the whole history, so a growing item has its recent high days capped (visible in May 2015 in the chart). The error-based rule follows the level and avoids this. Milestone 4 measures which rule, if either, adds forecast value (FVA). A cleaning step stays only if it earns its place.

## Limits

- Without stock data, a long run of zeros could also be a real demand collapse (a product nobody wants any more). Censoring treats both the same way, which is right for training but means the censored share is an upper bound on true stock-outs.
- The threshold (1%) and window (56 days) are judgement calls. The tests pin their behaviour on clear-cut cases.
