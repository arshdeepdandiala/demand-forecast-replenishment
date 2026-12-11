# Data

This project uses the public **M5 Forecasting** dataset (Walmart daily unit sales, Jan 2011 to
May 2016), released for the M5 competition run by the University of Nicosia. No employer or
customer data is used.

## Getting it

```bash
python -m demand_replenishment.data
```

This downloads a public mirror of the M5 files (about 50 MB zipped) into `data/raw/`, keeps
the slice below and writes `data/processed/demand.csv.gz`. Neither folder is committed.

## Slice

| | |
| --- | --- |
| Store | CA_1 |
| Department | FOODS_3 |
| Items | 823 |
| Days | 2011-01-29 to 2016-05-22 (1,941) |
| Training | up to 2015-05-24 |
| Hold-out (policy simulation) | 2015-05-25 to 2016-05-22 (364 days, starts on a Monday) |

Days before an item's first recorded price are dropped, because the item was not on sale yet.
The few weeks with a missing price inside an item's life carry the last known price forward.

## Demand classes (training period, Syntetos–Boylan)

| Class | Items | Meaning |
| --- | ---: | --- |
| Smooth | 131 | frequent sales, steady sizes |
| Erratic | 51 | frequent sales, very variable sizes |
| Intermittent | 418 | many zero days, steady sizes |
| Lumpy | 219 | many zero days, variable sizes |

Four items launch inside the hold-out year and have no training history, so they have no class.
More than three-quarters of the items have intermittent or lumpy demand. That is why Croston/TSB is
in the model set and why safety stock based on the standard deviation of demand alone is risky.

## Cost assumptions

M5 has selling prices but no costs, so these are assumptions, varied in the sensitivity analysis:

| Parameter | Value |
| --- | --- |
| Unit cost $v_i$ | 70% of the item's average selling price |
| Holding cost $h_i$ | 25% of unit cost per year, charged daily on end-of-day stock |
| Lost margin $g_i$ | price minus unit cost, per unit of demand not served |
| Lead time $L$ | 3 days |
| Review | every Monday ($R = 7$) |
