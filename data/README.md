# Data

This project uses the public **M5 Forecasting** dataset (Walmart daily unit sales, 2011–2016),
released for the M5 competition run by the University of Nicosia. No employer or customer data is used.

Raw files are downloaded by `src/demand_replenishment/data.py` into `data/raw/` and are not
committed. The exact item slice and any cost assumptions (holding, ordering, lead time) are
documented here once the data step is written.
