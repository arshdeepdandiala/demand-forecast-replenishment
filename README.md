# demand-forecast-replenishment

Forecast daily demand for retail items, turn the forecasts into safety stock and a reorder plan,
and show what that is worth against a simple current-practice policy.

> Status: scaffold. The formulation comes next, then data, models and analysis.

## 1. Business problem
_To be written in the formulation PR._

## 2. Mathematical formulation
_To be written in the formulation PR._

## 3. Approach and solver choice
_TBD._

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
