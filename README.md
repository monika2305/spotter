# Freight Rate Prediction

## What it does

Predicts `posted_rate` for every load in `validation.csv` and for the fixed December 2025 chart inputs, using a time-based holdout for validation.

## Setup

```bash
python -m pip install -r requirements.txt
```

## Data

Place `train-test.csv`, `validation.csv`, `validation-predictions-template.csv` and `december-chart-inputs.csv` in either the project root or a `data/` folder. The data files are not committed.

## Run

```bash
python train_model.py
```

Writes `validation_predictions.csv` and `december_predictions.csv`.

## Score

```bash
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

Writes `scorer_results/candidate_december.png`.

## Approach

The last two months of `train-test.csv` (Sep–Oct 2025, 9,523 loads) are held out for validation and never used for training; the model is fit on Jan–Aug 2025 (38,477 loads, 37,968 after removing 509 loads with implausible rate-per-mile). A gradient boosting model (scikit-learn `HistGradientBoostingRegressor`) predicts log(`posted_rate`) from features available in the December file: distance, weight, equipment, pickup/delivery coordinates looked up from the city name, and date features. On the holdout it reached MAE $109.63 and MAPE 4.79%, against $181.68 and 7.87% for a linear baseline on distance and weight. `market_index` and `quote_signal` are excluded because the December file lacks them; adding them improved holdout MAE by only $0.14. The chosen model is refit on all of `train-test.csv` before predicting.
