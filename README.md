# Spotter Freight Rate Prediction — 2nd Round Submission

## Project overview
This project predicts the posted freight rate for each load using the supplied historical load data. It uses a CatBoost regression model and a chronological validation strategy.

## Folder structure
- `data/train_test.csv` — 48,000 labeled development rows
- `data/validation.csv` — 12,000 unlabeled rows
- `data/validation_predictions_template.csv` — required prediction ID template
- `data/december_chart_inputs.csv` — 31 fixed December scenarios (completed by the script)
- `src/train_predict.py` — feature engineering, validation, model training and prediction
- `score.py` — assessment-provided output validator and chart generator
- `outputs/` — predictions, metrics, trained model and chart

## Setup and run
Python 3.10+ is recommended.

```bash
python -m pip install -r requirements.txt
python src/train_predict.py
python score.py --predictions outputs/validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The script trains a validation model on January–August and evaluates it on September–October. It then retrains on all 48,000 labeled rows and predicts all 12,000 validation rows and all 31 December scenarios.

## Validation design
A chronological split is used to approximate the real task: predicting later loads from earlier observations. Random splitting could place records from the same time period in both training and validation and give an overly optimistic estimate.

## Features and model
Categorical features: pickup, delivery and equipment.
Numerical/time features: endpoint coordinates, distance, weight, month, day of week, day of year, week number and distance per 1,000 lb.
CatBoost handles categorical variables directly and can handle missing numerical values. The model uses MAE as its training objective.

## Data quality
The labeled development data contains missing values in `weight` (300 rows) and `market_index` (374 rows). `market_index` is not used in the final feature set because it is not present in the December input file. Missing weights are median-imputed only for the derived distance-per-weight feature; CatBoost receives the original weight column with missing values.

## Notes
- `load_id` is used only to align output rows and is not used as a predictive feature.
- The December file contains only seven scenario columns. Coordinates for Lexington and Fort Wayne are recovered from the historical city records.
- The supplied scorer checks exact output structure, IDs, positive predictions and all 31 December dates, then creates `outputs/candidate_december.png`.
