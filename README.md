# E-Commerce Purchase-Intent Prediction

Predicts whether an online shopping session will end in a purchase, using
session behaviour data (12,000 sessions, about 15.7% convert).

**Status:** Week 1 of 4 done. Baseline model works end to end.

## Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```
python -m src.models.train_baseline   # trains and saves models/baseline.joblib
python -m src.models.predict          # scores one example session
pytest                                # runs the tests
```

The model file is not stored in Git, so train it first.

## Baseline results (Logistic Regression, test set)

| Metric | Value |
|---|---|
| Recall (buyers) | 0.905 |
| Precision | 0.658 |
| PR-AUC | 0.801 |
| ROC-AUC | 0.965 |

Accuracy is not the main metric because always predicting "no purchase"
already gives 84.3%.

## Decision on PageValues

The baseline keeps `PageValues`. In the EDA, none of the 6,612 sessions with
`PageValues = 0` converted. This feature is built from pages seen close to
checkout, so it may not be available if a session is scored early in a visit.
Without it, baseline PR-AUC falls from 0.801 to 0.553. Week 2 compares models
with and without `PageValues`.

## Structure

- `dataset/` data and data dictionary
- `notebooks/` EDA notebook
- `src/` config, data loading, preprocessing, models
- `tests/` pytest tests