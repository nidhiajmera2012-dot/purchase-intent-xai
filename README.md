# E-Commerce Purchase-Intent Prediction

Predicts whether an online shopping session will end in a purchase, using
session behaviour data (12,000 sessions, about 15.7% convert). The goal is to
find sessions worth a nudge (a discount or banner) while spending as little as
possible on sessions that will not buy.

**Status:** Weeks 1 and 2 of 4 done (data, features, six models, threshold,
MLflow, final model). Explainability and the API come in Week 3, the dashboard
and Docker in Week 4.

## 1. Setup

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 2. How to run

Model files are not stored in Git, so train first.

```
python -m src.models.train_all           # compare six models (5-fold CV), log to MLflow
python -m src.models.ablation            # compare with and without PageValues
python -m src.models.tune                # tune XGBoost and LightGBM
python -m src.models.importance          # feature importance, two methods
python -m src.models.choose_threshold    # profit-based threshold + chart
python -m src.models.train_final         # train final model, test it once, register it
python -m src.models.predict             # score one example session
python -m src.utils.mlflow_summary       # list MLflow runs and registered model
pytest                                   # run the tests
```

## 3. Data and features

- 12,000 sessions, 17 raw features, target `Converted`. No missing values.
- `OperatingSystems`, `Browser`, `Region` and `TrafficType` are integer IDs
  treated as categories (one-hot encoded), not numbers.
- Skewed duration columns use `log1p` and scaling.
- Engineered features: `TotalPages`, `TotalDuration`, `ProductPageShare`.
  `AvgTimePerProductPage` and `IsReturning` were removed because both
  importance methods rated them near zero and removing them changed PR-AUC by
  at most 0.01.
- Preprocessing sits inside one scikit-learn `Pipeline`, so encoders and
  scalers are fitted only on training folds (no leakage).
- Imbalance: `class_weight="balanced"` (or the equivalent for each model).
  SMOTE and no resampling gave the same PR-AUC within noise.

## 4. Model comparison (5-fold cross-validation, training data only)

PR-AUC is the main metric. Always predicting "no purchase" gives 84.3%
accuracy and catches no buyers, so accuracy is not used to choose models.

| Model | PR-AUC with PageValues | PR-AUC without |
|---|---|---|
| Random Forest | 0.825 | 0.527 |
| Logistic Regression | 0.802 | 0.522 |
| XGBoost | 0.840 | 0.510 |
| CatBoost | 0.835 | 0.508 |
| LightGBM | 0.832 | 0.489 |
| Decision Tree | 0.784 | 0.466 |

(Replace the "without" column with your own output from `ablation`.)

Without `PageValues` every model drops by about 0.3. The top models are tied
within the fold-to-fold spread (about 0.01 to 0.02). Whether `PageValues` is
available matters far more than which model is chosen.

## 5. Decision on PageValues

`PageValues` is built from pages seen close to checkout. In the data, none of
the 6,612 sessions with `PageValues = 0` converted. If a session is scored
early in a visit, this value will mostly be missing, so a model that relies on
it would look good in testing and fail in use.

**Decision:** the final model does **not** use `PageValues`. The score with
`PageValues` (PR-AUC about 0.84) is reported as an upper bound only.

## 6. Final model and threshold

- Model: **Random Forest**, without `PageValues`.
- Threshold chosen from business value on out-of-fold training predictions:
  purchase value 500, intervention cost 50, uplift 1.0.
- Best threshold: **0.29** (precision 0.285, recall 0.854).

Test set (looked at once):

| Metric | Value |
|---|---|
| PR-AUC | 0.542 |
| Recall | 0.875 |
| Precision | 0.288 |
| ROC-AUC | 0.843 |

Confusion matrix: 330 of 377 buyers caught, 815 non-buyers flagged.

Test-set profit: **107,750** at the chosen threshold, 97,000 at 0.5, and
68,500 if every session is nudged.

**Important limitation:** the profit uses an uplift of 1.0, meaning every
caught buyer buys because of the nudge. If only 30% are really persuaded, the
best threshold rises to about 0.64 and the profit falls to a tenth. The
business should measure uplift (for example with an A/B test) before relying
on this threshold.

## 7. Experiment tracking

MLflow (`sqlite:///mlflow.db`) holds six `cv-` runs (one per model) and one
`final-` run. The final model is registered as `purchase-intent-model`.
Run `python -m src.utils.mlflow_summary` to list them, or
`mlflow ui --backend-store-uri sqlite:///mlflow.db` to browse.

## 8. Responsible use

The data is anonymised session behaviour. The model should be used only to
decide which sessions may get a marketing nudge. It should not be linked to
personal identifiers, and it should not be used for pricing that treats
visitors unfairly. It was trained on one dataset of 12,000 sessions and has
not been checked for drift.

## 9. Project structure

```
dataset/          data and data dictionary
notebooks/        01_eda, 02_features, 03_modeling
src/config/       config.yaml + typed settings loader
src/data/         loading and validation
src/preprocessing/ ColumnTransformer
src/features/     behaviour features
src/models/       trainer, evaluation, threshold, final training, prediction
src/explain/      (Week 3)
src/api/          (Week 3)
src/utils/        logging, MLflow summary
dashboard/        (Week 4)
docker/           (Week 4)
tests/            pytest suite
docs/             charts and documentation
```