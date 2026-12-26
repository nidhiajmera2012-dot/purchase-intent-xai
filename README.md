# E-Commerce Purchase-Intent Prediction

Predicts whether an online shopping session will end in a purchase, using
session behaviour data (12,000 sessions, about 15.7% convert). The goal is to
find sessions worth a nudge (a discount or banner) while spending as little as
possible on sessions that will not buy.

**Status:** The pipeline, API, dashboard, Docker Compose setup and CI are built.
AWS deployment steps are written but have not been run.

- [Install, user and API guides](docs/guides.md)
- [Architecture and workflow diagrams](docs/architecture.md)
- [Model card](docs/model_card.md)
- [AWS deployment](docs/aws_deployment.md)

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
python -m src.models.save_reports        # rebuild the dashboard reports
python -m src.models.predict             # score one example session
python -m src.utils.mlflow_summary       # list MLflow runs and registered model
python -m src.explain.shap_explainer     # global SHAP chart -> docs/shap_global.png
python -m src.explain.explain_sessions   # explain 3 example sessions with SHAP and LIME
python -m uvicorn src.api.main:app --port 8000   # start the API
streamlit run dashboard/app.py           # start the dashboard (second window)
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
dataset/             data and data dictionary
notebooks/           01_eda, 02_features, 03_modeling, 04_xai
src/config/          config.yaml + typed settings loader
src/data/            loading and validation
src/preprocessing/   ColumnTransformer
src/features/        behaviour features
src/models/          trainer, evaluation, threshold, final training, prediction
src/explain/         SHAP and LIME explainers
src/api/             FastAPI service (schemas and app)
src/utils/           logging, MLflow summary
dashboard/           Streamlit dashboard
reports/             saved results the dashboard reads
docker/              Dockerfiles for the API and dashboard
requirements-api.txt packages for the Docker image
tests/               pytest suite
docs/                guides, diagrams, model card, charts
```

## 10. Explanations (SHAP and LIME)

![SHAP global importance](docs/shap_global.png)

- **SHAP** (main method) shows how much each behaviour pushed one session's
  score up or down. Values are added up per original feature, so there is one
  number for `Browser`, not one per encoded column. A test checks that the
  pushes add up to the model's score.
- **LIME** is a second, independent opinion. On 20 random test sessions the two
  methods shared about 3 of their top 5 features on average. They agree on
  clear cases and disagree more on borderline ones, so SHAP is the one to trust.
- Overall, the strongest drivers are product pages viewed, total pages, exit
  rate and bounce rate.
- Details, limits and intended use: [docs/model_card.md](docs/model_card.md).
  Worked examples: `notebooks/04_xai.ipynb`.

## 11. API

Start it (train the model first with `python -m src.models.train_final`):

```
python -m uvicorn src.api.main:app --port 8000
```

Open http://127.0.0.1:8000/docs for an interactive page.

| Endpoint | What it does |
|---|---|
| `GET /health` | Says the service is ready, with the model name and threshold |
| `POST /predict` | Scores one session and explains the score |

Example request (PowerShell):

```
$body = @{
    Administrative = 2; Administrative_Duration = 60.0
    Informational = 0; Informational_Duration = 0.0
    ProductRelated = 40; ProductRelated_Duration = 1500.0
    BounceRates = 0.01; ExitRates = 0.02; SpecialDay = 0.0
    Month = "Nov"; OperatingSystems = 2; Browser = 2; Region = 1; TrafficType = 2
    VisitorType = "Returning_Visitor"; Weekend = $false
} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -Body $body -ContentType "application/json" | ConvertTo-Json -Depth 5
```

Example response (shortened to 3 reasons; exact numbers depend on the trained
model):

```
{
  "prediction": 1,
  "purchase_score": 0.7708,
  "decision": "send_nudge",
  "threshold": 0.29,
  "confidence": "high",
  "top_reasons": [
    {"feature": "ProductRelated", "value": 40, "effect": "toward buying", "shap": 0.107},
    {"feature": "TotalPages", "value": 42, "effect": "toward buying", "shap": 0.095},
    {"feature": "ExitRates", "value": 0.02, "effect": "toward buying", "shap": 0.052}
  ]
}
```

- `purchase_score` is a score from 0 to 1, **not** a true probability
  (class weights make the average score about 0.34).
- `confidence` shows how far the score is from the threshold:
  high (0.3 or more), medium (0.1 or more), low (less).
- The input form is built from the columns the saved model uses. `PageValues` is
  not used, so it is optional and ignored if sent.

How the API handles bad input:

| Input | Result |
|---|---|
| Negative count or time, rate above 1, text in a number field | 422 with the field name |
| Missing field | 422 naming the field |
| `Infinity` or `NaN` | 422 (it never crashes the service) |
| A browser, month or visitor type never seen in training | Works, the model ignores it |
| Model file missing at start | Clear message: train it first |

## 12. Docker

The API image holds only the API and its 9 packages (`requirements-api.txt`, pinned
to the same versions used for training, because a saved model only loads with
the same scikit-learn version).

```
python -m src.models.train_final
docker build -f docker/Dockerfile.api -t purchase-intent-api .
docker run -d --name pi-api -p 8000:8000 -v "${PWD}/models:/app/models:ro" purchase-intent-api
```

GitHub Actions builds this image on every push, starts the container and checks
that `/health` answers.

## 13. Run the API and dashboard with Docker

Train the model first, then start both containers:

```
python -m src.models.train_final
docker compose up --build
```

- Dashboard: http://localhost:8501
- API docs: http://localhost:8000/docs

## 14. Scope changes

- The API returns an uncalibrated purchase score, not a true conversion probability.
- The final model does not use `PageValues`, because it may not be known at scoring time.
- AWS deployment steps are documented but have not been run.
