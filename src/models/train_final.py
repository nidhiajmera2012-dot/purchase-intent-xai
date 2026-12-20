from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.model_selection import train_test_split

from src.data.loader import load_config, load_data
from src.features.engineering import add_features
from src.models.evaluate import compute_metrics, get_confusion_matrix
from src.models.threshold import profit_curve
from src.models.trainer import ModelTrainer
from src.utils.logger import get_logger

logger = get_logger(__name__)

FINAL_MODEL = "Random Forest"  # your chosen model
USE_PAGE_VALUES = False  # your PageValues decision

config = load_config()
if not USE_PAGE_VALUES:
    config["numeric_cols"] = [c for c in config["numeric_cols"] if c != "PageValues"]
threshold = config["best_threshold"]

df = add_features(load_data(config))
cols = config["categorical_cols"] + config["numeric_cols"] + config["engineered_cols"]
X_train, X_test, y_train, y_test = train_test_split(
    df[cols],
    df[config["target"]],
    test_size=config["test_size"],
    stratify=df[config["target"]],
    random_state=config["random_seed"],
)

# 1. train the final model on ALL training data
spw = (y_train == 0).sum() / (y_train == 1).sum()
trainer = ModelTrainer(FINAL_MODEL, config, spw).fit(X_train, y_train)

# 2. look at the test set ONCE
proba = trainer.predict_proba(X_test)
metrics = compute_metrics(y_test, proba, threshold)


def profit_at(t):
    row = profit_curve(
        y_test,
        proba,
        config["purchase_value"],
        config["intervention_cost"],
        config["uplift"],
        thresholds=[t],
    )
    return float(row.iloc[0]["profit"])


profit_best = profit_at(threshold)
profit_half = profit_at(0.5)
profit_everyone = profit_at(0.0)  # threshold 0 flags every session

logger.info("Test results at threshold %.2f", threshold)
for name, value in metrics.items():
    logger.info("  %s: %.3f", name, value)
logger.info(
    "Test profit: best %.0f | at 0.5 %.0f | flag everyone %.0f",
    profit_best,
    profit_half,
    profit_everyone,
)
logger.info("Confusion matrix:\n%s", get_confusion_matrix(y_test, proba, threshold))

# 3. log everything to MLflow and register the model
mlflow.set_tracking_uri(config["mlflow_uri"])
mlflow.set_experiment(config["mlflow_experiment"])
with mlflow.start_run(run_name=f"final-{FINAL_MODEL}"):
    mlflow.log_params(
        {
            "model": FINAL_MODEL,
            "page_values": USE_PAGE_VALUES,
            "threshold": threshold,
            "n_features": len(cols),
            "purchase_value": config["purchase_value"],
            "intervention_cost": config["intervention_cost"],
            "uplift": config["uplift"],
            "stage": "final",
        }
    )
    mlflow.log_metrics({f"test_{k}": float(v) for k, v in metrics.items()})
    mlflow.log_metrics(
        {
            "test_profit": profit_best,
            "test_profit_at_0.5": profit_half,
            "test_profit_flag_everyone": profit_everyone,
        }
    )
    signature = infer_signature(X_test, trainer.pipeline.predict(X_test))
    mlflow.sklearn.log_model(
        trainer.pipeline,
        name="model",
        signature=signature,
        registered_model_name=config["registered_model_name"],
        serialization_format="cloudpickle",
    )

# 4. save the model together with what predict.py needs
Path("models").mkdir(exist_ok=True)
joblib.dump(
    {
        "pipeline": trainer.pipeline,
        "feature_cols": cols,
        "threshold": threshold,
        "model_name": FINAL_MODEL,
    },
    "models/best_model.joblib",
)
logger.info("Saved models/best_model.joblib")
