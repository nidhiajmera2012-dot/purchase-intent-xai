import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.loader import load_config, load_data
from src.features.engineering import add_features
from src.models.evaluate import compute_metrics, get_confusion_matrix
from src.models.trainer import MODEL_NAMES, ModelTrainer
from src.utils.logger import get_logger

logger = get_logger(__name__)


def compare_models(X, y, config):
    """Run stratified CV for all six models. Return a results table and
    the out-of-fold probabilities of each model."""
    cv = StratifiedKFold(
        n_splits=config["cv_folds"], shuffle=True, random_state=config["random_seed"]
    )
    rows = []
    out_of_fold = {}

    for name in MODEL_NAMES:
        logger.info("Cross-validating %s", name)
        fold_scores = []
        oof = np.zeros(len(y))

        for train_idx, val_idx in cv.split(X, y):
            X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
            X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

            # weight for XGBoost: number of non-buyers per buyer
            spw = (y_tr == 0).sum() / (y_tr == 1).sum()

            trainer = ModelTrainer(name, config, spw).fit(X_tr, y_tr)
            proba = trainer.predict_proba(X_val)

            oof[val_idx] = proba
            fold_scores.append(compute_metrics(y_val, proba, config["threshold"]))

        scores = pd.DataFrame(fold_scores)
        row = {"model": name}
        for metric in scores.columns:
            row[metric] = scores[metric].mean()
        row["pr_auc_std"] = scores["pr_auc"].std()
        rows.append(row)
        out_of_fold[name] = oof

    results = pd.DataFrame(rows).set_index("model").round(3)
    return results.sort_values("pr_auc", ascending=False), out_of_fold


def log_results_to_mlflow(results, config):
    """Save one MLflow run per model with its cross-validation scores."""
    mlflow.set_tracking_uri(config["mlflow_uri"])
    mlflow.set_experiment(config["mlflow_experiment"])
    uses_page_values = "PageValues" in config["numeric_cols"]

    for name, row in results.iterrows():
        with mlflow.start_run(run_name=f"cv-{name}"):
            mlflow.log_params(
                {
                    "model": name,
                    "cv_folds": config["cv_folds"],
                    "page_values": uses_page_values,
                    "stage": "comparison",
                }
            )
            mlflow.log_metrics({k: float(v) for k, v in row.items()})


if __name__ == "__main__":
    config = load_config()
    df = add_features(load_data(config))
    feature_cols = (
        config["categorical_cols"] + config["numeric_cols"] + config["engineered_cols"]
    )

    # the test set is kept aside and NOT used here
    X_train, X_test, y_train, y_test = train_test_split(
        df[feature_cols],
        df[config["target"]],
        test_size=config["test_size"],
        stratify=df[config["target"]],
        random_state=config["random_seed"],
    )

    results, out_of_fold = compare_models(X_train, y_train, config)
    print(results.to_string())
    log_results_to_mlflow(results, config)

    best = results.index[0]
    print(f"\nBest by PR-AUC: {best}")
    print("Confusion matrix (out-of-fold, threshold 0.5):")
    print(get_confusion_matrix(y_train, out_of_fold[best], config["threshold"]))
