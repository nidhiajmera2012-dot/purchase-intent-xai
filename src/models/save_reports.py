"""Save everything the dashboard shows into reports/."""

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.data.loader import load_config, load_data
from src.explain.shap_explainer import ShapExplainer
from src.features.engineering import add_features
from src.models.evaluate import compute_metrics, get_confusion_matrix
from src.models.threshold import profit_curve
from src.models.train_all import compare_models
from src.models.trainer import ModelTrainer


def main():
    out = Path("reports")
    out.mkdir(exist_ok=True)
    config = load_config()
    artifact = joblib.load("models/best_model.joblib")
    cols, threshold = artifact["feature_cols"], artifact["threshold"]
    df = add_features(load_data(config))
    train, test = train_test_split(
        df,
        test_size=config["test_size"],
        stratify=df[config["target"]],
        random_state=config["random_seed"],
    )
    y_train, y_test = train[config["target"]], test[config["target"]]

    # 1. test metrics of the saved model
    proba = artifact["pipeline"].predict_proba(test[cols])[:, 1]
    final = {
        "threshold": threshold,
        "metrics": {
            k: round(float(v), 3)
            for k, v in compute_metrics(y_test, proba, threshold).items()
        },
        "confusion_matrix": get_confusion_matrix(y_test, proba, threshold).tolist(),
    }
    (out / "final_metrics.json").write_text(json.dumps(final, indent=2))

    # 2. profit curve from out-of-fold training predictions
    no_pv = [c for c in config["numeric_cols"] if c != "PageValues"]
    final_config = {**config, "numeric_cols": no_pv}
    cv = StratifiedKFold(
        n_splits=config["cv_folds"], shuffle=True, random_state=config["random_seed"]
    )
    oof = np.zeros(len(train))
    for fit_idx, val_idx in cv.split(train[cols], y_train):
        model = ModelTrainer(artifact["model_name"], final_config)
        model.fit(train[cols].iloc[fit_idx], y_train.iloc[fit_idx])
        oof[val_idx] = model.predict_proba(train[cols].iloc[val_idx])
    profit_curve(
        y_train,
        oof,
        config["purchase_value"],
        config["intervention_cost"],
        config["uplift"],
    ).to_csv(out / "profit_curve.csv", index=False)

    # 3. six models, with and without PageValues (takes a few minutes)
    tables = []
    for label, cfg in [("with", config), ("without", final_config)]:
        names = cfg["categorical_cols"] + cfg["numeric_cols"] + cfg["engineered_cols"]
        results, _ = compare_models(train[names], y_train, cfg)
        tables.append(results.reset_index().assign(pagevalues=label))
    rows = pd.concat(tables)
    rows.to_csv(out / "model_comparison.csv", index=False)

    # 4. global SHAP chart
    explainer = ShapExplainer(artifact["pipeline"], cols)
    sample = train[cols].sample(1000, random_state=config["random_seed"])
    plt.figure(figsize=(8, 6))
    explainer.global_importance(sample).sort_values().plot(kind="barh")
    plt.xlabel("Mean absolute SHAP value")
    plt.tight_layout()
    plt.savefig(out / "shap_global.png", dpi=150)

    # 5. MLflow run list
    mlflow.set_tracking_uri(config["mlflow_uri"])
    runs = mlflow.search_runs(experiment_names=[config["mlflow_experiment"]])
    runs.to_csv(out / "mlflow_runs.csv", index=False)


if __name__ == "__main__":
    main()
