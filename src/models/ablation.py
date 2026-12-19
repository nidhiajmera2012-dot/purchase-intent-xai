import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.loader import load_config, load_data
from src.features.engineering import add_features
from src.models.train_all import compare_models

config = load_config()
df = add_features(load_data(config))

# config copy WITHOUT PageValues
config_no_pv = {
    **config,
    "numeric_cols": [c for c in config["numeric_cols"] if c != "PageValues"],
}

tables = {}
for label, cfg in [("with", config), ("without", config_no_pv)]:
    cols = cfg["categorical_cols"] + cfg["numeric_cols"] + cfg["engineered_cols"]
    X_train, _, y_train, _ = train_test_split(
        df[cols],
        df[config["target"]],
        test_size=config["test_size"],
        stratify=df[config["target"]],
        random_state=config["random_seed"],
    )
    results, _ = compare_models(X_train, y_train, cfg)
    tables[label] = results

summary = pd.DataFrame(
    {
        "PR-AUC with PageValues": tables["with"]["pr_auc"],
        "PR-AUC without": tables["without"]["pr_auc"],
        "Recall with": tables["with"]["recall"],
        "Recall without": tables["without"]["recall"],
    }
)
summary["PR-AUC drop"] = summary["PR-AUC with PageValues"] - summary["PR-AUC without"]
print(summary.sort_values("PR-AUC without", ascending=False).round(3).to_string())
