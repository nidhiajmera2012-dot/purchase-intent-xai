import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.data.loader import load_config, load_data
from src.features.engineering import add_features
from src.preprocessing.pipeline import build_preprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)

config = load_config()
seed = config["random_seed"]

# 1. load data, add features, keep ONLY the training part (test set stays untouched)
df = add_features(load_data(config))
feature_cols = (
    config["categorical_cols"] + config["numeric_cols"] + config["engineered_cols"]
)
X_train, X_test, y_train, y_test = train_test_split(
    df[feature_cols],
    df[config["target"]],
    test_size=config["test_size"],
    stratify=df[config["target"]],
    random_state=seed,
)

# 2. three ways to handle the imbalance
strategies = {
    "A: class_weight": Pipeline(
        [
            ("prep", build_preprocessor(config)),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced", max_iter=1000, random_state=seed
                ),
            ),
        ]
    ),
    "B: SMOTE": Pipeline(
        [
            ("prep", build_preprocessor(config)),
            ("smote", SMOTE(random_state=seed)),
            ("model", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    ),
    "C: nothing": Pipeline(
        [
            ("prep", build_preprocessor(config)),
            ("model", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    ),
}

# 3. same stratified folds for every strategy
cv = StratifiedKFold(n_splits=config["cv_folds"], shuffle=True, random_state=seed)
scoring = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
}

rows = []
for name, pipeline in strategies.items():
    logger.info("Running %s", name)
    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
    row = {"strategy": name}
    for metric in scoring:
        row[metric] = scores[f"test_{metric}"].mean()
    row["pr_auc_std"] = scores["test_pr_auc"].std()
    rows.append(row)

results = pd.DataFrame(rows).set_index("strategy").round(3)
print(results)
