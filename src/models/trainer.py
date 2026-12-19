from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.preprocessing.pipeline import build_preprocessor

MODEL_NAMES = [
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "CatBoost",
]


def make_model(name: str, seed: int, scale_pos_weight: float):
    """Create one model. Every model handles the imbalance with class weights."""
    if name == "Logistic Regression":
        return LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=seed
        )
    if name == "Decision Tree":
        return DecisionTreeClassifier(
            class_weight="balanced", max_depth=5, random_state=seed
        )
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "LightGBM":
        return LGBMClassifier(
            n_estimators=200,
            learning_rate=0.1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
            verbose=-1,
        )
    if name == "CatBoost":
                return CatBoostClassifier(
            iterations=300,
            learning_rate=0.1,
            auto_class_weights="Balanced",
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
        )
    raise ValueError(f"Unknown model: {name}")


class ModelTrainer:
    """One common interface for every model: fit and predict probabilities."""

    def __init__(self, name: str, config: dict, scale_pos_weight: float = 1.0):
        self.name = name
        model = make_model(name, config["random_seed"], scale_pos_weight)
        self.pipeline = Pipeline(
            [("prep", build_preprocessor(config)), ("model", model)]
        )

    def fit(self, X, y):
        self.pipeline.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.pipeline.predict_proba(X)[:, 1]
