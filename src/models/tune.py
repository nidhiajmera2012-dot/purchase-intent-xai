from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)

from src.data.loader import load_config, load_data
from src.features.engineering import add_features
from src.models.trainer import ModelTrainer
from src.utils.logger import get_logger

logger = get_logger(__name__)

USE_PAGE_VALUES = True  # change to False to tune without PageValues

config = load_config()
if not USE_PAGE_VALUES:
    config["numeric_cols"] = [c for c in config["numeric_cols"] if c != "PageValues"]

df = add_features(load_data(config))
cols = config["categorical_cols"] + config["numeric_cols"] + config["engineered_cols"]
X_train, _, y_train, _ = train_test_split(
    df[cols],
    df[config["target"]],
    test_size=config["test_size"],
    stratify=df[config["target"]],
    random_state=config["random_seed"],
)

spw = (y_train == 0).sum() / (y_train == 1).sum()
cv = StratifiedKFold(
    n_splits=config["cv_folds"], shuffle=True, random_state=config["random_seed"]
)

# ranges to try (small search, not a huge one)
search_spaces = {
    "XGBoost": {
        "model__n_estimators": [100, 200, 300, 500],
        "model__max_depth": [3, 4, 5, 6],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__subsample": [0.7, 0.85, 1.0],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
        "model__min_child_weight": [1, 3, 5],
    },
    "LightGBM": {
        "model__n_estimators": [100, 200, 300, 500],
        "model__num_leaves": [15, 31, 63],
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__min_child_samples": [10, 20, 40],
        "model__colsample_bytree": [0.7, 0.85, 1.0],
        "model__reg_lambda": [0, 1, 5],
    },
}

for name, space in search_spaces.items():
    trainer = ModelTrainer(name, config, spw)
    search = RandomizedSearchCV(
        trainer.pipeline,
        space,
        n_iter=15,
        scoring="average_precision",
        cv=cv,
        random_state=config["random_seed"],
        n_jobs=1,
    )
    logger.info("Tuning %s", name)
    search.fit(X_train, y_train)
    print(f"\n{name}: best CV PR-AUC = {search.best_score_:.3f}")
    print(search.best_params_)
