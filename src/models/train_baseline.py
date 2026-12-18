from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data.loader import load_config, load_data
from src.features.engineering import add_features
from src.preprocessing.pipeline import build_preprocessor
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 1. load config and data
# 1. load config and data
config = load_config()
df = load_data(config)

df = add_features(df)

feature_cols = (
    config["categorical_cols"] + config["numeric_cols"] + config["engineered_cols"]
)
X = df[feature_cols]
y = df[config["target"]]

# 2. split (stratify keeps the 15.7% buyer share in both parts)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=config["test_size"],
    stratify=y,
    random_state=config["random_seed"],
)

# 3. preprocessing + model in ONE pipeline (so nothing leaks from the test data)
pipeline = Pipeline(
    [
        ("preprocess", build_preprocessor(config)),
        (
            "model",
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=config["random_seed"],
            ),
        ),
    ]
)

# 4. train
pipeline.fit(X_train, y_train)

# 5. predict
probabilities = pipeline.predict_proba(X_test)[:, 1]
predictions = (probabilities >= config["threshold"]).astype(int)

# 6. evaluate
logger.info("Always-say-no accuracy: %.3f", 1 - y_test.mean())
logger.info("Accuracy:  %.3f", accuracy_score(y_test, predictions))
logger.info("Precision: %.3f", precision_score(y_test, predictions))
logger.info("Recall:    %.3f", recall_score(y_test, predictions))
logger.info("F1:        %.3f", f1_score(y_test, predictions))
logger.info("ROC-AUC:   %.3f", roc_auc_score(y_test, probabilities))
logger.info("PR-AUC:    %.3f", average_precision_score(y_test, probabilities))
logger.info("Confusion matrix:\n%s", confusion_matrix(y_test, predictions))

# 7. save the whole pipeline (preprocessing + model) to a file
Path("models").mkdir(exist_ok=True)
joblib.dump(pipeline, "models/baseline.joblib")
logger.info("Saved model to models/baseline.joblib")
