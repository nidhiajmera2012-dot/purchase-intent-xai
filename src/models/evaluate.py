import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    """Return the full metric suite for predicted probabilities."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "pr_auc": average_precision_score(y_true, proba),
        "recall": recall_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "accuracy": accuracy_score(y_true, pred),
    }


def get_confusion_matrix(y_true, proba, threshold: float = 0.5):
    """Return the confusion matrix for predicted probabilities."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    return confusion_matrix(y_true, pred)
