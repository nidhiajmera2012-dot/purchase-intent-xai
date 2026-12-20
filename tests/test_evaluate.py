import numpy as np

from src.models.evaluate import compute_metrics, get_confusion_matrix

Y_TRUE = np.array([1, 1, 0, 0])


def test_perfect_predictions_score_one():
    proba = np.array([0.9, 0.8, 0.2, 0.1])
    metrics = compute_metrics(Y_TRUE, proba, 0.5)
    assert metrics["pr_auc"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 1.0


def test_confusion_matrix_counts():
    # one buyer is missed and one non-buyer is flagged
    proba = np.array([0.9, 0.2, 0.8, 0.1])
    matrix = get_confusion_matrix(Y_TRUE, proba, 0.5)
    assert matrix.tolist() == [[1, 1], [1, 1]]
