
"""
CampusBot AI - Model Evaluation

Evaluates binary classification predictions
without relying on scikit-learn metrics.
"""

import numpy as np


def confusion_matrix(y_true, y_pred):
    """Calculate the binary confusion matrix."""

    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)

    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must match.")

    if not np.all(np.isin(y_true, [0, 1])):
        raise ValueError("Actual labels must contain only 0 and 1.")

    if not np.all(np.isin(y_pred, [0, 1])):
        raise ValueError("Predicted labels must contain only 0 and 1.")

    true_positive = int(np.sum((y_true == 1) & (y_pred == 1)))
    true_negative = int(np.sum((y_true == 0) & (y_pred == 0)))
    false_positive = int(np.sum((y_true == 0) & (y_pred == 1)))
    false_negative = int(np.sum((y_true == 1) & (y_pred == 0)))

    return np.array([
        [true_negative, false_positive],
        [false_negative, true_positive]
    ])


def evaluate_model(y_true, y_pred):
    """Calculate classification performance metrics."""

    matrix = confusion_matrix(y_true, y_pred)

    true_negative = matrix[0, 0]
    false_positive = matrix[0, 1]
    false_negative = matrix[1, 0]
    true_positive = matrix[1, 1]

    total = np.sum(matrix)

    accuracy = (
        (true_positive + true_negative) / total
        if total else 0.0
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive) else 0.0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative) else 0.0
    )

    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) else 0.0
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1_score),
        "confusion_matrix": matrix
    }
