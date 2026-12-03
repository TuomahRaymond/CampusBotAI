
"""
CampusBot AI - Logistic Regression Comparison

Compares the first-principles NumPy implementation
with scikit-learn's reference logistic regression.
"""

import numpy as np

from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression

from src.learning.logistic_regression import LogisticRegression
from src.learning.evaluation import evaluate_model


def compare_models(X_train, X_test, y_train, y_test):
    """Train and compare both logistic regression models."""

    # Our own NumPy implementation.
    custom_model = LogisticRegression(
        learning_rate=0.05,
        epochs=3000
    )

    custom_model.fit(X_train, y_train)

    custom_predictions = custom_model.predict(X_test)

    custom_metrics = evaluate_model(
        y_test,
        custom_predictions
    )

    # Scikit-learn reference implementation.
    reference_model = SklearnLogisticRegression(
        max_iter=3000,
        random_state=42
    )

    reference_model.fit(X_train, y_train)

    reference_predictions = reference_model.predict(X_test)

    reference_metrics = evaluate_model(
        y_test,
        reference_predictions
    )

    return {
        "custom_model": {
            "model": custom_model,
            "metrics": custom_metrics,
            "predictions": custom_predictions
        },
        "reference_model": {
            "model": reference_model,
            "metrics": reference_metrics,
            "predictions": reference_predictions
        }
    }
