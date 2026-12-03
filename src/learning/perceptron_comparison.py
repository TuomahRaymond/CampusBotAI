
"""
CampusBot AI - Perceptron and Logistic Regression Comparison

Compares:
1. Custom NumPy Perceptron.
2. Custom NumPy Logistic Regression.
3. Scikit-learn Perceptron reference.
"""

from sklearn.linear_model import Perceptron as SklearnPerceptron

from src.learning.perceptron import Perceptron
from src.learning.logistic_regression import LogisticRegression
from src.learning.evaluation import evaluate_model


def compare_perceptron_and_logistic(
    X_train,
    X_test,
    y_train,
    y_test
):
    """Train and evaluate three classification models."""

    # Custom NumPy Perceptron.
    custom_perceptron = Perceptron(
        learning_rate=0.01,
        epochs=1000
    )

    custom_perceptron.fit(X_train, y_train)

    perceptron_predictions = custom_perceptron.predict(X_test)

    perceptron_metrics = evaluate_model(
        y_test,
        perceptron_predictions
    )

    # Custom NumPy Logistic Regression.
    custom_logistic = LogisticRegression(
        learning_rate=0.05,
        epochs=3000
    )

    custom_logistic.fit(X_train, y_train)

    logistic_predictions = custom_logistic.predict(X_test)

    logistic_metrics = evaluate_model(
        y_test,
        logistic_predictions
    )

    # Scikit-learn reference Perceptron.
    reference_perceptron = SklearnPerceptron(
        max_iter=1000,
        eta0=0.01,
        tol=1e-3,
        random_state=42
    )

    reference_perceptron.fit(X_train, y_train)

    reference_predictions = reference_perceptron.predict(X_test)

    reference_metrics = evaluate_model(
        y_test,
        reference_predictions
    )

    return {
        "custom_perceptron": {
            "model": custom_perceptron,
            "metrics": perceptron_metrics,
            "predictions": perceptron_predictions
        },
        "custom_logistic": {
            "model": custom_logistic,
            "metrics": logistic_metrics,
            "predictions": logistic_predictions
        },
        "reference_perceptron": {
            "model": reference_perceptron,
            "metrics": reference_metrics,
            "predictions": reference_predictions
        }
    }
