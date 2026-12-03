
"""
CampusBot AI - MLP Model Comparison

Compares:
1. Custom NumPy MLP.
2. Custom NumPy Logistic Regression.
3. Custom NumPy Perceptron.
4. Scikit-learn MLP reference.

Scikit-learn is used only as a reference implementation.
"""

import numpy as np

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.learning.mlp import MultiLayerPerceptron
from src.learning.logistic_regression import LogisticRegression
from src.learning.perceptron import Perceptron
from src.learning.evaluation import evaluate_model


def compare_mlp_models(X_train, X_test, y_train, y_test):
    """Train and compare four classification models."""

    results = {}

    # 1. Custom NumPy MLP.
    custom_mlp = MultiLayerPerceptron(
        hidden_units=8,
        learning_rate=0.01,
        epochs=3000,
        random_state=42
    )

    custom_mlp.fit(X_train, y_train)

    mlp_predictions = custom_mlp.predict(X_test)

    results["custom_mlp"] = {
        "model": custom_mlp,
        "metrics": evaluate_model(y_test, mlp_predictions),
        "predictions": mlp_predictions
    }

    # 2. Custom NumPy Logistic Regression.
    custom_logistic = LogisticRegression(
        learning_rate=0.05,
        epochs=3000
    )

    custom_logistic.fit(X_train, y_train)

    logistic_predictions = custom_logistic.predict(X_test)

    results["custom_logistic"] = {
        "model": custom_logistic,
        "metrics": evaluate_model(y_test, logistic_predictions),
        "predictions": logistic_predictions
    }

    # 3. Custom NumPy Perceptron.
    custom_perceptron = Perceptron(
        learning_rate=0.01,
        epochs=1000
    )

    custom_perceptron.fit(X_train, y_train)

    perceptron_predictions = custom_perceptron.predict(X_test)

    results["custom_perceptron"] = {
        "model": custom_perceptron,
        "metrics": evaluate_model(y_test, perceptron_predictions),
        "predictions": perceptron_predictions
    }

    # 4. Scikit-learn MLP reference.
    reference_mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(8,),
            activation="logistic",
            solver="adam",
            max_iter=3000,
            random_state=42,
            early_stopping=False
        )
    )

    reference_mlp.fit(X_train, y_train)

    reference_predictions = reference_mlp.predict(X_test)

    results["reference_mlp"] = {
        "model": reference_mlp,
        "metrics": evaluate_model(y_test, reference_predictions),
        "predictions": reference_predictions
    }

    return results
