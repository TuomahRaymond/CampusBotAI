
"""
CampusBot AI - Model Persistence

Saves and loads the trained NumPy logistic regression model.
"""

import numpy as np

from src.learning.logistic_regression import LogisticRegression


def save_model(model, filepath):
    """Save a trained model and its parameters."""

    if not model.is_trained:
        raise RuntimeError("Cannot save an untrained model.")

    np.savez_compressed(
        filepath,
        weights=model.weights,
        bias=model.bias,
        mean=model.mean,
        std=model.std,
        learning_rate=model.learning_rate,
        epochs=model.epochs,
        threshold=model.threshold
    )


def load_model(filepath):
    """Load a previously saved logistic regression model."""

    with np.load(filepath) as saved_data:

        model = LogisticRegression(
            learning_rate=float(saved_data["learning_rate"]),
            epochs=int(saved_data["epochs"]),
            threshold=float(saved_data["threshold"])
        )

        model.weights = saved_data["weights"].copy()
        model.bias = float(saved_data["bias"])
        model.mean = saved_data["mean"].copy()
        model.std = saved_data["std"].copy()

        model.is_trained = True

    return model
