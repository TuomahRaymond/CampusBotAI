
"""
CampusBot AI - Perceptron Model Persistence

Saves and loads trained Perceptron parameters.
"""

import numpy as np

from src.learning.perceptron import Perceptron


def save_perceptron(model, filepath):
    """Save a trained Perceptron to a compressed NumPy file."""

    if not model.is_trained:
        raise RuntimeError("Cannot save an untrained Perceptron.")

    np.savez_compressed(
        filepath,
        weights=model.weights,
        bias=model.bias,
        mean=model.mean,
        std=model.std,
        learning_rate=model.learning_rate,
        epochs=model.epochs,
        converged=model.converged_,
        epochs_run=model.epochs_run_
    )


def load_perceptron(filepath):
    """Load a previously saved Perceptron."""

    with np.load(filepath) as saved_data:

        model = Perceptron(
            learning_rate=float(saved_data["learning_rate"]),
            epochs=int(saved_data["epochs"])
        )

        model.weights = saved_data["weights"].copy()
        model.bias = float(saved_data["bias"])
        model.mean = saved_data["mean"].copy()
        model.std = saved_data["std"].copy()

        model.converged_ = bool(saved_data["converged"])
        model.epochs_run_ = int(saved_data["epochs_run"])

        model.errors_history = []
        model.is_trained = True

    return model
