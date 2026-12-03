
"""
CampusBot AI - MLP Model Persistence

Saves and loads trained Multi-Layer Perceptron models.
"""

import numpy as np

from src.learning.mlp import MultiLayerPerceptron


def save_mlp(model, filepath):
    """Save a trained MLP model to a compressed NumPy file."""

    if not model.is_trained:
        raise RuntimeError("Cannot save an untrained MLP.")

    np.savez_compressed(
        filepath,
        hidden_units=model.hidden_units,
        learning_rate=model.learning_rate,
        epochs=model.epochs,
        random_state=model.random_state,
        weights_input_hidden=model.weights_input_hidden,
        bias_hidden=model.bias_hidden,
        weights_hidden_output=model.weights_hidden_output,
        bias_output=model.bias_output,
        mean=model.mean,
        std=model.std,
        loss_history=np.array(model.loss_history)
    )


def load_mlp(filepath):
    """Load a saved MLP model."""

    with np.load(filepath) as saved_data:

        model = MultiLayerPerceptron(
            hidden_units=int(saved_data["hidden_units"]),
            learning_rate=float(saved_data["learning_rate"]),
            epochs=int(saved_data["epochs"]),
            random_state=int(saved_data["random_state"])
        )

        model.weights_input_hidden = (
            saved_data["weights_input_hidden"].copy()
        )

        model.bias_hidden = saved_data["bias_hidden"].copy()

        model.weights_hidden_output = (
            saved_data["weights_hidden_output"].copy()
        )

        model.bias_output = saved_data["bias_output"].copy()

        model.mean = saved_data["mean"].copy()
        model.std = saved_data["std"].copy()

        model.loss_history = (
            saved_data["loss_history"].tolist()
        )

        model.is_trained = True

    return model
