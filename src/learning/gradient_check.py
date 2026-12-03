
"""
CampusBot AI - Numerical Gradient Checking

Checks whether the gradients calculated by backpropagation
are close to numerical gradients calculated using finite differences.
"""

import numpy as np

from src.learning.mlp import MultiLayerPerceptron


def compute_numerical_gradient(model, X, y, epsilon=1e-5):
    """
    Calculate numerical gradients using finite differences.

    Formula:
    (Loss(parameter + epsilon) - Loss(parameter - epsilon))
    / (2 * epsilon)
    """

    if not model.is_trained:
        raise RuntimeError("Train and initialise the model first.")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if X.ndim != 2 or len(X) != len(y):
        raise ValueError("Invalid input shapes.")

    if epsilon <= 0:
        raise ValueError("Epsilon must be positive.")

    X_scaled = (X - model.mean) / model.std

    parameters = [
        "weights_input_hidden",
        "bias_hidden",
        "weights_hidden_output",
        "bias_output"
    ]

    numerical_gradients = {}

    for parameter_name in parameters:

        parameter = getattr(model, parameter_name)

        numerical_gradient = np.zeros_like(parameter)

        for index in np.ndindex(parameter.shape):

            original_value = parameter[index]

            # Calculate loss with parameter increased.
            parameter[index] = original_value + epsilon

            predictions_plus, _ = model.forward_propagation(
                X_scaled
            )

            loss_plus = model.binary_cross_entropy(
                y.reshape(-1, 1),
                predictions_plus
            )

            # Calculate loss with parameter decreased.
            parameter[index] = original_value - epsilon

            predictions_minus, _ = model.forward_propagation(
                X_scaled
            )

            loss_minus = model.binary_cross_entropy(
                y.reshape(-1, 1),
                predictions_minus
            )

            # Restore original parameter.
            parameter[index] = original_value

            numerical_gradient[index] = (
                loss_plus - loss_minus
            ) / (2 * epsilon)

        numerical_gradients[parameter_name] = numerical_gradient

    return numerical_gradients


def check_gradients(model, X, y, epsilon=1e-5):
    """
    Compare analytical and numerical gradients.

    Returns the relative difference for each parameter group.
    """

    if not model.is_trained:
        raise RuntimeError("Train and initialise the model first.")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    X_scaled = (X - model.mean) / model.std

    predictions, cache = model.forward_propagation(X_scaled)

    analytical_gradients = model.backward_propagation(
        y,
        cache
    )

    numerical_gradients = compute_numerical_gradient(
        model,
        X,
        y,
        epsilon
    )

    results = {}

    for name in analytical_gradients:

        analytical = analytical_gradients[name]
        numerical = numerical_gradients[name]

        difference = np.linalg.norm(
            analytical - numerical
        )

        denominator = (
            np.linalg.norm(analytical)
            + np.linalg.norm(numerical)
            + 1e-12
        )

        relative_difference = difference / denominator

        results[name] = float(relative_difference)

    return {
        "gradients": results,
        "maximum_relative_difference": max(results.values()),
        "passed": max(results.values()) < 1e-5
    }
