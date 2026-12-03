
"""
CampusBot AI - Linear Separability Assessment

Checks whether a binary dataset is linearly separable
by training a Perceptron and examining convergence.
"""

import numpy as np

from src.learning.perceptron import Perceptron


def assess_linear_separability(
    X,
    y,
    learning_rate=0.01,
    epochs=1000
):
    """
    Assess whether a dataset appears linearly separable.

    The assessment uses a Perceptron trained on the supplied
    dataset. Convergence means every training sample was
    classified correctly.
    """

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D array.")

    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("X and y must have matching sample counts.")

    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values.")

    if not np.all(np.isin(y, [0, 1])):
        raise ValueError("Labels must contain only 0 and 1.")

    if len(np.unique(y)) != 2:
        raise ValueError("Both binary classes must be present.")

    model = Perceptron(
        learning_rate=learning_rate,
        epochs=epochs
    )

    model.fit(X, y)

    predictions = model.predict(X)

    training_accuracy = float(np.mean(predictions == y))

    return {
        "linearly_separable": model.converged_,
        "converged": model.converged_,
        "training_accuracy": training_accuracy,
        "epochs_run": model.epochs_run_,
        "final_errors": model.errors_history[-1],
        "model": model
    }
