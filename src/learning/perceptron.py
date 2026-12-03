
"""
CampusBot AI - Perceptron Implementation

Implements a single artificial neuron using NumPy.

Features:
1. Step activation function.
2. Perceptron learning algorithm.
3. Weight and bias updates.
4. Training error tracking.
5. Convergence detection.
"""

import numpy as np


class Perceptron:
    """Single-layer binary Perceptron classifier."""

    def __init__(self, learning_rate=0.01, epochs=1000):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if epochs <= 0:
            raise ValueError("Epochs must be positive.")

        self.learning_rate = learning_rate
        self.epochs = epochs

        self.weights = None
        self.bias = 0.0

        self.mean = None
        self.std = None

        self.is_trained = False
        self.converged_ = False
        self.epochs_run_ = 0

        self.errors_history = []

    def step_function(self, values):
        """Convert weighted inputs into binary predictions."""
        return (np.asarray(values) >= 0).astype(int)

    def fit(self, X, y):
        """Train the Perceptron using the Perceptron learning rule."""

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
            raise ValueError("Training data must contain both classes.")

        # Standardise using training data only.
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)

        self.std[self.std == 0] = 1.0

        X_scaled = (X - self.mean) / self.std

        # Initialise weights and bias.
        self.weights = np.zeros(X.shape[1], dtype=float)
        self.bias = 0.0

        self.errors_history = []
        self.converged_ = False
        self.is_trained = False

        # Perceptron training.
        for epoch in range(self.epochs):
            errors = 0

            for index in range(len(X_scaled)):
                weighted_sum = (
                    np.dot(X_scaled[index], self.weights)
                    + self.bias
                )

                prediction = int(self.step_function(weighted_sum))

                error = y[index] - prediction

                if error != 0:
                    self.weights += (
                        self.learning_rate * error * X_scaled[index]
                    )

                    self.bias += self.learning_rate * error

                    errors += 1

            self.errors_history.append(errors)
            self.epochs_run_ = epoch + 1

            # Zero errors means the training samples are correctly
            # classified by the current decision boundary.
            if errors == 0:
                self.converged_ = True
                break

        self.is_trained = True

        return self

    def decision_function(self, X):
        """Calculate the weighted input before activation."""

        if not self.is_trained:
            raise RuntimeError("Train the Perceptron before prediction.")

        X = np.asarray(X, dtype=float)

        if X.ndim != 2 or X.shape[1] != len(self.weights):
            raise ValueError("Input features do not match the trained model.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")

        X_scaled = (X - self.mean) / self.std

        return np.dot(X_scaled, self.weights) + self.bias

    def predict(self, X):
        """Predict binary class labels."""

        scores = self.decision_function(X)

        return self.step_function(scores)

    def get_parameters(self):
        """Return the trained neuron parameters."""

        if not self.is_trained:
            raise RuntimeError("The Perceptron has not been trained.")

        return {
            "weights": self.weights.copy(),
            "bias": self.bias,
            "mean": self.mean.copy(),
            "std": self.std.copy(),
            "converged": self.converged_,
            "epochs_run": self.epochs_run_
        }
