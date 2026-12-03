
"""
CampusBot AI - Logistic Regression

Implements binary logistic regression from first principles
using NumPy and gradient descent.

Purpose:
Predict whether a proposed robot movement is safe.

The implementation includes:
1. Feature standardisation.
2. Sigmoid activation.
3. Binary cross-entropy loss.
4. Gradient descent.
5. Probability prediction.
6. Binary classification.
"""

import numpy as np


class LogisticRegression:
    """Binary logistic regression implemented using NumPy."""

    def __init__(
        self,
        learning_rate=0.01,
        epochs=1000,
        threshold=0.5
    ):
        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if epochs <= 0:
            raise ValueError("Epochs must be positive.")

        if not 0 < threshold < 1:
            raise ValueError("Threshold must be between 0 and 1.")

        self.learning_rate = learning_rate
        self.epochs = epochs
        self.threshold = threshold

        self.weights = None
        self.bias = 0.0

        self.mean = None
        self.std = None

        self.loss_history = []
        self.is_trained = False

    def _sigmoid(self, z):
        """Convert linear outputs into probabilities."""

        z = np.clip(z, -500, 500)

        return 1 / (1 + np.exp(-z))

    def _standardise(self, X):
        """Standardise features using training-set statistics."""

        return (X - self.mean) / self.std

    def fit(self, X, y):
        """
        Train the model using gradient descent.

        X: Feature matrix of shape (samples, features).
        y: Binary labels containing 0 or 1.
        """

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if len(X) != len(y):
            raise ValueError("X and y must have equal sample counts.")

        if len(X) == 0:
            raise ValueError("Training data cannot be empty.")

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("Training data must contain finite values.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Labels must contain only 0 and 1.")

        # Calculate scaling statistics from training data only.
        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)

        # Prevent division by zero for constant features.
        self.std[self.std == 0] = 1.0

        X_scaled = self._standardise(X)

        number_of_samples, number_of_features = X_scaled.shape

        # Initialise model parameters.
        self.weights = np.zeros(number_of_features)
        self.bias = 0.0

        self.loss_history = []

        # Gradient descent training.
        for epoch in range(self.epochs):

            # Forward propagation.
            linear_output = np.dot(X_scaled, self.weights) + self.bias

            predictions = self._sigmoid(linear_output)

            # Calculate binary cross-entropy loss.
            epsilon = 1e-15

            predictions = np.clip(
                predictions,
                epsilon,
                1 - epsilon
            )

            loss = -np.mean(
                y * np.log(predictions)
                + (1 - y) * np.log(1 - predictions)
            )

            self.loss_history.append(float(loss))

            # Calculate gradients.
            error = predictions - y

            weight_gradient = (
                np.dot(X_scaled.T, error) / number_of_samples
            )

            bias_gradient = np.mean(error)

            # Update parameters.
            self.weights -= (
                self.learning_rate * weight_gradient
            )

            self.bias -= (
                self.learning_rate * bias_gradient
            )

        self.is_trained = True

        return self

    def predict_proba(self, X):
        """Return the probability of a safe movement."""

        if not self.is_trained:
            raise RuntimeError("Train the model before prediction.")

        X = np.asarray(X, dtype=float)

        if X.ndim == 1:
            X = X.reshape(1, -1)

        if X.ndim != 2:
            raise ValueError("X must be a one- or two-dimensional array.")

        if X.shape[1] != len(self.weights):
            raise ValueError("Input feature count does not match training.")

        if not np.all(np.isfinite(X)):
            raise ValueError("Prediction data must contain finite values.")

        X_scaled = self._standardise(X)

        linear_output = np.dot(X_scaled, self.weights) + self.bias

        return self._sigmoid(linear_output)

    def predict(self, X):
        """Predict safe (1) or unsafe (0) movement."""

        probabilities = self.predict_proba(X)

        return (probabilities >= self.threshold).astype(int)

    def get_parameters(self):
        """Return learned model parameters."""

        if not self.is_trained:
            raise RuntimeError("The model has not been trained.")

        return {
            "weights": self.weights.copy(),
            "bias": float(self.bias),
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "threshold": self.threshold
        }
