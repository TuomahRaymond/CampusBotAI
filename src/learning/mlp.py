
"""
CampusBot AI - Multi-Layer Perceptron

A neural network implemented from first principles using NumPy.

Architecture:
Input Layer -> Hidden Layer -> Output Layer

Features:
1. Forward propagation.
2. Backpropagation.
3. Binary cross-entropy loss.
4. Gradient descent.
5. Training-data standardisation.
6. Prediction and evaluation support.
"""

import numpy as np


class MultiLayerPerceptron:
    """A neural network with one hidden layer."""

    def __init__(
        self,
        hidden_units=8,
        learning_rate=0.01,
        epochs=3000,
        random_state=42
    ):
        if hidden_units < 1:
            raise ValueError("Hidden units must be at least 1.")

        if learning_rate <= 0:
            raise ValueError("Learning rate must be positive.")

        if epochs < 1:
            raise ValueError("Epochs must be at least 1.")

        self.hidden_units = hidden_units
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.random_state = random_state

        self.weights_input_hidden = None
        self.bias_hidden = None
        self.weights_hidden_output = None
        self.bias_output = None

        self.mean = None
        self.std = None

        self.loss_history = []
        self.is_trained = False

    @staticmethod
    def sigmoid(values):
        """Calculate sigmoid activation safely."""

        values = np.clip(values, -500, 500)

        return 1.0 / (1.0 + np.exp(-values))

    @staticmethod
    def binary_cross_entropy(y_true, probabilities):
        """Calculate binary cross-entropy loss."""

        epsilon = 1e-12

        probabilities = np.clip(
            probabilities,
            epsilon,
            1 - epsilon
        )

        loss = -np.mean(
            y_true * np.log(probabilities)
            + (1 - y_true) * np.log(1 - probabilities)
        )

        return float(loss)

    def _validate_training_data(self, X, y):
        """Validate training features and labels."""

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if y.ndim != 1:
            raise ValueError("y must be a one-dimensional array.")

        if len(X) != len(y):
            raise ValueError("X and y must contain equal sample counts.")

        if len(X) == 0:
            raise ValueError("Training data cannot be empty.")

        if X.shape[1] == 0:
            raise ValueError("At least one feature is required.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X contains invalid numerical values.")

        if not np.all(np.isfinite(y)):
            raise ValueError("y contains invalid numerical values.")

        if not np.all(np.isin(y, [0, 1])):
            raise ValueError("Labels must contain only 0 and 1.")

        if len(np.unique(y)) < 2:
            raise ValueError("Training data must contain both classes.")

        return X, y

    def _standardise_training_data(self, X):
        """Standardise features using training data only."""

        self.mean = np.mean(X, axis=0)
        self.std = np.std(X, axis=0)

        self.std[self.std == 0] = 1.0

        return (X - self.mean) / self.std

    def _initialise_parameters(self, number_of_features):
        """Initialise weights using Xavier-style initialisation."""

        rng = np.random.default_rng(self.random_state)

        input_limit = np.sqrt(
            6 / (number_of_features + self.hidden_units)
        )

        output_limit = np.sqrt(
            6 / (self.hidden_units + 1)
        )

        self.weights_input_hidden = rng.uniform(
            -input_limit,
            input_limit,
            size=(number_of_features, self.hidden_units)
        )

        self.bias_hidden = np.zeros((1, self.hidden_units))

        self.weights_hidden_output = rng.uniform(
            -output_limit,
            output_limit,
            size=(self.hidden_units, 1)
        )

        self.bias_output = np.zeros((1, 1))

    def forward_propagation(self, X):
        """Calculate the network's predictions."""

        hidden_linear = (
            X @ self.weights_input_hidden
            + self.bias_hidden
        )

        hidden_activation = self.sigmoid(hidden_linear)

        output_linear = (
            hidden_activation @ self.weights_hidden_output
            + self.bias_output
        )

        output_activation = self.sigmoid(output_linear)

        cache = {
            "input": X,
            "hidden_linear": hidden_linear,
            "hidden_activation": hidden_activation,
            "output_linear": output_linear,
            "output_activation": output_activation
        }

        return output_activation, cache

    def backward_propagation(self, y, cache):
        """Calculate gradients using the chain rule."""

        number_of_samples = len(y)

        y = y.reshape(-1, 1)

        output_activation = cache["output_activation"]
        hidden_activation = cache["hidden_activation"]
        X = cache["input"]

        # Output layer gradient.
        output_error = output_activation - y

        d_weights_hidden_output = (
            hidden_activation.T @ output_error
        ) / number_of_samples

        d_bias_output = (
            np.sum(output_error, axis=0, keepdims=True)
            / number_of_samples
        )

        # Hidden layer gradient.
        hidden_error = (
            output_error @ self.weights_hidden_output.T
        )

        hidden_delta = (
            hidden_error
            * hidden_activation
            * (1 - hidden_activation)
        )

        d_weights_input_hidden = (
            X.T @ hidden_delta
        ) / number_of_samples

        d_bias_hidden = (
            np.sum(hidden_delta, axis=0, keepdims=True)
            / number_of_samples
        )

        gradients = {
            "weights_input_hidden": d_weights_input_hidden,
            "bias_hidden": d_bias_hidden,
            "weights_hidden_output": d_weights_hidden_output,
            "bias_output": d_bias_output
        }

        return gradients

    def _update_parameters(self, gradients):
        """Update network parameters using gradient descent."""

        self.weights_input_hidden -= (
            self.learning_rate
            * gradients["weights_input_hidden"]
        )

        self.bias_hidden -= (
            self.learning_rate
            * gradients["bias_hidden"]
        )

        self.weights_hidden_output -= (
            self.learning_rate
            * gradients["weights_hidden_output"]
        )

        self.bias_output -= (
            self.learning_rate
            * gradients["bias_output"]
        )

    def fit(self, X, y):
        """Train the neural network."""

        X, y = self._validate_training_data(X, y)

        # Learn scaling values from training data only.
        X_scaled = self._standardise_training_data(X)

        # Initialise network parameters.
        self._initialise_parameters(X_scaled.shape[1])

        self.loss_history = []

        for epoch in range(self.epochs):

            # Step 1: Forward propagation.
            predictions, cache = self.forward_propagation(
                X_scaled
            )

            # Step 2: Calculate training loss.
            loss = self.binary_cross_entropy(
                y.reshape(-1, 1),
                predictions
            )

            self.loss_history.append(loss)

            # Step 3: Backpropagation.
            gradients = self.backward_propagation(
                y,
                cache
            )

            # Step 4: Update weights and biases.
            self._update_parameters(gradients)

        self.is_trained = True

        return self

    def _prepare_prediction_data(self, X):
        """Validate and standardise prediction data."""

        if not self.is_trained:
            raise RuntimeError(
                "Train the neural network before prediction."
            )

        X = np.asarray(X, dtype=float)

        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array.")

        if X.shape[1] != len(self.mean):
            raise ValueError("Unexpected number of input features.")

        if not np.all(np.isfinite(X)):
            raise ValueError("X contains invalid numerical values.")

        return (X - self.mean) / self.std

    def predict_proba(self, X):
        """Return predicted probabilities."""

        X_scaled = self._prepare_prediction_data(X)

        probabilities, _ = self.forward_propagation(X_scaled)

        return probabilities.ravel()

    def predict(self, X, threshold=0.5):
        """Return binary class predictions."""

        if not 0 < threshold < 1:
            raise ValueError("Threshold must be between 0 and 1.")

        probabilities = self.predict_proba(X)

        return (probabilities >= threshold).astype(int)

    def get_parameters(self):
        """Return trained network parameters."""

        if not self.is_trained:
            raise RuntimeError("The network has not been trained.")

        return {
            "weights_input_hidden": self.weights_input_hidden.copy(),
            "bias_hidden": self.bias_hidden.copy(),
            "weights_hidden_output": self.weights_hidden_output.copy(),
            "bias_output": self.bias_output.copy(),
            "mean": self.mean.copy(),
            "std": self.std.copy()
        }
