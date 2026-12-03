
"""
CampusBot AI - Week 7 MLP Tests

Tests:
1. Network initialisation.
2. Sigmoid activation.
3. Forward propagation.
4. Backpropagation.
5. Training and loss reduction.
6. Binary predictions.
7. Prediction before training.
8. Input validation.
9. Numerical gradient checking.
10. Model persistence.
11. Model comparison.
12. Reproducible initialisation and training.
"""

import os
import tempfile

import numpy as np

from src.learning.mlp import MultiLayerPerceptron
from src.learning.gradient_check import check_gradients
from src.learning.mlp_persistence import save_mlp, load_mlp
from src.learning.mlp_comparison import compare_mlp_models


def create_sample_data():
    """Create a small binary classification dataset."""

    X = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [2.0, 0.0],
        [0.0, 2.0],
        [2.0, 2.0],
        [3.0, 3.0],
        [3.0, 0.0],
        [0.0, 3.0],
        [2.0, 3.0],
        [3.0, 2.0]
    ])

    y = np.array([
        0, 0, 0, 1, 1, 1,
        1, 1, 1, 1, 1, 1
    ])

    return X, y


def test_network_initialisation():
    """Check that the neural network is created correctly."""

    model = MultiLayerPerceptron(
        hidden_units=8,
        random_state=42
    )

    assert model.hidden_units == 8
    assert not model.is_trained
    assert model.weights_input_hidden is None

    print("PASS: MLP initialisation works.")


def test_sigmoid_activation():
    """Check sigmoid activation output."""

    values = np.array([-10.0, 0.0, 10.0])

    results = MultiLayerPerceptron.sigmoid(values)

    assert np.all(results >= 0)
    assert np.all(results <= 1)
    assert np.isclose(results[1], 0.5)

    print("PASS: Sigmoid activation produces valid probabilities.")


def test_forward_propagation():
    """Check that forward propagation produces valid outputs."""

    X, y = create_sample_data()

    model = MultiLayerPerceptron(
        hidden_units=4,
        epochs=10
    )

    model.fit(X, y)

    predictions, cache = model.forward_propagation(
        (X - model.mean) / model.std
    )

    assert predictions.shape == (len(X), 1)
    assert np.all(predictions >= 0)
    assert np.all(predictions <= 1)
    assert "hidden_activation" in cache

    print("PASS: Forward propagation works.")


def test_backpropagation():
    """Check that backpropagation returns valid gradients."""

    X, y = create_sample_data()

    model = MultiLayerPerceptron(
        hidden_units=4,
        epochs=10
    )

    model.fit(X, y)

    X_scaled = (X - model.mean) / model.std

    predictions, cache = model.forward_propagation(X_scaled)

    gradients = model.backward_propagation(y, cache)

    expected_names = {
        "weights_input_hidden",
        "bias_hidden",
        "weights_hidden_output",
        "bias_output"
    }

    assert set(gradients.keys()) == expected_names

    for gradient in gradients.values():
        assert np.all(np.isfinite(gradient))

    print("PASS: Backpropagation calculates valid gradients.")


def test_training_reduces_loss():
    """Check that training reduces binary cross-entropy loss."""

    X, y = create_sample_data()

    model = MultiLayerPerceptron(
        hidden_units=8,
        learning_rate=0.01,
        epochs=1000,
        random_state=42
    )

    model.fit(X, y)

    assert model.is_trained
    assert len(model.loss_history) == 1000
    assert model.loss_history[-1] < model.loss_history[0]

    print("PASS: Training reduces the network loss.")


def test_binary_predictions():
    """Check that the network produces binary predictions."""

    X, y = create_sample_data()

    model = MultiLayerPerceptron(
        hidden_units=8,
        epochs=100
    )

    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == y.shape
    assert set(np.unique(predictions)).issubset({0, 1})

    probabilities = model.predict_proba(X)

    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)

    print("PASS: MLP produces valid binary predictions.")


def test_prediction_before_training():
    """Ensure an untrained network cannot make predictions."""

    model = MultiLayerPerceptron()

    try:
        model.predict(np.array([[1.0, 2.0]]))
    except RuntimeError:
        print("PASS: Prediction is blocked before training.")
        return

    raise AssertionError("Prediction should be blocked.")


def test_input_validation():
    """Check invalid input rejection."""

    model = MultiLayerPerceptron()

    # Mismatched sample counts.
    try:
        model.fit(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            np.array([0])
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched samples were not rejected.")

    # Non-binary labels.
    try:
        model.fit(
            np.array([[1.0, 2.0], [3.0, 4.0]]),
            np.array([0, 2])
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Non-binary labels were not rejected.")

    print("PASS: Invalid training data is rejected.")


def test_constant_features():
    """Ensure constant features do not cause division errors."""

    X = np.array([
        [1.0, 5.0],
        [2.0, 5.0],
        [3.0, 5.0],
        [4.0, 5.0],
        [5.0, 5.0],
        [6.0, 5.0]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = MultiLayerPerceptron(
        hidden_units=4,
        epochs=100
    )

    model.fit(X, y)

    assert np.all(np.isfinite(model.std))
    assert model.std[1] == 1.0
    assert np.all(np.isfinite(model.predict_proba(X)))

    print("PASS: Constant features are handled correctly.")


def test_gradient_checking():
    """Verify backpropagation against numerical gradients."""

    X, y = create_sample_data()

    model = MultiLayerPerceptron(
        hidden_units=3,
        learning_rate=0.01,
        epochs=5,
        random_state=42
    )

    model.fit(X, y)

    result = check_gradients(
        model,
        X[:6],
        y[:6],
        epsilon=1e-5
    )

    assert result["passed"], (
        "Gradient checking failed: "
        f"{result['maximum_relative_difference']}"
    )

    print("PASS: Analytical gradients match numerical gradients.")


def test_model_persistence():
    """Check that saved and loaded models preserve predictions."""

    X, y = create_sample_data()

    model = MultiLayerPerceptron(
        hidden_units=5,
        epochs=100
    )

    model.fit(X, y)

    original_predictions = model.predict(X)
    original_probabilities = model.predict_proba(X)

    with tempfile.TemporaryDirectory() as temp_dir:

        model_path = os.path.join(
            temp_dir,
            "test_mlp_model.npz"
        )

        save_mlp(model, model_path)

        assert os.path.exists(model_path)

        loaded_model = load_mlp(model_path)

        loaded_predictions = loaded_model.predict(X)
        loaded_probabilities = loaded_model.predict_proba(X)

        assert np.array_equal(
            original_predictions,
            loaded_predictions
        )

        assert np.allclose(
            original_probabilities,
            loaded_probabilities
        )

    print("PASS: Saving and loading preserve MLP predictions.")


def test_untrained_model_persistence():
    """Ensure an untrained MLP cannot be saved."""

    model = MultiLayerPerceptron()

    with tempfile.TemporaryDirectory() as temp_dir:

        model_path = os.path.join(
            temp_dir,
            "untrained_mlp.npz"
        )

        try:
            save_mlp(model, model_path)
        except RuntimeError:
            print("PASS: Saving an untrained MLP is blocked.")
            return

    raise AssertionError("Untrained MLP should not be saved.")


def test_model_comparison():
    """Check that all four models can be compared."""

    X, y = create_sample_data()

    X_train = X[:8]
    X_test = X[8:]

    y_train = y[:8]
    y_test = y[8:]

    results = compare_mlp_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    expected_models = {
        "custom_mlp",
        "custom_logistic",
        "custom_perceptron",
        "reference_mlp"
    }

    assert set(results.keys()) == expected_models

    for result in results.values():

        assert len(result["predictions"]) == len(y_test)
        assert "accuracy" in result["metrics"]

    print("PASS: Four classification models can be compared.")


def test_reproducibility():
    """Check that identical seeds produce identical predictions."""

    X, y = create_sample_data()

    first_model = MultiLayerPerceptron(
        hidden_units=5,
        epochs=100,
        random_state=42
    )

    second_model = MultiLayerPerceptron(
        hidden_units=5,
        epochs=100,
        random_state=42
    )

    first_model.fit(X, y)
    second_model.fit(X, y)

    assert np.allclose(
        first_model.weights_input_hidden,
        second_model.weights_input_hidden
    )

    assert np.allclose(
        first_model.weights_hidden_output,
        second_model.weights_hidden_output
    )

    assert np.array_equal(
        first_model.predict(X),
        second_model.predict(X)
    )

    print("PASS: MLP training is reproducible.")


def main():

    print("\nCAMPUSBOT AI - WEEK 7 MLP TESTS")
    print("=" * 55)

    tests = [
        test_network_initialisation,
        test_sigmoid_activation,
        test_forward_propagation,
        test_backpropagation,
        test_training_reduces_loss,
        test_binary_predictions,
        test_prediction_before_training,
        test_input_validation,
        test_constant_features,
        test_gradient_checking,
        test_model_persistence,
        test_untrained_model_persistence,
        test_model_comparison,
        test_reproducibility
    ]

    passed = 0

    for test in tests:
        test()
        passed += 1

    print("\n" + "=" * 55)
    print(f"TESTS PASSED: {passed}/{len(tests)}")
    print("ALL WEEK 7 MLP TESTS COMPLETED!")


if __name__ == "__main__":
    main()
