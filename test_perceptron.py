
"""
CampusBot AI - Week 6 Perceptron Tests

Tests:
1. Perceptron training and prediction.
2. Learning on linearly separable data.
3. Behaviour on XOR data.
4. Input validation.
5. Comparison with logistic regression and scikit-learn.
6. Saving and loading a trained model.
7. Perceptron error visualisation.
"""

import os
import tempfile

import matplotlib
matplotlib.use("Agg")

import numpy as np

from src.learning.perceptron import Perceptron
from src.learning.linear_separability import assess_linear_separability
from src.learning.perceptron_comparison import compare_perceptron_and_logistic
from src.learning.perceptron_persistence import (
    save_perceptron,
    load_perceptron
)
from src.visualization.perceptron_visualizer import plot_perceptron_errors


def test_perceptron_training():
    """Test whether the Perceptron learns the AND logic gate."""

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    y = np.array([0, 0, 0, 1])

    model = Perceptron(learning_rate=0.01, epochs=1000)
    model.fit(X, y)

    predictions = model.predict(X)

    assert model.is_trained
    assert predictions.shape == y.shape
    assert np.array_equal(predictions, y)
    assert model.converged_

    print("PASS: Perceptron learns the AND logic gate.")


def test_perceptron_prediction():
    """Test prediction output and class values."""

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    y = np.array([0, 0, 0, 1])

    model = Perceptron(learning_rate=0.01, epochs=1000)
    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(X)
    assert set(np.unique(predictions)).issubset({0, 1})

    print("PASS: Perceptron produces valid binary predictions.")


def test_linear_separability():
    """Test whether the assessment recognises linearly separable data."""

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    y = np.array([0, 0, 0, 1])

    result = assess_linear_separability(
        X,
        y,
        learning_rate=0.01,
        epochs=1000
    )

    assert result["converged"]
    assert result["linearly_separable"]
    assert result["training_accuracy"] == 1.0

    print("PASS: Linearly separable data is correctly identified.")


def test_xor_non_convergence():
    """Check that a single-layer Perceptron does not learn XOR."""

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    y = np.array([0, 1, 1, 0])

    model = Perceptron(learning_rate=0.01, epochs=200)
    model.fit(X, y)

    assert not model.converged_

    print("PASS: Single-layer Perceptron does not converge on XOR data.")


def test_prediction_before_training():
    """Ensure predictions cannot be made before training."""

    model = Perceptron()

    try:
        model.predict(np.array([[1, 2]], dtype=float))
    except RuntimeError:
        print("PASS: Prediction is blocked before training.")
        return

    raise AssertionError("Prediction should fail before training.")


def test_input_validation():
    """Test rejection of invalid training data."""

    model = Perceptron()

    # Test mismatched sample counts.
    try:
        model.fit(
            np.array([[1, 2], [3, 4]], dtype=float),
            np.array([0])
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched sample counts should be rejected.")

    # Test labels outside the binary range.
    try:
        model.fit(
            np.array([[1, 2], [3, 4]], dtype=float),
            np.array([0, 2])
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Non-binary labels should be rejected.")

    print("PASS: Invalid training data is rejected.")


def test_constant_feature():
    """Check that constant features do not cause division errors."""

    X = np.array([
        [0, 5],
        [0, 5],
        [1, 5],
        [1, 5]
    ], dtype=float)

    y = np.array([0, 0, 1, 1])

    model = Perceptron(learning_rate=0.01, epochs=1000)
    model.fit(X, y)

    predictions = model.predict(X)

    assert np.all(np.isfinite(predictions))
    assert np.array_equal(predictions, y)

    print("PASS: Constant features are handled correctly.")


def test_model_comparison():
    """Compare custom Perceptron, logistic regression and reference model."""

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1],
        [2, 0],
        [0, 2],
        [2, 2],
        [3, 3],
        [3, 0],
        [0, 3]
    ], dtype=float)

    y = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])

    X_train = X[:8]
    X_test = X[8:]
    y_train = y[:8]
    y_test = y[8:]

    results = compare_perceptron_and_logistic(
        X_train,
        X_test,
        y_train,
        y_test
    )

    expected_keys = {
        "custom_perceptron",
        "custom_logistic",
        "reference_perceptron"
    }

    assert set(results.keys()) == expected_keys

    for result in results.values():
        assert len(result["predictions"]) == len(y_test)
        assert "accuracy" in result["metrics"]

    print("PASS: All three models can be compared.")


def test_model_persistence():
    """Test saving and loading a trained Perceptron."""

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    y = np.array([0, 0, 0, 1])

    model = Perceptron(learning_rate=0.01, epochs=1000)
    model.fit(X, y)

    original_predictions = model.predict(X)

    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = os.path.join(
            temp_dir,
            "test_perceptron_model.npz"
        )

        save_perceptron(model, model_path)

        assert os.path.exists(model_path)

        loaded_model = load_perceptron(model_path)
        loaded_predictions = loaded_model.predict(X)

        assert np.array_equal(
            original_predictions,
            loaded_predictions
        )

    print("PASS: Saving and loading preserve model predictions.")


def test_untrained_model_persistence():
    """Ensure an untrained model cannot be saved."""

    model = Perceptron()

    with tempfile.TemporaryDirectory() as temp_dir:
        model_path = os.path.join(
            temp_dir,
            "untrained_model.npz"
        )

        try:
            save_perceptron(model, model_path)
        except RuntimeError:
            print("PASS: Saving an untrained model is blocked.")
            return

    raise AssertionError("An untrained model should not be saved.")


def test_perceptron_visualization():
    """Test generation of the Perceptron training error graph."""

    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ], dtype=float)

    y = np.array([0, 0, 0, 1])

    model = Perceptron(learning_rate=0.01, epochs=1000)
    model.fit(X, y)

    with tempfile.TemporaryDirectory() as temp_dir:
        image_path = os.path.join(
            temp_dir,
            "perceptron_errors.png"
        )

        plot_perceptron_errors(model, save_path=image_path)

        assert os.path.exists(image_path)
        assert os.path.getsize(image_path) > 0

    import matplotlib.pyplot as plt
    plt.close("all")

    print("PASS: Perceptron training error graph is generated.")


def main():
    print("\nCAMPUSBOT AI - WEEK 6 PERCEPTRON TESTS")
    print("=" * 50)

    tests = [
        test_perceptron_training,
        test_perceptron_prediction,
        test_linear_separability,
        test_xor_non_convergence,
        test_prediction_before_training,
        test_input_validation,
        test_constant_feature,
        test_model_comparison,
        test_model_persistence,
        test_untrained_model_persistence,
        test_perceptron_visualization
    ]

    passed = 0

    for test in tests:
        test()
        passed += 1

    print("\n" + "=" * 50)
    print(f"TESTS PASSED: {passed}/{len(tests)}")
    print("ALL WEEK 6 PERCEPTRON TESTS COMPLETED!")


if __name__ == "__main__":
    main()
