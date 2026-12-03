
"""
CampusBot AI - Week 5 Comprehensive Tests

Tests:
1. Synthetic dataset generation.
2. Sensor feature extraction.
3. Logistic regression training and prediction.
4. Model evaluation.
5. Custom model versus scikit-learn comparison.
6. Model saving and loading.
"""

import os
import tempfile
import numpy as np

from src.learning.dataset_generator import generate_safety_dataset
from src.learning.feature_extraction import extract_features
from src.learning.logistic_regression import LogisticRegression
from src.learning.evaluation import evaluate_model
from src.learning.model_comparison import compare_models
from src.learning.model_persistence import save_model, load_model


def test_dataset_generation():
    X, y, feature_names = generate_safety_dataset(
        number_of_samples=2000,
        random_state=42
    )

    assert X.shape == (2000, 4)
    assert y.shape == (2000,)
    assert len(feature_names) == 4
    assert np.all(np.isfinite(X))
    assert set(np.unique(y)).issubset({0, 1})
    assert len(np.unique(y)) == 2

    # Same random seed should produce the same dataset.
    X_again, y_again, _ = generate_safety_dataset(
        number_of_samples=2000,
        random_state=42
    )

    assert np.array_equal(X, X_again)
    assert np.array_equal(y, y_again)

    print("PASS: Dataset generation and reproducibility work.")


def test_feature_extraction():
    sensor_data = {
        "nearest_obstacles": {
            "UP": {"distance": 3},
            "DOWN": {"distance": 5},
            "LEFT": {"distance": 2},
            "RIGHT": {"distance": None}
        }
    }

    features = extract_features(
        sensor_data,
        terrain_cost=1.0,
        turn_angle=45
    )

    assert features.shape == (4,)
    assert features[0] == 2.0
    assert features[1] == 1.0
    assert features[2] == 2.0
    assert features[3] == 45.0

    print("PASS: Sensor feature extraction works.")


def test_logistic_regression_training():
    # A simple dataset with a learnable relationship.
    X = np.array([
        [1.0, 1.0],
        [2.0, 1.0],
        [3.0, 1.0],
        [4.0, 1.0],
        [6.0, 1.0],
        [7.0, 1.0],
        [8.0, 1.0],
        [9.0, 1.0]
    ])

    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=3000
    )

    model.fit(X, y)

    probabilities = model.predict_proba(X)
    predictions = model.predict(X)

    assert probabilities.shape == (8,)
    assert predictions.shape == (8,)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)
    assert set(np.unique(predictions)).issubset({0, 1})
    assert model.is_trained

    # The model should learn this clearly separable dataset.
    assert np.mean(predictions == y) >= 0.875

    print("PASS: Logistic regression trains and predicts correctly.")


def test_training_loss_decreases():
    X = np.array([
        [1.0], [2.0], [3.0], [4.0],
        [6.0], [7.0], [8.0], [9.0]
    ])

    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=1000
    )

    model.fit(X, y)

    assert len(model.loss_history) > 1
    assert model.loss_history[-1] < model.loss_history[0]

    print("PASS: Gradient descent reduces training loss.")


def test_prediction_before_training():
    model = LogisticRegression()

    try:
        model.predict(np.array([[1.0, 2.0]]))
    except RuntimeError:
        print("PASS: Prediction is blocked before model training.")
        return

    raise AssertionError("An untrained model should not make predictions.")


def test_model_evaluation():
    actual = np.array([1, 1, 0, 0, 1, 0])
    predicted = np.array([1, 0, 0, 0, 1, 1])

    results = evaluate_model(actual, predicted)

    assert results["accuracy"] == 4 / 6
    assert results["precision"] == 2 / 3
    assert results["recall"] == 2 / 3
    assert results["f1_score"] == 2 / 3

    expected_matrix = np.array([
        [2, 1],
        [1, 2]
    ])

    assert np.array_equal(
        results["confusion_matrix"],
        expected_matrix
    )

    print("PASS: Evaluation metrics and confusion matrix work.")


def test_model_comparison():
    X, y, _ = generate_safety_dataset(
        number_of_samples=1000,
        random_state=42
    )

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    results = compare_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Check the actual dictionary keys returned by our implementation.
    assert "custom_model" in results
    assert "reference_model" in results

    # Check the custom model results.
    assert "metrics" in results["custom_model"]
    assert "accuracy" in results["custom_model"]["metrics"]

    # Check the reference model results.
    assert "metrics" in results["reference_model"]
    assert "accuracy" in results["reference_model"]["metrics"]

    print("PASS: Custom and scikit-learn models can be compared.")



def main():
    print("\nCAMPUSBOT AI - WEEK 5 TESTS")
    print("=" * 55)

    test_dataset_generation()
    test_feature_extraction()
    test_logistic_regression_training()
    test_training_loss_decreases()
    test_prediction_before_training()
    test_model_evaluation()
    test_model_comparison()
    test_model_persistence()

    print("=" * 55)
    print("ALL WEEK 5 TESTS COMPLETED SUCCESSFULLY!")

def test_model_persistence():
    X = np.array([
        [1.0, 2.0],
        [2.0, 3.0],
        [3.0, 4.0],
        [7.0, 8.0],
        [8.0, 9.0],
        [9.0, 10.0]
    ])

    y = np.array([0, 0, 0, 1, 1, 1])

    model = LogisticRegression(
        learning_rate=0.1,
        epochs=2000
    )

    model.fit(X, y)

    original_predictions = model.predict_proba(X)

    with tempfile.TemporaryDirectory() as temporary_folder:
        model_path = os.path.join(
            temporary_folder,
            "test_model.npz"
        )

        save_model(model, model_path)

        loaded_model = load_model(model_path)

        loaded_predictions = loaded_model.predict_proba(X)

        assert loaded_model.is_trained

        assert np.allclose(
            original_predictions,
            loaded_predictions
        )

    print("PASS: Model saving and loading preserve predictions.")



if __name__ == "__main__":
    main()
