
"""
CampusBot AI - Logistic Regression Training

Main machine-learning training program.

Features:
1. Generate simulated sensor dataset.
2. Split data into training and testing sets.
3. Train NumPy logistic regression.
4. Compare with scikit-learn.
5. Evaluate classification performance.
6. Save the trained model.
7. Save dataset and evaluation results.
8. Display the training loss.
"""

import os

import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

from src.learning.dataset_generator import generate_safety_dataset
from src.learning.model_comparison import compare_models
from src.learning.model_persistence import save_model
from src.learning.results_manager import (
    save_dataset,
    save_evaluation_results
)


def main():

    print("\nCAMPUSBOT AI - MACHINE LEARNING")
    print("--------------------------------")

    # Define project output directories.
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    # Generate reproducible simulated sensor data.
    X, y, feature_names = generate_safety_dataset(
        number_of_samples=2000,
        random_state=42
    )

    print("Dataset generated successfully.")
    print("Number of samples:", len(X))
    print("Number of features:", X.shape[1])
    print("Features:", feature_names)

    print("\nDATASET CLASS DISTRIBUTION")
    print("--------------------------")
    print("Unsafe movements:", int(np.sum(y == 0)))
    print("Safe movements:", int(np.sum(y == 1)))

    # Save the complete generated dataset.
    save_dataset(
        X,
        y,
        feature_names,
        "data/processed/campusbot_safety_dataset.csv"
    )

    # Split the data without leaking test information.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nDATASET SPLIT")
    print("-------------")
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Train and compare both models.
    results = compare_models(
        X_train,
        X_test,
        y_train,
        y_test
    )

    custom = results["custom_model"]
    reference = results["reference_model"]

    # Display model evaluation.
    print("\nMODEL PERFORMANCE")
    print("-----------------")

    for model_name, result in [
        ("CampusBot NumPy Model", custom),
        ("Scikit-learn Reference", reference)
    ]:

        metrics = result["metrics"]

        print("\n" + model_name)

        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-score:  {metrics['f1_score']:.4f}")

        print("Confusion matrix:")
        print(metrics["confusion_matrix"])

    # Save the trained NumPy model.
    save_model(
        custom["model"],
        "results/campusbot_logistic_model.npz"
    )

    # Save evaluation results.
    save_evaluation_results(
        results,
        "results/logistic_regression_results.json"
    )

    # Display training information.
    model = custom["model"]

    print("\nTRAINING INFORMATION")
    print("--------------------")
    print("Learning rate:", model.learning_rate)
    print("Training epochs:", model.epochs)
    print("Initial loss:", f"{model.loss_history[0]:.4f}")
    print("Final loss:", f"{model.loss_history[-1]:.4f}")

    # Plot training loss.
    plt.figure(figsize=(9, 5))

    plt.plot(
        model.loss_history,
        label="Training loss"
    )

    plt.xlabel("Training epoch")
    plt.ylabel("Binary cross-entropy loss")
    plt.title("CampusBot AI - Logistic Regression Training")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig("results/logistic_regression_loss.png")
    plt.show()

    # Demonstrate a hypothetical movement prediction.
    sample = np.array([
        [8.0, 1.0, 4.0, 30.0]
    ])

    probability = model.predict_proba(sample)[0]
    prediction = model.predict(sample)[0]

    print("\nSAMPLE MOVEMENT PREDICTION")
    print("--------------------------")
    print("Obstacle distance: 8 cells")
    print("Terrain cost: 1.0")
    print("Side clearance: 4 cells")
    print("Turn angle: 30 degrees")

    print(f"Predicted safe probability: {probability:.4f}")

    print(
        "Prediction:",
        "SAFE" if prediction == 1 else "UNSAFE"
    )

    print("\nFILES SAVED")
    print("-----------")
    print("data/processed/campusbot_safety_dataset.csv")
    print("results/campusbot_logistic_model.npz")
    print("results/logistic_regression_results.json")
    print("results/logistic_regression_loss.png")

    print("\nMACHINE LEARNING TRAINING COMPLETED!")


if __name__ == "__main__":
    main()
