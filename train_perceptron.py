
"""
CampusBot AI - Week 6 Perceptron Training

Loads the Week 5 dataset, assesses linear separability,
compares models, and saves the results.
"""

import os
import json
import numpy as np

from sklearn.model_selection import train_test_split

from src.learning.linear_separability import (
    assess_linear_separability
)

from src.learning.perceptron_comparison import (
    compare_perceptron_and_logistic
)

from src.learning.perceptron_persistence import save_perceptron

from src.visualization.perceptron_visualizer import (
    plot_perceptron_errors
)


def main():

    print("\nCAMPUSBOT AI - WEEK 6: ARTIFICIAL NEURON")
    print("=" * 55)

    os.makedirs("results", exist_ok=True)

    dataset_path = "data/processed/campusbot_safety_dataset.csv"

    dataset = np.genfromtxt(
        dataset_path,
        delimiter=",",
        skip_header=1
    )

    X = dataset[:, :-1]
    y = dataset[:, -1].astype(int)

    print("\nDATASET INFORMATION")
    print("-" * 30)
    print(f"Total samples: {len(X)}")
    print(f"Number of features: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nLINEAR SEPARABILITY ASSESSMENT")
    print("-" * 30)

    assessment = assess_linear_separability(
        X_train,
        y_train,
        learning_rate=0.01,
        epochs=1000
    )

    print(f"Training accuracy: {assessment['training_accuracy']:.4f}")
    print(f"Epochs completed: {assessment['epochs_run']}")
    print(f"Final training errors: {assessment['final_errors']}")

    if assessment["linearly_separable"]:
        print("Perceptron converged on the training data.")
    else:
        print("Perceptron did not converge within the selected epochs.")

    print("\nMODEL COMPARISON")
    print("-" * 30)

    results = compare_perceptron_and_logistic(
        X_train,
        X_test,
        y_train,
        y_test
    )

    for model_name, result in results.items():

        metrics = result["metrics"]

        print(f"\n{model_name.upper().replace('_', ' ')}")
        print(f"Accuracy:  {metrics['accuracy']:.4f}")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall:    {metrics['recall']:.4f}")
        print(f"F1-score:  {metrics['f1_score']:.4f}")

    # Save the custom Perceptron.
    perceptron = results["custom_perceptron"]["model"]

    save_perceptron(
        perceptron,
        "results/campusbot_perceptron_model.npz"
    )

    # Save comparison metrics.
    serialisable_results = {}

    for model_name, result in results.items():

        metrics = result["metrics"]

        serialisable_results[model_name] = {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "confusion_matrix": metrics["confusion_matrix"].tolist()
        }

    with open(
        "results/perceptron_comparison_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(serialisable_results, file, indent=4)

    # Save training error visualisation.
    plot_perceptron_errors(
        perceptron,
        save_path="results/perceptron_training_errors.png"
    )

    print("\nSAVED FILES")
    print("-" * 30)
    print("results/campusbot_perceptron_model.npz")
    print("results/perceptron_comparison_results.json")
    print("results/perceptron_training_errors.png")

    print("\nWEEK 6 TRAINING COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()
