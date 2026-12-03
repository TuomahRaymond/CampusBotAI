
"""
CampusBot AI - Week 7: Multi-Layer Perceptron Training

This script:
1. Loads the CampusBot safety dataset.
2. Splits data into training and testing sets.
3. Trains and compares four models.
4. Performs numerical gradient checking.
5. Saves the trained MLP.
6. Saves evaluation results and training visualisation.
"""

import os
import json

import numpy as np

from sklearn.model_selection import train_test_split

from src.learning.mlp_comparison import compare_mlp_models
from src.learning.gradient_check import check_gradients
from src.learning.mlp_persistence import save_mlp
from src.visualization.mlp_visualizer import plot_mlp_training_loss


def main():

    print("\nCAMPUSBOT AI - WEEK 7: NEURAL NETWORK")
    print("=" * 60)

    # Create results directory if it does not exist.
    os.makedirs("results", exist_ok=True)

    # --------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------

    dataset_path = (
        "data/processed/campusbot_safety_dataset.csv"
    )

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    dataset = np.genfromtxt(
        dataset_path,
        delimiter=",",
        skip_header=1
    )

    if dataset.ndim != 2 or dataset.shape[1] < 2:
        raise ValueError("The dataset has an invalid structure.")

    if not np.all(np.isfinite(dataset)):
        raise ValueError("The dataset contains invalid values.")

    X = dataset[:, :-1]
    y = dataset[:, -1].astype(int)

    print("\nDATASET INFORMATION")
    print("-" * 40)

    print(f"Total samples: {len(X)}")
    print(f"Number of features: {X.shape[1]}")

    # --------------------------------------------------
    # 2. SPLIT DATASET
    # --------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\nDATASET SPLIT")
    print("-" * 40)

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # --------------------------------------------------
    # 3. TRAIN AND COMPARE MODELS
    # --------------------------------------------------

    print("\nTRAINING AND MODEL COMPARISON")
    print("-" * 40)

    results = compare_mlp_models(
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

    # --------------------------------------------------
    # 4. NUMERICAL GRADIENT CHECKING
    # --------------------------------------------------

    print("\nGRADIENT CHECKING")
    print("-" * 40)

    custom_mlp = results["custom_mlp"]["model"]

    # Use a small subset to make numerical checking efficient.
    gradient_result = check_gradients(
        custom_mlp,
        X_train[:8],
        y_train[:8]
    )

    for parameter, difference in gradient_result["gradients"].items():

        print(
            f"{parameter}: "
            f"{difference:.10f}"
        )

    print(
        "Maximum relative difference: "
        f"{gradient_result['maximum_relative_difference']:.10f}"
    )

    if gradient_result["passed"]:
        print("Gradient checking PASSED.")
    else:
        print("Gradient checking FAILED. Review backpropagation.")

    # --------------------------------------------------
    # 5. SAVE TRAINED MLP
    # --------------------------------------------------

    model_path = "results/campusbot_mlp_model.npz"

    save_mlp(custom_mlp, model_path)

    print("\nMODEL SAVED")
    print("-" * 40)

    print(model_path)

    # --------------------------------------------------
    # 6. SAVE TRAINING LOSS GRAPH
    # --------------------------------------------------

    graph_path = "results/mlp_training_loss.png"

    plot_mlp_training_loss(
        custom_mlp,
        save_path=graph_path
    )

    print("\nTRAINING GRAPH SAVED")
    print("-" * 40)

    print(graph_path)

    # --------------------------------------------------
    # 7. SAVE EVALUATION RESULTS
    # --------------------------------------------------

    comparison_results = {}

    for model_name, result in results.items():

        metrics = result["metrics"]

        comparison_results[model_name] = {}

        for metric_name, metric_value in metrics.items():

            if isinstance(metric_value, np.ndarray):
                metric_value = metric_value.tolist()

            elif isinstance(metric_value, np.generic):
                metric_value = metric_value.item()

            comparison_results[model_name][metric_name] = (
                metric_value
            )

    report = {
        "dataset_samples": int(len(X)),
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "number_of_features": int(X.shape[1]),
        "gradient_check": {
            "passed": bool(gradient_result["passed"]),
            "maximum_relative_difference": float(
                gradient_result["maximum_relative_difference"]
            ),
            "parameter_differences": gradient_result["gradients"]
        },
        "model_comparison": comparison_results
    }

    report_path = (
        "results/mlp_comparison_results.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nRESULTS SAVED")
    print("-" * 40)

    print(report_path)

    print("\nWEEK 7 TRAINING COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
