
"""
CampusBot AI - Results Manager

Saves model evaluation results and generated datasets.
"""

import json
import os

import numpy as np


def save_dataset(X, y, feature_names, filepath):
    """Save the generated dataset as a CSV file."""

    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    data = np.column_stack((X, y))

    header = ",".join(feature_names + ["safe_movement"])

    np.savetxt(
        filepath,
        data,
        delimiter=",",
        header=header,
        comments="",
        fmt="%.6f"
    )


def save_evaluation_results(results, filepath):
    """Save evaluation metrics in JSON format."""

    os.makedirs(os.path.dirname(filepath), exist_ok=True)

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

    with open(filepath, "w", encoding="utf-8") as file:
        json.dump(
            serialisable_results,
            file,
            indent=4
        )
