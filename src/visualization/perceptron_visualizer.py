
"""
CampusBot AI - Perceptron Training Visualizer

Displays how classification errors change during training.
"""

import matplotlib.pyplot as plt


def plot_perceptron_errors(perceptron, save_path=None):
    """Plot Perceptron training errors across epochs."""

    if not perceptron.is_trained:
        raise RuntimeError("Train the Perceptron before visualization.")

    epochs = range(1, len(perceptron.errors_history) + 1)

    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs,
        perceptron.errors_history,
        marker="o",
        markersize=3,
        label="Training errors"
    )

    plt.xlabel("Training Epoch")
    plt.ylabel("Number of Misclassified Samples")
    plt.title("CampusBot AI - Perceptron Learning Progress")

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()
