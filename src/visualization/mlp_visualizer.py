
"""
CampusBot AI - MLP Visualizer

Displays the neural network's training progress.
"""

import matplotlib.pyplot as plt


def plot_mlp_training_loss(model, save_path=None):
    """
    Plot training loss against training epochs.

    A decreasing loss generally indicates that the
    neural network is learning from the training data.
    """

    if not model.is_trained:
        raise RuntimeError(
            "Train the MLP before visualisation."
        )

    if not model.loss_history:
        raise RuntimeError(
            "No training history is available."
        )

    epochs = range(1, len(model.loss_history) + 1)

    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs,
        model.loss_history,
        label="MLP Training Loss"
    )

    plt.xlabel("Training Epoch")
    plt.ylabel("Binary Cross-Entropy Loss")
    plt.title("CampusBot AI - MLP Learning Progress")

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)

    plt.show()
