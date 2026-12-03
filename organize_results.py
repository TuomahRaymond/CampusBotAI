"""
CampusBot AI - Results Organiser

Copies generated experimental artefacts into labelled subfolders.
Original files are preserved in results/ (nothing is deleted).
Run from the CampusBotAI project root:
    python organize_results.py
"""

from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

GROUPS = {
    "delivery_evaluation": [
        "delivery_evaluation.csv",
        "delivery_evaluation_summary.json",
        "delivery_success_rate.png",
        "delivery_path_cost.png",
        "delivery_replanning.png",
        "delivery_movements.png",
        "delivery_safety_stops.png",
        "dynamic_obstacle_replanning.png",
    ],
    "logistic_regression": [
        "campusbot_logistic_model.npz",
        "logistic_regression_results.json",
        "logistic_regression_loss.png",
    ],
    "perceptron": [
        "campusbot_perceptron_model.npz",
        "perceptron_comparison_results.json",
        "perceptron_training_errors.png",
    ],
    "mlp": [
        "campusbot_mlp_model.npz",
        "mlp_comparison_results.json",
        "mlp_training_loss.png",
    ],
}

def main():
    if not RESULTS.exists():
        raise FileNotFoundError(
            f"Results directory not found: {RESULTS}"
        )

    copied = 0
    missing = []

    for folder_name, filenames in GROUPS.items():
        destination = RESULTS / folder_name
        destination.mkdir(parents=True, exist_ok=True)

        for filename in filenames:
            source = RESULTS / filename
            if source.is_file():
                shutil.copy2(source, destination / filename)
                copied += 1
            else:
                missing.append(filename)

    print(f"Results organisation complete. Files copied: {copied}")
    print("Original files were preserved.")
    if missing:
        print("\nFiles not found (this is OK if an experiment was not run):")
        for filename in missing:
            print(f" - {filename}")
    print("\nCreated/updated folders:")
    for folder_name in GROUPS:
        print(f" - results/{folder_name}/")

if __name__ == "__main__":
    main()
