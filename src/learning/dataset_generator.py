
"""
CampusBot AI - Dataset Generator

Generates reproducible synthetic sensor data for
training the logistic regression safety classifier.

Target:
1 = Safe movement
0 = Unsafe movement
"""

import numpy as np


FEATURE_NAMES = [
    "obstacle_distance",
    "terrain_cost",
    "side_clearance",
    "turn_angle"
]


def generate_safety_dataset(
    number_of_samples=2000,
    random_state=42
):
    """
    Generate simulated robot movement examples.

    Returns:
        X: Numerical feature matrix.
        y: Binary safety labels.
        feature_names: Names of the input features.
    """

    if number_of_samples <= 0:
        raise ValueError("Number of samples must be positive.")

    rng = np.random.default_rng(random_state)

    # Generate simulated sensor measurements.
    obstacle_distance = rng.uniform(
        0,
        10,
        number_of_samples
    )

    terrain_cost = rng.choice(
        [1.0, 2.5],
        size=number_of_samples,
        p=[0.75, 0.25]
    )

    side_clearance = rng.uniform(
        0,
        5,
        number_of_samples
    )

    turn_angle = rng.uniform(
        0,
        180,
        number_of_samples
    )

    # Scale measurements to comparable ranges.
    distance_score = obstacle_distance / 10

    clearance_score = side_clearance / 5

    turn_score = turn_angle / 180

    terrain_score = (terrain_cost - 1) / 1.5

    # Calculate an underlying safety score.
    # Higher obstacle distance and side clearance
    # improve safety.
    # Higher terrain cost and turn angle reduce safety.
    safety_score = (
        1.8 * distance_score
        + 1.2 * clearance_score
        - 0.8 * terrain_score
        - 0.7 * turn_score
        - 0.6
    )

    # Convert the safety score into a probability.
    safety_probability = 1 / (
        1 + np.exp(-safety_score)
    )

    # Generate binary labels using the probabilities.
    y = (
        rng.random(number_of_samples)
        < safety_probability
    ).astype(int)

    # Combine all features into one matrix.
    X = np.column_stack([
        obstacle_distance,
        terrain_cost,
        side_clearance,
        turn_angle
    ])

    return X, y, FEATURE_NAMES.copy()
