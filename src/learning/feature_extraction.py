
"""
CampusBot AI - Feature Extraction

Converts robot sensor information into numerical
features required by the safety prediction model.
"""

import numpy as np


FEATURE_NAMES = [
    "obstacle_distance",
    "terrain_cost",
    "side_clearance",
    "turn_angle"
]


def extract_features(
    sensor_data,
    terrain_cost,
    turn_angle=0
):
    """
    Extract machine-learning features from sensor readings.

    Args:
        sensor_data: Dictionary containing nearest_obstacles.
        terrain_cost: Cost of the proposed destination cell.
        turn_angle: Proposed turning angle in degrees.

    Returns:
        A NumPy feature array with four values.
    """

    if not isinstance(sensor_data, dict):
        raise ValueError("Sensor data must be a dictionary.")

    if not np.isfinite(terrain_cost) or terrain_cost <= 0:
        raise ValueError("Terrain cost must be positive and finite.")

    if not np.isfinite(turn_angle) or not 0 <= turn_angle <= 180:
        raise ValueError("Turn angle must be between 0 and 180.")

    nearest_obstacles = sensor_data.get(
        "nearest_obstacles",
        {}
    )

    if not isinstance(nearest_obstacles, dict):
        raise ValueError("Invalid nearest obstacle information.")

    # Read distances reported by the robot sensors.
    distances = []

    for reading in nearest_obstacles.values():

        if not isinstance(reading, dict):
            continue

        distance = reading.get("distance")

        if distance is not None and np.isfinite(distance):
            distances.append(float(distance))

    # Use the nearest detected obstacle.
    # Five cells is the current simulated sensor range.
    obstacle_distance = min(distances) if distances else 10.0

    # Calculate available space around the robot.
    side_clearance = min(
        obstacle_distance,
        5.0
    )

    features = np.array([
        obstacle_distance,
        terrain_cost,
        side_clearance,
        turn_angle
    ], dtype=float)

    return features
