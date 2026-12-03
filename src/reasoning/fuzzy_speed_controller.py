
"""
CampusBot AI - Fuzzy Logic Speed Controller

Implements a Mamdani fuzzy inference system from first principles.

Input:
    Distance to the nearest obstacle (0 to 10 cells)

Output:
    Robot speed (0% to 100%)

Methods:
    1. Fuzzification
    2. Rule evaluation
    3. Aggregation
    4. Centroid defuzzification
"""

import numpy as np


class FuzzySpeedController:
    """Controls robot speed using fuzzy logic."""

    def __init__(self):
        # Input universe: obstacle distance in grid cells.
        self.distance_range = np.linspace(0, 10, 1001)

        # Output universe: speed percentage.
        self.speed_range = np.linspace(0, 100, 1001)

    @staticmethod
    def triangular_membership(x, a, b, c):
        """Calculate triangular membership values."""

        if a == b and b == c:
            return 1.0 if x == a else 0.0

        if x < a or x > c:
            return 0.0

        if x == b:
            return 1.0

        if x < b:
            if a == b:
                return 1.0
            return (x - a) / (b - a)

        if b == c:
            return 1.0

        return (c - x) / (c - b)

    def fuzzify_distance(self, distance):
        """Convert a crisp distance into fuzzy membership values."""

        return {
            "very_close": self.triangular_membership(
                distance, 0, 0, 2
            ),
            "near": self.triangular_membership(
                distance, 1, 4, 7
            ),
            "far": self.triangular_membership(
                distance, 5, 10, 10
            )
        }

    def get_output_memberships(self):
        """Generate fuzzy output membership functions."""

        stop = np.array([
            self.triangular_membership(x, 0, 0, 20)
            for x in self.speed_range
        ])

        slow = np.array([
            self.triangular_membership(x, 10, 40, 70)
            for x in self.speed_range
        ])

        normal = np.array([
            self.triangular_membership(x, 60, 100, 100)
            for x in self.speed_range
        ])

        return {
            "stop": stop,
            "slow": slow,
            "normal": normal
        }

    def calculate_speed(self, distance, emergency_stop=False):
        """
        Calculate the robot's speed using fuzzy inference.

        Returns a speed percentage and the reasoning details.
        """

        if not isinstance(distance, (int, float, np.integer, np.floating)):
            raise TypeError("Distance must be a numeric value.")

        if not np.isfinite(distance) or not 0 <= distance <= 10:
            raise ValueError("Distance must be between 0 and 10 cells.")

        # An emergency stop always overrides fuzzy speed decisions.
        if emergency_stop:
            return {
                "speed": 0.0,
                "distance": float(distance),
                "memberships": {},
                "message": "Emergency stop active."
            }
        # Safety override: stop when an obstacle is one cell or closer.
        if distance <= 1:
            return {
                "speed": 0.0,
                "distance": float(distance),
                "memberships": self.fuzzify_distance(distance),
                "message": "Safety stop: obstacle is extremely close."
            }

        # 1. FUZZIFICATION
        memberships = self.fuzzify_distance(distance)

        # 2. RULE EVALUATION
        # IF very close THEN stop.
        # IF near THEN slow.
        # IF far THEN normal speed.

        output_memberships = self.get_output_memberships()

        stop_output = np.minimum(
            memberships["very_close"],
            output_memberships["stop"]
        )

        slow_output = np.minimum(
            memberships["near"],
            output_memberships["slow"]
        )

        normal_output = np.minimum(
            memberships["far"],
            output_memberships["normal"]
        )

        # 3. AGGREGATION
        aggregated_output = np.maximum.reduce([
            stop_output,
            slow_output,
            normal_output
        ])

        # 4. DEFUZZIFICATION using the centroid method.
        area = np.sum(aggregated_output)

        if area == 0:
            speed = 0.0
        else:
            speed = np.sum(
                self.speed_range * aggregated_output
            ) / area

        return {
            "speed": round(float(speed), 2),
            "distance": float(distance),
            "memberships": memberships,
            "message": "Fuzzy speed calculated successfully."
        }
