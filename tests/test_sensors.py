
"""
CampusBot AI - Sensor Tests

Tests the robot's simulated environmental sensors.
"""

from src.simulation.campus import Campus
from src.agent.sensors import RobotSensors


def test_four_direction_detection():
    campus = Campus()
    sensors = RobotSensors(campus)

    readings = sensors.sense_all_directions((1, 1))

    assert len(readings) == 4

    assert readings["UP"]["terrain"] == "ROAD"
    assert readings["DOWN"]["terrain"] == "ROAD"
    assert readings["LEFT"]["terrain"] == "ROAD"
    assert readings["RIGHT"]["terrain"] == "ROAD"

    print("PASS: Four-direction detection works.")


def test_building_detection():
    campus = Campus()
    sensors = RobotSensors(campus)

    reading = sensors.sense_direction((3, 2), "RIGHT")

    assert reading["terrain"] == "BUILDING"
    assert reading["blocked"] is True

    print("PASS: Building detection works.")


def test_dynamic_obstacle_detection():
    campus = Campus()
    campus.add_obstacle((2, 2))

    sensors = RobotSensors(campus)

    reading = sensors.sense_direction((2, 1), "RIGHT")

    assert reading["terrain"] == "OBSTACLE"
    assert reading["blocked"] is True

    print("PASS: Dynamic obstacle detection works.")


def test_nearest_obstacle():
    campus = Campus()
    sensors = RobotSensors(campus)

    result = sensors.detect_nearest_obstacle(
        position=(3, 2),
        direction="RIGHT",
        max_distance=5
    )

    assert result["obstacle_detected"] is True
    assert result["distance"] == 1
    assert result["type"] == "BUILDING"

    print("PASS: Nearest obstacle detection works.")


if __name__ == "__main__":
    test_four_direction_detection()
    test_building_detection()
    test_dynamic_obstacle_detection()
    test_nearest_obstacle()

    print("\nAll sensor tests passed!")
