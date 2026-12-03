
"""
Tests the integration of robot sensors and fuzzy speed control.
"""

from src.simulation.campus import Campus
from src.agent.robot_agent import RobotAgent


def test_fuzzy_controller_is_connected():
    campus = Campus()
    robot = RobotAgent(campus)

    assert robot.speed_controller is not None

    print("PASS: Fuzzy controller is connected to the robot.")


def test_robot_calculates_speed():
    campus = Campus()
    robot = RobotAgent(campus)

    result = robot.step()

    assert "speed_data" in result
    assert 0 <= result["speed_data"]["speed"] <= 100

    print("PASS: Robot calculates its movement speed.")


def test_robot_uses_planned_direction():
    campus = Campus()
    robot = RobotAgent(campus)

    result = robot.step()

    direction = result["decision"].get("action")

    assert direction in robot.DIRECTIONS

    assert result["speed_data"]["direction"] == direction

    print("PASS: Speed calculation uses the planned direction.")


def test_emergency_stop_sets_speed_to_zero():
    campus = Campus()
    robot = RobotAgent(campus)

    robot.emergency_stop()

    result = robot.step()

    assert result["status"] == "STOPPED"
    assert result["speed_data"]["speed"] == 0.0

    print("PASS: Emergency stop forces speed to zero.")


def test_robot_completes_delivery_with_fuzzy_control():
    campus = Campus()
    robot = RobotAgent(campus)

    maximum_steps = 200

    for _ in range(maximum_steps):

        if robot.delivery_complete:
            break

        robot.step()

    assert robot.delivery_complete
    assert robot.position == robot.destination

    print("PASS: Robot completes delivery with fuzzy control.")


if __name__ == "__main__":

    test_fuzzy_controller_is_connected()
    test_robot_calculates_speed()
    test_robot_uses_planned_direction()
    test_emergency_stop_sets_speed_to_zero()
    test_robot_completes_delivery_with_fuzzy_control()

    print("\nAll fuzzy robot integration tests passed!")
