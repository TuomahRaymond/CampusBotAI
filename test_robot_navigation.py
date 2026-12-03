
from src.simulation.campus import Campus
from src.agent.robot_agent import RobotAgent


def test_robot_follows_astar_route():
    campus = Campus()
    robot = RobotAgent(campus)

    # Calculate the initial route.
    decision = robot.plan()

    assert decision["next_position"] == robot.planned_path[1]
    assert len(robot.planned_path) > 1

    print("PASS: Robot receives a complete A* route.")


def test_robot_completes_delivery():
    campus = Campus()
    robot = RobotAgent(campus)

    # Allow the robot to travel until it reaches its destination.
    for _ in range(100):

        result = robot.step()

        if result["status"] == "ARRIVED":
            break

    assert robot.position == robot.destination
    assert robot.delivery_complete is True

    print("PASS: Robot completes its delivery.")


def test_robot_replans_when_obstacle_appears():
    campus = Campus()
    robot = RobotAgent(campus)

    # Generate the original route.
    robot.plan()

    original_next_position = robot.planned_path[1]

    # Introduce a new obstacle on the planned route.
    campus.add_obstacle(original_next_position)

    # The robot should detect the blockage and replan.
    result = robot.step()

    assert robot.replanning_count == 1
    assert robot.position != original_next_position
    assert campus.is_walkable(robot.position)
    assert result["status"] == "MOVED"

    print("PASS: Robot automatically replans around a new obstacle.")


def test_robot_reuses_valid_route():
    campus = Campus()
    robot = RobotAgent(campus)

    # Calculate the initial route.
    robot.plan()

    initial_planning_count = robot.planning_count

    # Move one step.
    robot.step()

    # Continue using the existing route.
    robot.step()

    assert robot.planning_count == initial_planning_count
    assert robot.replanning_count == 0

    print("PASS: Robot reuses its route when it remains valid.")


def test_robot_status_reports_navigation():
    campus = Campus()
    robot = RobotAgent(campus)

    robot.plan()

    status = robot.get_status()

    assert "planning_count" in status
    assert "replanning_count" in status
    assert status["planning_count"] == 1

    print("PASS: Robot reports its navigation statistics.")


if __name__ == "__main__":

    test_robot_follows_astar_route()
    test_robot_completes_delivery()
    test_robot_replans_when_obstacle_appears()
    test_robot_reuses_valid_route()
    test_robot_status_reports_navigation()

    print("\nAll robot navigation tests passed!")
