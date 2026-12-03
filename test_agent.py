
from src.simulation.campus import Campus
from src.agent.robot_agent import RobotAgent


def test_agent_creation():
    campus = Campus()
    robot = RobotAgent(campus)

    assert robot.position == (1, 1)
    assert robot.destination == (13, 18)

    print("PASS: Robot agent created successfully.")


def test_sense_plan_act_cycle():
    campus = Campus()
    robot = RobotAgent(campus)

    result = robot.step()

    assert result["status"] == "MOVED"
    assert result["position"] != (1, 1)
    assert campus.is_walkable(robot.position)

    print("PASS: Sense-Plan-Act cycle works.")


def test_safety_guardrail():
    campus = Campus()
    robot = RobotAgent(campus)

    # Try to move directly into a building.
    unsafe_decision = {
        "action": "RIGHT",
        "next_position": (3, 3)
    }

    result = robot.act(unsafe_decision)

    assert result["status"] == "REJECTED"
    assert robot.position == (1, 1)

    print("PASS: Safety guardrail prevents unsafe movement.")


def test_emergency_stop():
    campus = Campus()
    robot = RobotAgent(campus)

    robot.emergency_stop()

    result = robot.step()

    assert result["status"] == "STOPPED"
    assert robot.position == (1, 1)
    assert robot.emergency_stopped is True

    print("PASS: Emergency stop works.")


def test_emergency_reset():
    campus = Campus()
    robot = RobotAgent(campus)

    robot.emergency_stop()
    robot.reset_emergency_stop()

    assert robot.emergency_stopped is False

    print("PASS: Emergency stop can be reset.")


if __name__ == "__main__":
    test_agent_creation()
    test_sense_plan_act_cycle()
    test_safety_guardrail()
    test_emergency_stop()
    test_emergency_reset()

    print("\nAll intelligent agent tests passed!")
