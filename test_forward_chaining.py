
from src.reasoning.forward_chaining import forward_chain


def test_emergency_stop_rule():
    result = forward_chain({
        "emergency_stop": True
    })

    assert "STOP" in result["facts"]["conclusions"]

    print("PASS: Emergency stop rule works.")


def test_very_close_obstacle_rule():
    result = forward_chain({
        "obstacle_level": "VERY_CLOSE"
    })

    assert "STOP" in result["facts"]["conclusions"]

    print("PASS: Very close obstacle rule works.")


def test_nearby_obstacle_rule():
    result = forward_chain({
        "obstacle_level": "NEAR"
    })

    assert "SLOW" in result["facts"]["conclusions"]

    print("PASS: Nearby obstacle rule works.")


def test_clear_path_rule():
    result = forward_chain({
        "obstacle_level": "CLEAR"
    })

    assert "NORMAL_SPEED" in result["facts"]["conclusions"]

    print("PASS: Clear path rule works.")


def test_destination_reached_rule():
    result = forward_chain({
        "destination_reached": True
    })

    assert "DELIVERY_COMPLETE" in result["facts"]["conclusions"]

    print("PASS: Destination reached rule works.")


def test_fired_rules_are_recorded():
    result = forward_chain({
        "obstacle_level": "NEAR"
    })

    assert "Nearby Obstacle Rule" in result["fired_rules"]

    print("PASS: Fired rules are recorded.")


if __name__ == "__main__":

    test_emergency_stop_rule()
    test_very_close_obstacle_rule()
    test_nearby_obstacle_rule()
    test_clear_path_rule()
    test_destination_reached_rule()
    test_fired_rules_are_recorded()

    print("\nAll forward-chaining tests passed!")
