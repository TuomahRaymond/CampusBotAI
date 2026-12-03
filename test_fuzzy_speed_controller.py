
from src.reasoning.fuzzy_speed_controller import FuzzySpeedController


def test_very_close_obstacle():
    controller = FuzzySpeedController()

    result = controller.calculate_speed(0)

    assert result["speed"] == 0.0

    print("PASS: Very close obstacle activates the safety stop.")

def test_near_obstacle():
    controller = FuzzySpeedController()

    result = controller.calculate_speed(4)

    assert 0 < result["speed"] < 100

    print("PASS: Nearby obstacle produces an adjusted speed.")


def test_far_obstacle():
    controller = FuzzySpeedController()

    result = controller.calculate_speed(10)

    assert result["speed"] > 80

    print("PASS: Far obstacle allows normal speed.")


def test_emergency_stop():
    controller = FuzzySpeedController()

    result = controller.calculate_speed(
        10,
        emergency_stop=True
    )

    assert result["speed"] == 0

    print("PASS: Emergency stop overrides fuzzy decisions.")


def test_invalid_distance():
    controller = FuzzySpeedController()

    try:
        controller.calculate_speed(15)

    except ValueError:
        print("PASS: Invalid distance is rejected.")

    else:
        raise AssertionError("Invalid distance was accepted.")


def test_speed_is_within_valid_range():
    controller = FuzzySpeedController()

    for distance in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]:

        result = controller.calculate_speed(distance)

        assert 0 <= result["speed"] <= 100

    print("PASS: All calculated speeds are within 0-100%.")


if __name__ == "__main__":

    test_very_close_obstacle()
    test_near_obstacle()
    test_far_obstacle()
    test_emergency_stop()
    test_invalid_distance()
    test_speed_is_within_valid_range()

    print("\nAll fuzzy speed controller tests passed!")
