
from src.visualization.robot_visualizer import calculate_animation_delay


def test_high_speed_is_faster():
    high_speed_delay = calculate_animation_delay(100)
    low_speed_delay = calculate_animation_delay(25)

    assert high_speed_delay < low_speed_delay

    print("PASS: Higher speed produces faster animation.")


def test_low_speed_is_slower():
    delay = calculate_animation_delay(25)

    assert delay > 0.5

    print("PASS: Lower speed produces slower animation.")


def test_zero_speed_stops():
    delay = calculate_animation_delay(0)

    assert delay is None

    print("PASS: Zero speed produces a stop decision.")


def test_animation_delay_is_bounded():
    for speed in [1, 10, 25, 50, 75, 100]:

        delay = calculate_animation_delay(speed)

        assert 0.08 <= delay <= 0.8

    print("PASS: Animation delay remains within safe bounds.")


if __name__ == "__main__":
    test_high_speed_is_faster()
    test_low_speed_is_slower()
    test_zero_speed_stops()
    test_animation_delay_is_bounded()

    print("\nAll animation speed tests passed!")
