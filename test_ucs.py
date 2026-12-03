
from src.simulation.campus import Campus
from src.search.ucs import uniform_cost_search


def calculate_path_cost(campus, path):
    """Calculate the total cost of travelling along a path."""

    total_cost = 0.0

    # The starting position has no entry cost.
    for position in path[1:]:
        total_cost += campus.get_movement_cost(position)

    return total_cost


def test_ucs_finds_path():
    campus = Campus()

    path = uniform_cost_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is not None
    assert path[0] == campus.start_position
    assert path[-1] == campus.destination

    print("PASS: UCS finds a route from start to destination.")


def test_ucs_avoids_obstacles():
    campus = Campus()

    obstacle_position = (1, 2)
    campus.add_obstacle(obstacle_position)

    path = uniform_cost_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is not None
    assert obstacle_position not in path

    print("PASS: UCS avoids blocked cells.")


def test_ucs_valid_movements():
    campus = Campus()

    path = uniform_cost_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is not None

    for index in range(len(path) - 1):
        current = path[index]
        next_position = path[index + 1]

        distance = (
            abs(next_position[0] - current[0])
            + abs(next_position[1] - current[1])
        )

        assert distance == 1

    print("PASS: UCS uses valid one-cell movements.")


def test_ucs_start_equals_goal():
    campus = Campus()

    path = uniform_cost_search(
        campus,
        campus.start_position,
        campus.start_position
    )

    assert path == [campus.start_position]

    print("PASS: UCS handles identical start and destination.")


def test_ucs_no_available_route():
    campus = Campus()

    # Block all four neighbouring cells around the start.
    campus.add_obstacle((0, 1))
    campus.add_obstacle((2, 1))
    campus.add_obstacle((1, 0))
    campus.add_obstacle((1, 2))

    path = uniform_cost_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is None

    print("PASS: UCS detects when no route is available.")


def test_ucs_calculates_path_cost():
    campus = Campus()

    path = uniform_cost_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is not None

    total_cost = calculate_path_cost(campus, path)

    assert total_cost > 0

    print(f"PASS: UCS calculates path cost ({total_cost:.2f}).")


if __name__ == "__main__":
    test_ucs_finds_path()
    test_ucs_avoids_obstacles()
    test_ucs_valid_movements()
    test_ucs_start_equals_goal()
    test_ucs_no_available_route()
    test_ucs_calculates_path_cost()

    print("\nAll UCS tests passed!")
