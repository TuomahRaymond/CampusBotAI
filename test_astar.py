
from src.simulation.campus import Campus
from src.search.astar import a_star_search, heuristic


def calculate_path_cost(campus, path):
    """Calculate the total cost of travelling along a path."""

    total_cost = 0.0

    for position in path[1:]:
        total_cost += campus.get_movement_cost(position)

    return total_cost


def test_astar_finds_path():
    campus = Campus()

    path = a_star_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is not None
    assert path[0] == campus.start_position
    assert path[-1] == campus.destination

    print("PASS: A* finds a route from start to destination.")


def test_astar_avoids_obstacles():
    campus = Campus()

    obstacle_position = (1, 2)
    campus.add_obstacle(obstacle_position)

    path = a_star_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is not None
    assert obstacle_position not in path

    print("PASS: A* avoids blocked cells.")


def test_astar_valid_movements():
    campus = Campus()

    path = a_star_search(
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

    print("PASS: A* uses valid one-cell movements.")


def test_astar_start_equals_goal():
    campus = Campus()

    path = a_star_search(
        campus,
        campus.start_position,
        campus.start_position
    )

    assert path == [campus.start_position]

    print("PASS: A* handles identical start and destination.")


def test_astar_no_available_route():
    campus = Campus()

    # Block all four neighbours around the starting position.
    campus.add_obstacle((0, 1))
    campus.add_obstacle((2, 1))
    campus.add_obstacle((1, 0))
    campus.add_obstacle((1, 2))

    path = a_star_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is None

    print("PASS: A* detects when no route is available.")


def test_astar_calculates_path_cost():
    campus = Campus()

    path = a_star_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is not None

    total_cost = calculate_path_cost(campus, path)

    assert total_cost > 0

    print(f"PASS: A* calculates path cost ({total_cost:.2f}).")


def test_heuristic():
    start = (1, 1)
    goal = (4, 5)

    result = heuristic(start, goal)

    assert result == 7

    print("PASS: Manhattan distance heuristic works.")


if __name__ == "__main__":

    test_astar_finds_path()
    test_astar_avoids_obstacles()
    test_astar_valid_movements()
    test_astar_start_equals_goal()
    test_astar_no_available_route()
    test_astar_calculates_path_cost()
    test_heuristic()

    print("\nAll A* tests passed!")
