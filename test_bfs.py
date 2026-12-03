
from src.simulation.campus import Campus
from src.search.bfs import breadth_first_search


def test_bfs_finds_path():
    campus = Campus()

    # Get the correct starting and destination coordinates.
    start = campus.start_position
    goal = campus.destination

    path = breadth_first_search(campus, start, goal)

    assert path is not None
    assert path[0] == start
    assert path[-1] == goal

    print("PASS: BFS finds a route from start to destination.")


def test_bfs_avoids_obstacles():
    campus = Campus()

    # Place an obstacle on a road cell.
    obstacle_position = (1, 2)
    campus.add_obstacle(obstacle_position)

    path = breadth_first_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is not None
    assert obstacle_position not in path

    print("PASS: BFS avoids blocked cells.")


def test_bfs_adjacent_movements():
    campus = Campus()

    path = breadth_first_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is not None

    # Every movement must be exactly one cell.
    for index in range(len(path) - 1):
        current = path[index]
        next_position = path[index + 1]

        distance = (
            abs(next_position[0] - current[0])
            + abs(next_position[1] - current[1])
        )

        assert distance == 1

    print("PASS: BFS uses valid one-cell movements.")


def test_bfs_start_equals_goal():
    campus = Campus()

    path = breadth_first_search(
        campus,
        campus.start_position,
        campus.start_position
    )

    assert path == [campus.start_position]

    print("PASS: BFS handles identical start and destination.")


def test_bfs_blocked_destination():
    campus = Campus()

    # Block all four neighbours of the starting position.
    campus.add_obstacle((0, 1))
    campus.add_obstacle((2, 1))
    campus.add_obstacle((1, 0))
    campus.add_obstacle((1, 2))

    path = breadth_first_search(
        campus,
        campus.start_position,
        campus.destination
    )

    assert path is None

    print("PASS: BFS reports when no route is available.")


if __name__ == "__main__":
    test_bfs_finds_path()
    test_bfs_avoids_obstacles()
    test_bfs_adjacent_movements()
    test_bfs_start_equals_goal()
    test_bfs_blocked_destination()

    print("\nAll BFS tests passed!")
