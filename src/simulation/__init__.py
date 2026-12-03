
from src.simulation.campus import Campus


def test_campus_creation():
    campus = Campus()

    assert campus.grid.shape == (15, 20)
    assert campus.start_position == (1, 1)
    assert campus.destination == (13, 18)

    print("PASS: Campus created successfully.")


def test_buildings_are_blocked():
    campus = Campus()

    assert not campus.is_walkable((3, 3))

    print("PASS: Buildings correctly block robot movement.")


def test_roads_are_walkable():
    campus = Campus()

    assert campus.is_walkable((1, 5))

    print("PASS: Roads are accessible.")


def test_obstacle():
    campus = Campus()

    campus.add_obstacle((2, 2))

    assert not campus.is_walkable((2, 2))

    campus.remove_obstacle((2, 2))

    assert campus.is_walkable((2, 2))

    print("PASS: Obstacles can be added and removed.")


if __name__ == "__main__":
    test_campus_creation()
    test_buildings_are_blocked()
    test_roads_are_walkable()
    test_obstacle()

    print("\nAll campus tests passed!")
