
import time
import statistics

from src.simulation.campus import Campus
from src.search.bfs import breadth_first_search
from src.search.ucs import uniform_cost_search
from src.search.astar import a_star_search


def calculate_path_cost(campus, path):
    """Calculate the total movement cost of a path."""

    total_cost = 0.0

    # Do not charge for the starting cell.
    for position in path[1:]:
        total_cost += campus.get_movement_cost(position)

    return total_cost


def benchmark_algorithm(name, algorithm, campus, repetitions=30):
    """
    Run an algorithm repeatedly and measure its average execution time.
    """

    execution_times = []
    final_path = None

    for _ in range(repetitions):

        start_time = time.perf_counter()

        path = algorithm(
            campus,
            campus.start_position,
            campus.destination
        )

        end_time = time.perf_counter()

        if path is None:
            raise RuntimeError(f"{name} could not find a route.")

        execution_times.append(end_time - start_time)
        final_path = path

    average_time = statistics.mean(execution_times) * 1000

    path_cost = calculate_path_cost(campus, final_path)

    movements = len(final_path) - 1

    return {
        "name": name,
        "average_time": average_time,
        "path_cost": path_cost,
        "movements": movements
    }


def main():

    campus = Campus()

    algorithms = [
        ("BFS", breadth_first_search),
        ("UCS", uniform_cost_search),
        ("A*", a_star_search)
    ]

    results = []

    print("=" * 65)
    print("CAMPUSBOT AI - SEARCH ALGORITHM COMPARISON")
    print("=" * 65)

    print(f"Starting position: {campus.start_position}")
    print(f"Destination: {campus.destination}")
    print("Number of repetitions: 30")
    print()

    for name, algorithm in algorithms:

        result = benchmark_algorithm(
            name,
            algorithm,
            campus,
            repetitions=30
        )

        results.append(result)

    print(
        f"{'Algorithm':<12}"
        f"{'Avg Time (ms)':<18}"
        f"{'Path Cost':<15}"
        f"{'Movements':<12}"
    )

    print("-" * 65)

    for result in results:

        print(
            f"{result['name']:<12}"
            f"{result['average_time']:<18.6f}"
            f"{result['path_cost']:<15.2f}"
            f"{result['movements']:<12}"
        )

    print("-" * 65)

    print("\nCOMPARISON COMPLETE!")

    print(
        "\nNote: Execution times are measurements from this "
        "computer and may vary between runs."
    )

    print(
        "This benchmark measures elapsed time, path cost and "
        "movements. It does not measure the number of explored nodes."
    )


if __name__ == "__main__":
    main()
