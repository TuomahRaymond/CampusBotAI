
import heapq


def heuristic(position, goal):
    """
    Calculate Manhattan distance between two grid positions.

    This estimates the remaining distance to the destination.
    """

    return (
        abs(position[0] - goal[0])
        + abs(position[1] - goal[1])
    )


def a_star_search(campus, start, goal):
    """
    Find a low-cost path using the A* Search algorithm.

    A* combines:
        g(n): Actual cost from start to current position.
        h(n): Estimated cost from current position to goal.
        f(n): Total estimated cost, g(n) + h(n).

    The algorithm uses a priority queue to explore
    the position with the lowest estimated total cost.
    """

    # Handle identical starting and destination positions.
    if start == goal:
        return [start]

    # Priority queue stores:
    # (estimated_total_cost, actual_cost, position)
    priority_queue = [
        (heuristic(start, goal), 0.0, start)
    ]

    # Store the cheapest known cost to reach each position.
    costs = {start: 0.0}

    # Store each position's parent for path reconstruction.
    parent = {start: None}

    # Four possible movement directions.
    directions = [
        (-1, 0),  # Up
        (1, 0),   # Down
        (0, -1),  # Left
        (0, 1)    # Right
    ]

    while priority_queue:

        estimated_cost, current_cost, current = (
            heapq.heappop(priority_queue)
        )

        # Ignore outdated queue entries.
        if current_cost > costs.get(current, float("inf")):
            continue

        # Destination found: reconstruct the path.
        if current == goal:

            path = []
            position = goal

            while position is not None:
                path.append(position)
                position = parent[position]

            return path[::-1]

        # Explore neighbouring positions.
        for row_change, col_change in directions:

            neighbour = (
                current[0] + row_change,
                current[1] + col_change
            )

            # Ignore blocked cells and positions outside the grid.
            if not campus.is_walkable(neighbour):
                continue

            # Calculate the cost of entering the neighbouring cell.
            movement_cost = campus.get_movement_cost(neighbour)

            # Actual cost from start to neighbour.
            new_cost = current_cost + movement_cost

            # Update only when a cheaper route is found.
            if new_cost < costs.get(neighbour, float("inf")):

                costs[neighbour] = new_cost
                parent[neighbour] = current

                # Estimate the remaining cost to the destination.
                estimated_remaining_cost = heuristic(
                    neighbour,
                    goal
                )

                # f(n) = g(n) + h(n)
                total_estimated_cost = (
                    new_cost + estimated_remaining_cost
                )

                heapq.heappush(
                    priority_queue,
                    (
                        total_estimated_cost,
                        new_cost,
                        neighbour
                    )
                )

    # No valid route exists.
    return None
