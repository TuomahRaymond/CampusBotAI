
import heapq


def uniform_cost_search(campus, start, goal):
    """
    Find the lowest-cost path using Uniform Cost Search.

    UCS expands the position with the lowest accumulated
    movement cost first.

    The cost of entering a neighbouring cell is obtained
    from the Campus environment.
    """

    # Handle identical starting and destination positions.
    if start == goal:
        return [start]

    # Priority queue stores (total_cost, position).
    # The lowest-cost position is explored first.
    priority_queue = [(0.0, start)]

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

        current_cost, current = heapq.heappop(priority_queue)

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

            # Ignore buildings, obstacles and positions outside the grid.
            if not campus.is_walkable(neighbour):
                continue

            # Calculate the cost of entering the neighbouring cell.
            movement_cost = campus.get_movement_cost(neighbour)

            new_cost = current_cost + movement_cost

            # Update only when a cheaper route is found.
            if new_cost < costs.get(neighbour, float("inf")):

                costs[neighbour] = new_cost
                parent[neighbour] = current

                heapq.heappush(
                    priority_queue,
                    (new_cost, neighbour)
                )

    # No valid route exists.
    return None
