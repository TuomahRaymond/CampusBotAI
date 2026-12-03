
from collections import deque


def breadth_first_search(campus, start, goal):
    """
    Find the shortest path in number of moves using BFS.

    BFS explores neighbouring positions level by level.
    It does not consider different terrain movement costs.
    """

    # If the start and destination are the same
    if start == goal:
        return [start]

    # Queue stores positions waiting to be explored
    queue = deque([start])

    # Track visited positions
    visited = {start}

    # Store each position's parent for path reconstruction
    parent = {start: None}

    # Four possible movement directions
    directions = [
        (-1, 0),  # Up
        (1, 0),   # Down
        (0, -1),  # Left
        (0, 1)    # Right
    ]

    while queue:

        current = queue.popleft()

        # Destination found
        if current == goal:
            path = []
            position = goal

            while position is not None:
                path.append(position)
                position = parent[position]

            return path[::-1]

        # Explore neighbouring positions
        for row_change, col_change in directions:

            neighbour = (
                current[0] + row_change,
                current[1] + col_change
            )

            # Skip positions already visited
            if neighbour in visited:
                continue

            # Skip buildings, obstacles and positions outside the grid
            if not campus.is_walkable(neighbour):
                continue

            visited.add(neighbour)
            parent[neighbour] = current
            queue.append(neighbour)

    # No valid path exists
    return None
