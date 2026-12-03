
"""
CampusBot AI - Campus Environment

This module creates a simplified university campus using NumPy.

The campus contains:
    0 = Road
    1 = Grass
    2 = Building
    3 = Obstacle

The robot will use this environment when planning delivery routes.
"""

import numpy as np


class Campus:
    """Represents the campus environment as a 2D grid."""

    # Cell types
    ROAD = 0
    GRASS = 1
    BUILDING = 2
    OBSTACLE = 3

    # Movement costs
    TERRAIN_COSTS = {
        ROAD: 1.0,
        GRASS: 2.5,
        BUILDING: float("inf"),
        OBSTACLE: float("inf")
    }

    def __init__(self, rows=15, cols=20):
        """Initialise the campus grid."""

        self.rows = rows
        self.cols = cols

        # Start with the entire campus covered by grass.
        self.grid = np.full(
            (rows, cols),
            self.GRASS,
            dtype=np.int32
        )

        # Create a separate matrix for terrain movement costs.
        self.cost_matrix = np.full(
            (rows, cols),
            self.TERRAIN_COSTS[self.GRASS],
            dtype=np.float64
        )

        # Create roads across the campus.
        self._create_roads()

        # Add campus buildings.
        self._create_buildings()

        # Store the robot's starting position and delivery point.
        self.start_position = (1, 1)
        self.destination = (13, 18)

        # Keep track of dynamic obstacles.
        self.obstacles = set()

    def _create_roads(self):
        """Create horizontal and vertical campus roads."""

        # Horizontal roads
        self.grid[1, :] = self.ROAD
        self.grid[7, :] = self.ROAD
        self.grid[13, :] = self.ROAD

        # Vertical roads
        self.grid[:, 1] = self.ROAD
        self.grid[:, 6] = self.ROAD
        self.grid[:, 12] = self.ROAD
        self.grid[:, 18] = self.ROAD

        # Update road movement costs.
        self.cost_matrix[self.grid == self.ROAD] = (
            self.TERRAIN_COSTS[self.ROAD]
        )

    def _create_buildings(self):
        """Place buildings in selected campus locations."""

        building_areas = [
            (slice(3, 6), slice(3, 6)),
            (slice(3, 6), slice(8, 11)),
            (slice(3, 6), slice(14, 17)),
            (slice(9, 12), slice(3, 6)),
            (slice(9, 12), slice(8, 11)),
            (slice(9, 12), slice(14, 17))
        ]

        for area in building_areas:
            self.grid[area] = self.BUILDING

        # Buildings cannot be traversed.
        self.cost_matrix[self.grid == self.BUILDING] = (
            self.TERRAIN_COSTS[self.BUILDING]
        )

    def add_obstacle(self, position):
        """Add a temporary obstacle to the campus."""

        row, col = position

        if not self._inside_grid(position):
            raise ValueError("Obstacle position is outside the campus.")

        if self.grid[row, col] == self.BUILDING:
            raise ValueError("Cannot place an obstacle inside a building.")

        self.obstacles.add(position)
        self.grid[row, col] = self.OBSTACLE
        self.cost_matrix[row, col] = self.TERRAIN_COSTS[self.OBSTACLE]

    def remove_obstacle(self, position):
        """Remove a temporary obstacle from the campus."""

        if position not in self.obstacles:
            return

        self.obstacles.remove(position)

        row, col = position

        # Restore the original terrain.
        # Roads have cost 1.0; other non-building areas have cost 2.5.
        if position in self._road_positions():
            self.grid[row, col] = self.ROAD
        else:
            self.grid[row, col] = self.GRASS

        self.cost_matrix[row, col] = self.TERRAIN_COSTS[
            self.grid[row, col]
        ]

    def _road_positions(self):
        """Return the coordinates belonging to campus roads."""

        road_positions = set()

        for row in [1, 7, 13]:
            for col in range(self.cols):
                road_positions.add((row, col))

        for col in [1, 6, 12, 18]:
            for row in range(self.rows):
                road_positions.add((row, col))

        return road_positions

    def _inside_grid(self, position):
        """Check whether a position is within the campus."""

        row, col = position

        return (
            0 <= row < self.rows
            and 0 <= col < self.cols
        )

    def is_walkable(self, position):
        """Check whether the robot can move to a position."""

        if not self._inside_grid(position):
            return False

        row, col = position

        return self.grid[row, col] not in (
            self.BUILDING,
            self.OBSTACLE
        )

    def get_movement_cost(self, position):
        """Return the cost of moving onto a particular cell."""

        if not self._inside_grid(position):
            return float("inf")

        row, col = position
        return self.cost_matrix[row, col]

    def display(self):
        """Display the campus grid in the terminal."""

        symbols = {
            self.ROAD: "R",
            self.GRASS: ".",
            self.BUILDING: "B",
            self.OBSTACLE: "X"
        }

        print("\nCAMPUSBOT AI - CAMPUS MAP")
        print("R = Road | . = Grass | B = Building | X = Obstacle")
        print()

        for row in range(self.rows):
            line = ""

            for col in range(self.cols):
                position = (row, col)

                if position == self.start_position:
                    line += "S "
                elif position == self.destination:
                    line += "D "
                else:
                    line += symbols[self.grid[row, col]] + " "

            print(line)

        print("\nS = Robot starting position")
        print("D = Delivery destination")
