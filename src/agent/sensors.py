
"""
CampusBot AI - Sensor System

Simulates a robot's environmental sensors.

The robot detects:
1. Obstacles in four directions.
2. Distance to nearby obstacles.
3. Terrain beneath its current position.
4. Whether neighbouring cells are accessible.
"""

class RobotSensors:
    """Simulated four-direction sensor system."""

    DIRECTIONS = {
        "UP": (-1, 0),
        "DOWN": (1, 0),
        "LEFT": (0, -1),
        "RIGHT": (0, 1)
    }

    def __init__(self, campus):
        """
        Connect the sensors to the campus environment.

        Args:
            campus: An instance of the Campus class.
        """
        self.campus = campus

    def sense_direction(self, position, direction):
        """
        Detect the cell immediately in one direction.

        Returns information about whether the cell is
        accessible and its terrain type.
        """

        if direction not in self.DIRECTIONS:
            raise ValueError("Invalid direction.")

        row, col = position
        row_change, col_change = self.DIRECTIONS[direction]

        next_position = (
            row + row_change,
            col + col_change
        )

        # Check whether the position is inside the campus.
        if not self.campus._inside_grid(next_position):
            return {
                "direction": direction,
                "position": next_position,
                "inside_grid": False,
                "blocked": True,
                "terrain": "OUTSIDE",
                "distance": 0
            }

        next_row, next_col = next_position

        terrain_value = self.campus.grid[next_row, next_col]

        terrain_names = {
            self.campus.ROAD: "ROAD",
            self.campus.GRASS: "GRASS",
            self.campus.BUILDING: "BUILDING",
            self.campus.OBSTACLE: "OBSTACLE"
        }

        blocked = not self.campus.is_walkable(next_position)

        return {
            "direction": direction,
            "position": next_position,
            "inside_grid": True,
            "blocked": blocked,
            "terrain": terrain_names[terrain_value],
            "distance": 1
        }

    def sense_all_directions(self, position):
        """Sense the four neighbouring cells."""

        sensor_data = {}

        for direction in self.DIRECTIONS:
            sensor_data[direction] = self.sense_direction(
                position,
                direction
            )

        return sensor_data

    def detect_nearest_obstacle(self, position, direction, max_distance=5):
        """
        Detect the nearest blocked cell in a direction.

        Distance is measured in grid cells.
        """

        if direction not in self.DIRECTIONS:
            raise ValueError("Invalid direction.")

        row, col = position
        row_change, col_change = self.DIRECTIONS[direction]

        for distance in range(1, max_distance + 1):

            check_position = (
                row + row_change * distance,
                col + col_change * distance
            )

            if not self.campus._inside_grid(check_position):
                return {
                    "direction": direction,
                    "obstacle_detected": True,
                    "distance": distance,
                    "type": "BOUNDARY"
                }

            check_row, check_col = check_position

            if not self.campus.is_walkable(check_position):
                terrain = self.campus.grid[check_row, check_col]

                if terrain == self.campus.BUILDING:
                    obstacle_type = "BUILDING"
                else:
                    obstacle_type = "OBSTACLE"

                return {
                    "direction": direction,
                    "obstacle_detected": True,
                    "distance": distance,
                    "type": obstacle_type
                }

        return {
            "direction": direction,
            "obstacle_detected": False,
            "distance": None,
            "type": None
        }

    def get_surrounding_information(self, position):
        """Collect all four-direction sensor readings."""

        readings = self.sense_all_directions(position)

        nearest_obstacles = {}

        for direction in self.DIRECTIONS:
            nearest_obstacles[direction] = (
                self.detect_nearest_obstacle(
                    position,
                    direction
                )
            )

        return {
            "position": position,
            "neighbours": readings,
            "nearest_obstacles": nearest_obstacles
        }
