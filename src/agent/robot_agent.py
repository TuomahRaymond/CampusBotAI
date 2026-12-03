
"""
CampusBot AI - Intelligent Robot Agent

Implements the robot's Sense-Plan-Act cycle using:
1. Simulated environmental sensors.
2. A* search for route planning.
3. Fuzzy logic for speed control.
4. Safety guardrails and emergency stopping.

SENSE: Detect nearby obstacles.
PLAN: Calculate or reuse a safe A* route.
CONTROL: Calculate speed using fuzzy logic.
ACT: Move one cell after safety checks.

The robot automatically replans when an obstacle
blocks its remaining route.
"""

from src.agent.sensors import RobotSensors
from src.search.astar import a_star_search
from src.reasoning.fuzzy_speed_controller import FuzzySpeedController


class RobotAgent:
    """Controls the movement and decisions of CampusBot."""

    DIRECTIONS = {
        "UP": (-1, 0),
        "DOWN": (1, 0),
        "LEFT": (0, -1),
        "RIGHT": (0, 1)
    }

    def __init__(self, campus):
        """Initialise the robot and connect its components."""

        self.campus = campus
        self.sensors = RobotSensors(campus)

        # Connect the fuzzy speed controller.
        self.speed_controller = FuzzySpeedController()

        self.position = campus.start_position
        self.destination = campus.destination

        self.emergency_stopped = False
        self.delivery_complete = False

        self.movement_history = [self.position]
        self.last_sensor_data = None
        self.last_speed_data = None

        # A* route information.
        self.planned_path = None
        self.planning_count = 0
        self.replanning_count = 0

    def sense(self):
        """Collect information from all four directions."""

        self.last_sensor_data = (
            self.sensors.get_surrounding_information(self.position)
        )

        return self.last_sensor_data

    def _calculate_route(self):
        """Calculate a route from the current position using A*."""

        self.planning_count += 1

        return a_star_search(
            self.campus,
            self.position,
            self.destination
        )

    def plan(self):
        """Plan a safe route using A* and select the next movement."""

        if self.emergency_stopped:
            return {
                "action": "STOP",
                "reason": "Emergency stop is active."
            }

        if self.position == self.destination:
            self.delivery_complete = True

            return {
                "action": "ARRIVED",
                "reason": "The robot has reached its destination."
            }

        # Calculate the initial route.
        if self.planned_path is None:
            self.planned_path = self._calculate_route()

            if self.planned_path is None:
                return {
                    "action": "WAIT",
                    "reason": "No safe route to the destination exists."
                }

        # Check whether any remaining part of the route is blocked.
        route_blocked = any(
            not self.campus.is_walkable(position)
            for position in self.planned_path[1:]
        )

        # Recalculate the route if an obstacle blocks it.
        if route_blocked:

            self.replanning_count += 1
            self.planned_path = self._calculate_route()

            if self.planned_path is None:
                return {
                    "action": "WAIT",
                    "reason": "The route is blocked and no alternative exists."
                }

        # Ensure the route begins at the robot's current position.
        if self.planned_path[0] != self.position:
            self.planned_path = self._calculate_route()

            if self.planned_path is None:
                return {
                    "action": "WAIT",
                    "reason": "Unable to calculate a valid route."
                }

        if len(self.planned_path) < 2:
            self.delivery_complete = True

            return {
                "action": "ARRIVED",
                "reason": "The robot has reached its destination."
            }

        # Select the next cell in the A* route.
        next_position = self.planned_path[1]

        row_change = next_position[0] - self.position[0]
        col_change = next_position[1] - self.position[1]

        action = None

        for direction, movement in self.DIRECTIONS.items():
            if movement == (row_change, col_change):
                action = direction
                break

        if action is None:
            return {
                "action": "WAIT",
                "reason": "The planned movement is invalid."
            }

        return {
            "action": action,
            "next_position": next_position,
            "reason": "Following the A* planned route."
        }

    def calculate_movement_speed(self, decision, sensor_data):
        """
        Calculate speed using the obstacle in the planned direction.

        If no obstacle is detected within the sensor's five-cell
        range, use 10 cells as a clear-path input to the fuzzy
        controller.

        This is a simulated speed command, not physical speed.
        """

        action = decision["action"]

        # Stop, wait and arrival decisions must not request movement.
        if action not in self.DIRECTIONS:
            return {
                "speed": 0.0,
                "distance": None,
                "direction": action,
                "message": "No movement speed required."
            }

        # Get the sensor reading in the planned direction.
        obstacle_reading = (
            sensor_data["nearest_obstacles"][action]
        )

        if obstacle_reading["obstacle_detected"]:
            distance = obstacle_reading["distance"]
        else:
            # No obstacle was detected within the five-cell range.
            distance = 10

        # Calculate the speed using the fuzzy controller.
        speed_data = self.speed_controller.calculate_speed(
            distance,
            emergency_stop=self.emergency_stopped
        )

        speed_data["direction"] = action
        return speed_data

    def act(self, decision):
        """Execute a planned action after checking safety."""

        if self.emergency_stopped:
            return {
                "status": "STOPPED",
                "position": self.position,
                "message": "Emergency stop is active."
            }

        action = decision["action"]

        if action == "ARRIVED":
            self.delivery_complete = True

            return {
                "status": "ARRIVED",
                "position": self.position,
                "message": "Delivery destination reached."
            }

        if action in ("STOP", "WAIT"):
            return {
                "status": action,
                "position": self.position,
                "message": decision["reason"]
            }

        if action not in self.DIRECTIONS:
            return {
                "status": "REJECTED",
                "position": self.position,
                "message": "Invalid movement command."
            }

        next_position = decision.get("next_position")

        if not isinstance(next_position, tuple) or len(next_position) != 2:
            return {
                "status": "REJECTED",
                "position": self.position,
                "message": "Invalid destination coordinates."
            }

        # Verify that the requested movement matches the action.
        row_change, col_change = self.DIRECTIONS[action]

        expected_position = (
            self.position[0] + row_change,
            self.position[1] + col_change
        )

        if next_position != expected_position:
            return {
                "status": "REJECTED",
                "position": self.position,
                "message": "Movement must be to the adjacent cell."
            }

        # Final safety guardrail: never enter blocked cells.
        if not self.campus.is_walkable(next_position):
            return {
                "status": "REJECTED",
                "position": self.position,
                "message": "Safety guardrail prevented an unsafe movement."
            }

        # Execute movement.
        self.position = next_position
        self.movement_history.append(self.position)

        # Remove the position just reached from the remaining route.
        if (
            self.planned_path is not None
            and len(self.planned_path) > 1
            and self.planned_path[1] == self.position
        ):
            self.planned_path = self.planned_path[1:]
        else:
            self.planned_path = None

        if self.position == self.destination:
            self.delivery_complete = True

            return {
                "status": "ARRIVED",
                "position": self.position,
                "message": "Delivery destination reached."
            }

        return {
            "status": "MOVED",
            "position": self.position,
            "message": f"Robot moved {action}."
        }

    def step(self):
        """Perform one complete Sense-Plan-Control-Act cycle."""

        if self.emergency_stopped:
            return {
                "status": "STOPPED",
                "position": self.position,
                "message": "Emergency stop is active.",
                "speed_data": {
                    "speed": 0.0,
                    "distance": None,
                    "message": "Emergency stop active."
                }
            }

        if self.delivery_complete:
            return {
                "status": "ARRIVED",
                "position": self.position,
                "message": "Delivery is already complete."
            }

        # 1. SENSE
        sensor_data = self.sense()

        # 2. PLAN
        decision = self.plan()

        # 3. FUZZY SPEED CONTROL
        speed_data = self.calculate_movement_speed(
            decision,
            sensor_data
        )

        self.last_speed_data = speed_data

        # A zero-speed decision must never result in movement.
        if (
            decision["action"] in self.DIRECTIONS
            and speed_data["speed"] <= 0
        ):
            decision = {
                "action": "STOP",
                "reason": speed_data["message"]
            }

        # 4. ACT
        result = self.act(decision)

        # Attach the sensor, planning and speed information.
        result["sensor_data"] = sensor_data
        result["decision"] = decision
        result["speed_data"] = speed_data

        return result

    def emergency_stop(self):
        """Immediately prevent further robot movement."""

        self.emergency_stopped = True

        return {
            "status": "EMERGENCY_STOP",
            "position": self.position,
            "message": "Emergency stop activated. Robot movement disabled."
        }

    def reset_emergency_stop(self):
        """Allow movement again after the emergency is cleared."""

        self.emergency_stopped = False

        return {
            "status": "RESET",
            "position": self.position,
            "message": "Emergency stop has been reset."
        }

    def get_status(self):
        """Return the current robot status and speed information."""

        current_speed = (
            self.last_speed_data["speed"]
            if self.last_speed_data is not None
            else 0.0
        )

        return {
            "position": self.position,
            "destination": self.destination,
            "emergency_stopped": self.emergency_stopped,
            "delivery_complete": self.delivery_complete,
            "total_movements": len(self.movement_history) - 1,
            "planning_count": self.planning_count,
            "replanning_count": self.replanning_count,
            "current_speed_percentage": current_speed
        }
