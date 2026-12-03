
"""
CampusBot AI - 30 Delivery Task Evaluation

Evaluates the robot across 30 reproducible delivery scenarios.

Metrics:
1. Delivery success rate.
2. Average successful delivery path cost.
3. Average replanning frequency.
4. Total safety stops.
5. Dynamic obstacle handling.

Also generates performance charts for the final project report.
"""

import csv
import json
import os
import random

import matplotlib.pyplot as plt

from src.simulation.campus import Campus
from src.agent.robot_agent import RobotAgent


# --------------------------------------------------
# EVALUATION SETTINGS
# --------------------------------------------------

TOTAL_TASKS = 30
RANDOM_SEED = 42
MAX_STEPS = 500

# Every second task will contain a dynamic obstacle.
DYNAMIC_OBSTACLE_TASKS = 15

# Minimum Manhattan distance for obstacle scenarios.
MINIMUM_TASK_DISTANCE = 10

random_generator = random.Random(RANDOM_SEED)


# --------------------------------------------------
# CAMPUS LOCATION GENERATION
# --------------------------------------------------

def get_road_positions(campus):
    """Return all walkable road cells on the campus."""

    positions = []

    for row in range(campus.rows):
        for col in range(campus.cols):

            position = (row, col)

            if (
                campus.is_walkable(position)
                and campus.grid[row, col] == campus.ROAD
            ):
                positions.append(position)

    return positions


def select_delivery_locations(road_positions, obstacle_task):
    """
    Select start and destination locations.

    Obstacle scenarios use sufficiently distant locations
    to guarantee a long enough route for obstacle injection.
    """

    while True:

        start, destination = random_generator.sample(
            road_positions,
            2
        )

        distance = (
            abs(start[0] - destination[0])
            + abs(start[1] - destination[1])
        )

        if (
            not obstacle_task
            or distance >= MINIMUM_TASK_DISTANCE
        ):
            return start, destination


def calculate_path_cost(original_costs, movement_history):
    """Calculate path cost using the original terrain costs."""

    total_cost = 0.0

    for row, col in movement_history[1:]:
        total_cost += original_costs[row, col]

    return total_cost


# --------------------------------------------------
# SINGLE DELIVERY TASK
# --------------------------------------------------

def run_delivery_task(task_number):
    """Run one delivery task and collect its performance metrics."""

    campus = Campus()

    road_positions = get_road_positions(campus)

    # Every even-numbered task contains an obstacle.
    introduce_obstacle = task_number % 2 == 0

    start_position, destination = select_delivery_locations(
        road_positions,
        introduce_obstacle
    )

    campus.start_position = start_position
    campus.destination = destination

    # Preserve original terrain costs before adding obstacles.
    original_costs = campus.cost_matrix.copy()

    # Create a fresh robot.
    robot = RobotAgent(campus)

    obstacle_added = False
    obstacle_replanning_confirmed = False

    obstacle_position = None
    planning_count_before_obstacle = None

    safety_stops = 0

    # --------------------------------------------------
    # ROBOT DELIVERY LOOP
    # --------------------------------------------------

    for step_number in range(MAX_STEPS):

        # Introduce the obstacle after the robot's first move.
        if (
            introduce_obstacle
            and not obstacle_added
            and len(robot.movement_history) >= 2
            and robot.planned_path is not None
            and len(robot.planned_path) >= 3
        ):

            # Block a future cell on the existing A* route.
            obstacle_position = robot.planned_path[2]

            if (
                obstacle_position != robot.position
                and obstacle_position != robot.destination
                and campus.is_walkable(obstacle_position)
            ):

                planning_count_before_obstacle = (
                    robot.replanning_count
                )

                campus.add_obstacle(obstacle_position)

                obstacle_added = True

        # Execute one complete robot cycle.
        result = robot.step()

        # Verify that the new obstacle caused replanning.
        if (
            obstacle_added
            and not obstacle_replanning_confirmed
            and robot.replanning_count > planning_count_before_obstacle
        ):
            obstacle_replanning_confirmed = True

        # Count explicit safety-related stops.
        if result["status"] in ("STOPPED", "STOP"):
            safety_stops += 1
            break

        # Count blocked movements prevented by the safety guardrail.
        if (
            result["status"] == "REJECTED"
            and "Safety guardrail" in result.get("message", "")
        ):
            safety_stops += 1
            break

        # Stop when the delivery is complete.
        if robot.delivery_complete:
            break

        # Stop if the robot cannot continue.
        if result["status"] in ("WAIT", "REJECTED"):
            break

    # --------------------------------------------------
    # TASK PERFORMANCE METRICS
    # --------------------------------------------------

    status = robot.get_status()

    success = robot.delivery_complete

    path_cost = (
        calculate_path_cost(
            original_costs,
            robot.movement_history
        )
        if success
        else None
    )

    return {
        "task": task_number,
        "start": str(start_position),
        "destination": str(destination),
        "success": success,
        "movements": status["total_movements"],
        "path_cost": path_cost,
        "planning_count": status["planning_count"],
        "replanning_count": status["replanning_count"],
        "dynamic_obstacle_expected": introduce_obstacle,
        "dynamic_obstacle_added": obstacle_added,
        "obstacle_replanning_confirmed": (
            obstacle_replanning_confirmed
        ),
        "obstacle_position": str(obstacle_position),
        "safety_stops": safety_stops
    }


# --------------------------------------------------
# PERFORMANCE CHARTS
# --------------------------------------------------

def generate_performance_charts(results, summary):
    """Generate and save charts for the final project report."""

    os.makedirs("results", exist_ok=True)

    task_numbers = [
        result["task"] for result in results
    ]

    # --------------------------------------------------
    # CHART 1: DELIVERY SUCCESS RATE
    # --------------------------------------------------

    successful = summary["successful_deliveries"]
    failed = summary["failed_deliveries"]

    plt.figure(figsize=(8, 5))

    plt.bar(
        ["Successful", "Failed"],
        [successful, failed]
    )

    plt.title("CampusBot AI - Delivery Outcomes")
    plt.ylabel("Number of Deliveries")
    plt.xlabel("Delivery Result")

    plt.tight_layout()
    plt.savefig(
        "results/delivery_success_rate.png",
        dpi=300
    )
    plt.close()

    # --------------------------------------------------
    # CHART 2: PATH COST BY TASK
    # --------------------------------------------------

    successful_results = [
        result for result in results
        if result["success"]
    ]

    plt.figure(figsize=(11, 5))

    plt.bar(
        [result["task"] for result in successful_results],
        [result["path_cost"] for result in successful_results]
    )

    plt.title("CampusBot AI - Path Cost by Delivery Task")
    plt.xlabel("Task Number")
    plt.ylabel("Path Cost")

    plt.tight_layout()
    plt.savefig(
        "results/delivery_path_cost.png",
        dpi=300
    )
    plt.close()

    # --------------------------------------------------
    # CHART 3: REPLANNING EVENTS
    # --------------------------------------------------

    plt.figure(figsize=(11, 5))

    plt.bar(
        task_numbers,
        [result["replanning_count"] for result in results]
    )

    plt.title("CampusBot AI - A* Replanning Events")
    plt.xlabel("Task Number")
    plt.ylabel("Number of Replanning Events")

    plt.tight_layout()
    plt.savefig(
        "results/delivery_replanning.png",
        dpi=300
    )
    plt.close()

    # --------------------------------------------------
    # CHART 4: MOVEMENT COUNT
    # --------------------------------------------------

    plt.figure(figsize=(11, 5))

    plt.bar(
        task_numbers,
        [result["movements"] for result in results]
    )

    plt.title("CampusBot AI - Robot Movements by Task")
    plt.xlabel("Task Number")
    plt.ylabel("Number of Movements")

    plt.tight_layout()
    plt.savefig(
        "results/delivery_movements.png",
        dpi=300
    )
    plt.close()

    # --------------------------------------------------
    # CHART 5: SAFETY STOPS
    # --------------------------------------------------

    plt.figure(figsize=(11, 5))

    plt.bar(
        task_numbers,
        [result["safety_stops"] for result in results]
    )

    plt.title("CampusBot AI - Safety Stops by Task")
    plt.xlabel("Task Number")
    plt.ylabel("Number of Safety Stops")

    plt.tight_layout()
    plt.savefig(
        "results/delivery_safety_stops.png",
        dpi=300
    )
    plt.close()

    # --------------------------------------------------
    # CHART 6: DYNAMIC OBSTACLE REPLANNING
    # --------------------------------------------------

    obstacle_results = [
        result for result in results
        if result["dynamic_obstacle_expected"]
    ]

    plt.figure(figsize=(11, 5))

    plt.bar(
        [result["task"] for result in obstacle_results],
        [result["replanning_count"] for result in obstacle_results]
    )

    plt.title("CampusBot AI - Replanning During Dynamic Obstacles")
    plt.xlabel("Obstacle Task Number")
    plt.ylabel("Replanning Events")

    plt.tight_layout()
    plt.savefig(
        "results/dynamic_obstacle_replanning.png",
        dpi=300
    )
    plt.close()

    print("\nAll six performance charts generated successfully.")


# --------------------------------------------------
# COMPLETE 30-TASK EVALUATION
# --------------------------------------------------

def evaluate_deliveries():
    """Run all delivery tasks and calculate summary statistics."""

    os.makedirs("results", exist_ok=True)

    print("\nCAMPUSBOT AI - DELIVERY EVALUATION")
    print("=" * 75)

    results = []

    for task_number in range(1, TOTAL_TASKS + 1):

        result = run_delivery_task(task_number)

        results.append(result)

        task_status = (
            "SUCCESS" if result["success"] else "FAILED"
        )

        print(
            f"Task {task_number:02d}: {task_status} | "
            f"Movements: {result['movements']} | "
            f"Replans: {result['replanning_count']} | "
            f"Safety stops: {result['safety_stops']} | "
            f"Obstacle added: {result['dynamic_obstacle_added']} | "
            f"Replan verified: "
            f"{result['obstacle_replanning_confirmed']}"
        )

    # --------------------------------------------------
    # VALIDATE DYNAMIC OBSTACLE EXPERIMENTS
    # --------------------------------------------------

    obstacle_results = [
        result for result in results
        if result["dynamic_obstacle_expected"]
    ]

    obstacles_added = sum(
        1 for result in obstacle_results
        if result["dynamic_obstacle_added"]
    )

    obstacles_replanned = sum(
        1 for result in obstacle_results
        if result["obstacle_replanning_confirmed"]
    )

    if obstacles_added != DYNAMIC_OBSTACLE_TASKS:
        raise RuntimeError(
            "Dynamic obstacle evaluation incomplete. "
            f"Expected {DYNAMIC_OBSTACLE_TASKS}, "
            f"but only {obstacles_added} obstacles were added."
        )

    if obstacles_replanned != DYNAMIC_OBSTACLE_TASKS:
        raise RuntimeError(
            "Dynamic obstacle replanning verification failed. "
            f"Expected {DYNAMIC_OBSTACLE_TASKS} verified replans, "
            f"but only {obstacles_replanned} were confirmed."
        )

    # --------------------------------------------------
    # CALCULATE SUMMARY STATISTICS
    # --------------------------------------------------

    successful_tasks = [
        result for result in results
        if result["success"]
    ]

    success_count = len(successful_tasks)
    failed_count = TOTAL_TASKS - success_count

    success_rate = (
        success_count / TOTAL_TASKS
    ) * 100

    successful_path_costs = [
        result["path_cost"]
        for result in successful_tasks
        if result["path_cost"] is not None
    ]

    average_path_cost = (
        sum(successful_path_costs) / len(successful_path_costs)
        if successful_path_costs
        else 0.0
    )

    average_replanning = (
        sum(
            result["replanning_count"]
            for result in results
        ) / TOTAL_TASKS
    )

    total_replanning = sum(
        result["replanning_count"]
        for result in results
    )

    total_safety_stops = sum(
        result["safety_stops"]
        for result in results
    )

    average_movements = (
        sum(
            result["movements"]
            for result in results
        ) / TOTAL_TASKS
    )

    summary = {
        "total_tasks": TOTAL_TASKS,
        "successful_deliveries": success_count,
        "failed_deliveries": failed_count,
        "delivery_success_rate_percent": round(
            success_rate, 2
        ),
        "average_successful_path_cost": round(
            average_path_cost, 2
        ),
        "average_movements_per_task": round(
            average_movements, 2
        ),
        "average_replanning_per_task": round(
            average_replanning, 2
        ),
        "total_replanning_events": total_replanning,
        "total_safety_stops": total_safety_stops,
        "dynamic_obstacle_tasks_expected": (
            DYNAMIC_OBSTACLE_TASKS
        ),
        "dynamic_obstacles_added": obstacles_added,
        "dynamic_obstacle_replans_verified": obstacles_replanned,
        "random_seed": RANDOM_SEED
    }

    # --------------------------------------------------
    # SAVE INDIVIDUAL TASK RESULTS
    # --------------------------------------------------

    with open(
        "results/delivery_evaluation.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------
    # SAVE SUMMARY RESULTS
    # --------------------------------------------------

    with open(
        "results/delivery_evaluation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # --------------------------------------------------
    # GENERATE PERFORMANCE CHARTS
    # --------------------------------------------------

    generate_performance_charts(results, summary)

    # --------------------------------------------------
    # DISPLAY FINAL RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("DELIVERY EVALUATION SUMMARY")
    print("=" * 75)

    for metric, value in summary.items():
        print(f"{metric}: {value}")

    print("\nGenerated evaluation files:")
    print("1. results/delivery_evaluation.csv")
    print("2. results/delivery_evaluation_summary.json")

    print("\nGenerated performance charts:")
    print("3. results/delivery_success_rate.png")
    print("4. results/delivery_path_cost.png")
    print("5. results/delivery_replanning.png")
    print("6. results/delivery_movements.png")
    print("7. results/delivery_safety_stops.png")
    print("8. results/dynamic_obstacle_replanning.png")

    print("\nEvaluation completed successfully.")


# --------------------------------------------------
# PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    evaluate_deliveries()
