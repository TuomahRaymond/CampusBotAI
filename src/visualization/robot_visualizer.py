
"""
CampusBot AI - Robot Visualizer

Displays the campus grid and animates the robot's delivery.

Features:
1. A* route visualization.
2. Dynamic obstacle detection and replanning.
3. Fuzzy logic speed visualization.
4. Dynamic animation speed.
5. Delivery statistics.
"""

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


def calculate_animation_delay(speed):
    """
    Convert the fuzzy speed percentage into animation delay.

    Higher speed = shorter delay.
    Lower speed = longer delay.
    Zero speed = stop.
    """

    if speed <= 0:
        return None

    # Keep animation delay between 0.08 and 0.8 seconds.
    maximum_delay = 0.8
    minimum_delay = 0.08

    # Convert speed percentage into a delay.
    delay = maximum_delay - (
        speed / 100
    ) * (maximum_delay - minimum_delay)

    return round(delay, 2)


def run_delivery_simulation(campus, robot, introduce_obstacle=True):
    """Display the robot moving across the campus."""

    # Colours correspond to campus cell constants.
    campus_colours = ListedColormap([
        "#d9eaf7",  # Road
        "#a8d5a2",  # Grass
        "#777777",  # Buildings
        "#e63946"   # Obstacles
    ])

    plt.ion()

    figure, axis = plt.subplots(figsize=(13, 8))

    figure.canvas.manager.set_window_title(
        "CampusBot AI - Delivery Simulation"
    )

    moves = 0
    obstacle_added = False
    last_result = None

    print("\nCAMPUSBOT AI - VISUAL DELIVERY SIMULATION")
    print("-----------------------------------------")
    print("Starting position:", robot.position)
    print("Destination:", robot.destination)
    print("A* route planning enabled.")
    print("Fuzzy speed control enabled.")
    print("Starting robot movement...\n")

    # Continue until delivery is completed or movement stops.
    for step_number in range(100):

        # Introduce a new obstacle after five successful movements.
        if (
            introduce_obstacle
            and moves == 5
            and not obstacle_added
            and robot.planned_path is not None
            and len(robot.planned_path) > 1
        ):

            blocked_position = robot.planned_path[1]

            campus.add_obstacle(blocked_position)
            obstacle_added = True

            print(
                "NEW OBSTACLE DETECTED at:",
                blocked_position
            )

            print("Robot will calculate an alternative route.\n")

        # Perform one complete robot decision cycle.
        last_result = robot.step()

        if last_result["status"] == "MOVED":
            moves += 1

        # Obtain fuzzy speed information.
        speed_data = last_result.get(
            "speed_data",
            robot.last_speed_data or {}
        )

        speed = speed_data.get("speed", 0.0)
        distance = speed_data.get("distance")

        # Calculate animation delay from fuzzy speed.
        animation_delay = calculate_animation_delay(speed)

        # Clear the previous drawing.
        axis.clear()

        # Draw the campus map.
        axis.imshow(
            campus.grid,
            cmap=campus_colours,
            vmin=0,
            vmax=3
        )

        # Draw the remaining A* route.
        if (
            robot.planned_path is not None
            and len(robot.planned_path) > 1
        ):

            route_rows = [
                position[0]
                for position in robot.planned_path
            ]

            route_cols = [
                position[1]
                for position in robot.planned_path
            ]

            axis.plot(
                route_cols,
                route_rows,
                color="#ff8c00",
                linewidth=2.5,
                linestyle="--",
                label="A* planned route"
            )

        # Draw the complete path travelled.
        if len(robot.movement_history) > 1:

            travelled_rows = [
                position[0]
                for position in robot.movement_history
            ]

            travelled_cols = [
                position[1]
                for position in robot.movement_history
            ]

            axis.plot(
                travelled_cols,
                travelled_rows,
                color="blue",
                linewidth=3,
                label="Path travelled"
            )

        # Mark the starting point.
        start_row, start_col = campus.start_position

        axis.scatter(
            start_col,
            start_row,
            color="blue",
            marker="s",
            s=100,
            label="Start"
        )

        # Mark the delivery destination.
        destination_row, destination_col = campus.destination

        axis.scatter(
            destination_col,
            destination_row,
            color="green",
            marker="*",
            s=250,
            label="Destination"
        )

        # Draw the robot.
        robot_row, robot_col = robot.position

        axis.scatter(
            robot_col,
            robot_row,
            color="black",
            edgecolors="white",
            linewidths=1.5,
            marker="o",
            s=180,
            label="CampusBot"
        )

        # Display grid coordinates.
        axis.set_xticks(range(campus.cols))
        axis.set_yticks(range(campus.rows))

        axis.set_xticklabels(range(campus.cols))
        axis.set_yticklabels(range(campus.rows))

        axis.grid(color="white", linewidth=0.8)

        axis.set_xlim(-0.5, campus.cols - 0.5)
        axis.set_ylim(campus.rows - 0.5, -0.5)

        # Retrieve robot statistics.
        status = robot.get_status()

        if distance is None:
            distance_text = "No movement"
        else:
            distance_text = f"{distance} grid cells"

        # Display current robot information.
        information = (
            f"Position: {robot.position}\n"
            f"Destination: {robot.destination}\n"
            f"Movements: {moves}\n"
            f"Fuzzy speed: {speed:.2f}%\n"
            f"Obstacle distance: {distance_text}\n"
            f"A* planning: {status['planning_count']}\n"
            f"Replanning: {status['replanning_count']}\n"
            f"Status: {last_result['status']}"
        )

        axis.set_title(
            "CampusBot AI - Autonomous Campus Delivery",
            fontsize=15,
            fontweight="bold"
        )

        axis.text(
            1.02,
            0.95,
            information,
            transform=axis.transAxes,
            verticalalignment="top",
            fontsize=10,
            bbox={
                "boxstyle": "round",
                "facecolor": "white",
                "alpha": 0.9
            }
        )

        # Add map legend.
        legend_items = [
            Patch(facecolor="#d9eaf7", label="Road"),
            Patch(facecolor="#a8d5a2", label="Grass"),
            Patch(facecolor="#777777", label="Building"),
            Patch(facecolor="#e63946", label="Obstacle"),

            Line2D(
                [0], [0],
                color="blue",
                linewidth=3,
                label="Path travelled"
            ),

            Line2D(
                [0], [0],
                color="#ff8c00",
                linewidth=2.5,
                linestyle="--",
                label="Remaining A* route"
            )
        ]

        axis.legend(
            handles=legend_items,
            loc="upper left",
            fontsize=8
        )

        # Update the drawing.
        figure.canvas.draw_idle()

        # Stop when the robot reaches its destination.
        if last_result["status"] == "ARRIVED":

            print("DELIVERY SUCCESSFUL!")
            print("Final position:", robot.position)
            break

        # Stop if the robot cannot continue safely.
        if last_result["status"] in (
            "WAIT",
            "STOPPED",
            "STOP",
            "REJECTED"
        ):

            print(
                "Simulation stopped:",
                last_result["message"]
            )

            break

        # Adjust animation speed using fuzzy logic.
        if animation_delay is None:

            print("Robot stopped by fuzzy safety control.")
            break

        plt.pause(animation_delay)

    else:
        print("Simulation stopped: maximum movement limit reached.")

    # Display final results.
    final_status = robot.get_status()

    # Calculate the total journey cost.
    total_path_cost = sum(
        campus.get_movement_cost(position)
        for position in robot.movement_history[1:]
    )

    print("\nSIMULATION RESULTS")
    print("------------------")
    print("Final position:", final_status["position"])
    print("Delivery complete:", final_status["delivery_complete"])
    print("Total movements:", final_status["total_movements"])
    print(f"Total path cost: {total_path_cost:.2f}")
    print("A* planning operations:", final_status["planning_count"])
    print("Replanning operations:", final_status["replanning_count"])

    if robot.last_speed_data is not None:
        print(
            "Final fuzzy speed:",
            f"{robot.last_speed_data['speed']:.2f}%"
        )

    axis.set_title(
        "CampusBot AI - Delivery Complete"
        if robot.delivery_complete
        else "CampusBot AI - Simulation Stopped"
    )

    plt.ioff()
    plt.show()

 