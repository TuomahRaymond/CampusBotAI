
"""
CampusBot AI - Visual Simulation Runner

Starts the campus environment, creates the robot,
and launches the graphical delivery simulation.
"""

from src.simulation.campus import Campus
from src.agent.robot_agent import RobotAgent
from src.visualization.robot_visualizer import run_delivery_simulation


def main():

    # 1. Create the campus environment.
    campus = Campus()

    # 2. Create the intelligent robot agent.
    robot = RobotAgent(campus)

    # 3. Run the graphical delivery simulation.
    run_delivery_simulation(
        campus,
        robot,
        introduce_obstacle=True
    )


if __name__ == "__main__":
    main()
