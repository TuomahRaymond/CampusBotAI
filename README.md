# CampusBot AI – Autonomous Campus Delivery Robot

A simulated autonomous campus delivery robot that combines campus-grid modelling, sensor simulation, A* route planning, fuzzy-logic speed control, rule-based reasoning, and machine-learning experiments.

> **Project status:** The documented simulation evaluation completed 30 delivery tasks with 30 successful deliveries. Fifteen tasks included dynamic obstacles, and all 15 triggered verified replanning events. These are results from the current simulated environment—not physical-robot or safety-certification results.

## 1. Project objectives

- Model a simplified university campus as a two-dimensional grid.
- Simulate a robot sensing nearby obstacles and terrain.
- Plan routes using Breadth-First Search (BFS), Uniform Cost Search (UCS), and A*.
- Use fuzzy logic to calculate a simulated speed command from obstacle distance.
- Apply rule-based safety decisions and an emergency-stop mechanism.
- Explore machine-learning approaches: Logistic Regression, Perceptron, and a one-hidden-layer Multi-Layer Perceptron (MLP).
- Evaluate repeated delivery scenarios and report reproducible performance metrics.

## 2. Main technologies

- Python 3.13 (the development environment used for this project)
- NumPy
- pandas
- Matplotlib
- scikit-learn (permitted for dataset utilities, splitting/preprocessing and reference comparisons)
- SciPy and scikit-fuzzy (supporting/cross-checking fuzzy logic where used)
- pytest

The core search and neural-network learning implementations are written using Python/NumPy rather than TensorFlow or PyTorch.

## 3. Architecture

The system follows a Sense–Plan–Control–Act cycle:

1. **Sense:** `RobotSensors` gathers simulated information about adjacent cells and nearby obstacles.
2. **Plan:** `RobotAgent` obtains or reuses an A* route and replans when a remaining route cell becomes blocked.
3. **Control:** `FuzzySpeedController` maps obstacle distance to a simulated speed percentage.
4. **Act:** The agent validates the next adjacent cell and refuses movement into blocked cells.

The campus uses a 15 × 20 grid in the standard configuration. Roads have movement cost 1.0, grass has movement cost 2.5, and buildings/obstacles are impassable. The standard start and destination are `(1, 1)` and `(13, 18)`; the evaluation script selects road positions for individual tasks.

## 4. Repository layout

```text
CampusBotAI/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── agent/
│   ├── learning/
│   ├── reasoning/
│   ├── search/
│   ├── simulation/
│   └── visualization/
├── tests/
├── reports/
├── results/
├── evaluate_deliveries.py
├── run_visual_simulation.py
├── compare_search.py
├── train_logistic_regression.py
├── train_perceptron.py
├── train_mlp.py
├── requirements.txt
└── README.md
```

Some standalone test and experiment scripts may also be located in the project root.

## 5. Installation (Windows CMD)

Open Command Prompt and move to the project folder:

```cmd
cd %USERPROFILE%\Desktop\CampusBotAI
```

Create and activate a virtual environment if one does not already exist:

```cmd
python -m venv venv
venv\Scripts\activate
```

Upgrade pip and install the project's pinned dependencies:

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If `requirements.txt` is not yet populated or a dependency is missing, install the packages used by the project:

```cmd
python -m pip install numpy pandas matplotlib scikit-learn scipy scikit-fuzzy pytest
```

Verify the environment:

```cmd
python --version
python test_installation.py
```

Use the same Python interpreter for installation and execution. Activate the virtual environment before running any project command.

## 6. Running the project

### Run the animated campus simulation

```cmd
python run_visual_simulation.py
```

The visualizer displays the campus grid, robot movement, planned route and a simulated dynamic-obstacle event. The fuzzy speed output changes the animation delay; it is not a measured physical velocity.

### Compare search algorithms

```cmd
python compare_search.py
```

This compares BFS, UCS and A* on the configured campus. BFS minimises the number of edges on an unweighted grid; UCS and A* account for movement costs.

### Train the machine-learning experiments

```cmd
python train_logistic_regression.py
python train_perceptron.py
python train_mlp.py
```

These experiments use a generated synthetic safety dataset. Its labels are generated from programmed rules and must not be described as real-world sensor ground truth.

### Run the 30-task delivery evaluation

```cmd
python -m py_compile evaluate_deliveries.py
python evaluate_deliveries.py
```

The evaluation uses random seed 42 and records task-level results in `results/delivery_evaluation.csv` and summary statistics in `results/delivery_evaluation_summary.json`. It also generates six PNG charts. The validated run reported 30/30 successful deliveries and 15/15 verified dynamic-obstacle replans.

### Run tests

Run the complete suite:

```cmd
pytest -v
```

Run selected tests where required:

```cmd
python test_agent.py
python test_robot_navigation.py
python test_logistic_regression.py
python test_perceptron.py
python test_mlp.py
```

The full regression run previously completed with 94 passed tests and one non-fatal Matplotlib Agg warning. Re-run tests after making code changes and record the current output rather than relying on an earlier run.

## 7. Evaluation metrics

- **Delivery success rate:** successful tasks divided by all tasks × 100.
- **Path cost:** sum of the terrain costs of cells entered during a successful delivery.
- **Replanning events:** number of times the agent recalculates a route after a remaining route cell becomes blocked.
- **Safety stops:** explicit STOP/STOPPED decisions and safety-guardrail rejections recorded by the evaluation harness.
- **Movement count:** number of successful cell-to-cell movements.

The evaluation's safety-stop count is an observed event count in this simulation. Zero recorded stops does not prove that the robot is safe in physical deployment.

## 8. Reported experiment results

| Metric | Result |
|---|---:|
| Delivery tasks | 30 |
| Successful deliveries | 30 |
| Failed deliveries | 0 |
| Delivery success rate | 100.0% |
| Average successful path cost | 14.9 |
| Average movements per task | 13.7 |
| Total replanning events | 15 |
| Average replanning per task | 0.5 |
| Dynamic-obstacle tasks | 15 |
| Obstacles successfully added | 15 |
| Obstacle replans verified | 15 |
| Recorded safety stops | 0 |
| Random seed | 42 |

The results are specific to the campus grid, route selection, obstacle-injection policy, and code version used for the experiment.

## 9. Results files and charts

The delivery evaluation writes:

```text
results/
├── delivery_evaluation.csv
├── delivery_evaluation_summary.json
├── delivery_success_rate.png
├── delivery_path_cost.png
├── delivery_replanning.png
├── delivery_movements.png
├── delivery_safety_stops.png
└── dynamic_obstacle_replanning.png
```

Earlier machine-learning experiments also produce model files, JSON metrics and plots, including Logistic Regression, Perceptron and MLP artifacts. Preserve the raw outputs and keep a copy of the exact code and seed used to produce them.

An optional `organize_results.py` helper is supplied in this deliverables package. Copy it into the project root and run:

```cmd
python organize_results.py
```

It copies known artifacts into labelled subfolders while leaving the original `results` files in place.

## 10. Reproducibility and limitations

- Keep the random seeds fixed when reproducing the reported experiment.
- Preserve the evaluation CSV and JSON alongside the plots.
- Record Python and package versions when producing a final submission.
- The campus is a simplified grid, not a surveyed campus map.
- Sensors are simulated and use grid-cell distances, not calibrated physical measurements.
- Fuzzy speed is a simulation/control command, not physical speed.
- The learning dataset is synthetic; its scores do not establish real-world hazard-detection accuracy.
- The project has not demonstrated hardware navigation, battery endurance, localization accuracy, network reliability, or certified functional safety.
- A successful simulation is evidence of behaviour under the tested scenarios only.

## 11. Suggested next steps

1. Replace the grid with a surveyed campus map.
2. Integrate physical sensors and a localization method.
3. Validate obstacle detection using measured data.
4. Test repeated scenarios with varied obstacle positions and multiple seeds.
5. Add a hardware-in-the-loop evaluation and document failures as well as successes.
6. Maintain a versioned dataset and experiment log.

## 12. Academic integrity and contribution record

Institution: Catholic University of Ghana, Sunyani-Fiapre
Programme: BSc. Computer Science / AI]
Supervisor / Lecturer: Prof. Adeboyor Adekoya Felix
Project Date: December 2026

### Group Members & Contributions

| Name           | Index Number |    Role / Component Implemented |

| Tuomah Raymond | UGR0202310096 | Campus grid modelling, A* route planning, and repository integration |Machine learning models (Logistic Regression, Perceptron, MLP) and evaluation 
| Boateng Benedict |UGR0202310095 | Fuzzy-logic speed controller and safety reasoning rules |
  

All simulation environments, datasets, and test suites were developed and verified for this coursework submission. No physical hardware deployment or real-world safety certification is claimed.
