# ur5-multi-simulator-benchmark

Benchmark of a **UR5** robot arm performing six manipulation tasks in several physics simulators, under identical task definitions and metrics.

| Simulator | Runtime | Status |
|---|---|---|
| Gazebo Harmonic 8.15 (gz-sim Python API, DART; Ubuntu 22.04 image, no ROS) | Docker | adapter validated |
| MuJoCo 3.17 | Docker (Python 3.11) | adapter validated |
| PyBullet 3.2.7 | Docker (Python 3.11) | adapter validated |
| Isaac Sim | host, optional | optional |

## Status (2026-12-05)

- **On `main`:** simulator adapters for MuJoCo, PyBullet and Gazebo, shared dynamics, and a validated joint-tracking experiment ([report](reports/validation/joint-tracking.md)).
- **On branch `feature/six-tasks` (work in progress, paused):** scene and collision infrastructure, Task 5 reproducing the original optimised path, and draft implementations of Tasks 1, 3 and 4 (single trials only). Tasks 2 and 6 are not implemented yet. No multi-trial results have been published.

## Tasks

| # | Task |
|---|---|
| 01 | [Precision peg-in-hole](tasks/task_01/) |
| 02 | [Perception-based colour sorting](tasks/task_02/) |
| 03 | [Dynamics: pendulum balancing](tasks/task_03/) |
| 04 | [Repetitive hammering / tapping](tasks/task_04/) |
| 05 | [Path-planned pick-and-place](tasks/task_05/) |
| 06 | [Conveyor pick-and-place](tasks/task_06/) |

## Planned metrics

Success rate over repeated trials, task duration, CPU / RAM usage, trajectory smoothness, physics stability and real-time factor.

## Layout

```
common/          simulator-independent code (SimulatorAdapter interface, metrics, logging)
simulators/      one adapter per simulator: gazebo/ mujoco/ pybullet/ isaac/
tasks/           task_01 … task_06: specification and task logic
experiments/
  configurations/   YAML experiment configs (one per task × simulator)
  raw_data/         raw logs and CSVs, never edited by hand
  processed_data/   derived tables and plots, regenerated from raw_data
reports/         tasks/ (one report per task), final/ (cross-simulator comparison)
docs/            design notes
tests/           unit and integration tests
```

Environments (Docker images) come from the companion repository `robotics-dev-environments`.

## Running

The benchmark runs in the two environments from `robotics-dev-environments` (this repository is mounted at
`/workspace/ur5-multi-simulator-benchmark` in both): `robotics-humble` has MuJoCo, PyBullet and pytest; `px4-sitl`
has the Gazebo Harmonic Python bindings and pytest. Run from the repository folder on the host:

MuJoCo and PyBullet (`robotics-humble`):

```bash
IMG=robotics-humble:latest
~/robotics-humble/run.sh start
~/robotics-humble/run.sh exec env ROBOTICS_IMAGE_ID=$(docker image inspect -f '{{.Id}}' $IMG) GIT_COMMIT=$(git rev-parse HEAD) \
  bash -c 'cd /workspace/ur5-multi-simulator-benchmark && python3 -m pytest -q \
           && python3 -m experiments.run_joint_tracking --simulator mujoco \
           && python3 -m experiments.run_joint_tracking --simulator pybullet'
```

Gazebo (Python API, no ROS in the loop; `px4-sitl`):

```bash
IMG=px4-sitl:latest
~/px4-sitl/run.sh start
~/px4-sitl/run.sh exec env ROBOTICS_IMAGE_ID=$(docker image inspect -f '{{.Id}}' $IMG) GIT_COMMIT=$(git rev-parse HEAD) \
  bash -c 'cd /workspace/ur5-multi-simulator-benchmark && python3 -m pytest -q \
           && python3 -m experiments.run_joint_tracking --simulator gazebo'
```

Interactive alternative: `robotics` (or `px4`), then `cd /workspace/ur5-multi-simulator-benchmark`.

Tests that need a simulator missing from the current image are skipped; every simulator is compared with the same URDF reference (`common/dynamics.py`), so equivalence holds across images.

**Validation experiment** (`experiments/configurations/validation_joint_tracking.yaml`): the same UR5 model, controller (PD + gravity/Coriolis compensation: the simulator's own for MuJoCo and PyBullet, the shared URDF dynamics for Gazebo), trajectory and 1 ms timestep in every simulator. It checks that the simulators are set up equivalently before the six tasks are implemented. Result: all three agree to round-off; see [`reports/validation/joint-tracking.md`](reports/validation/joint-tracking.md).

## Robot model

`models/ur5/` holds one UR5 URDF generated from the official `ur_description` package (see `models/ur5/SOURCE.md`). All simulators load this file; nobody hand-edits a per-simulator copy.

## Reporting rule

Only results produced by committed code and configs are reported; every result records the simulator version, image ID and config file.

## License

[MIT](LICENSE). Robot models and simulators keep their own licenses (e.g. the UR description is BSD-3-Clause); see `THIRD_PARTY.md` once third-party assets are added.
