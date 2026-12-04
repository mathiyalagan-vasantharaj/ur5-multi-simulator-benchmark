# ur5-multi-simulator-benchmark

Benchmark of a **UR5** robot arm performing six manipulation tasks in several physics simulators, under identical task definitions and metrics.

| Simulator | Runtime | Status |
|---|---|---|
| Gazebo Harmonic (ROS 2 Jazzy, ros2_control, MoveIt 2) | Docker | planned |
| MuJoCo 3.17 | Docker (Python 3.11) | planned |
| PyBullet 3.2.7 | Docker (Python 3.11) | planned |
| Isaac Sim | host, optional | optional |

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

## Running (MuJoCo and PyBullet)

Images come from `robotics-dev-environments` (`./scripts/build-python-sims.sh`). `robotics-ur5-bench` contains both simulators and pytest.

```bash
IMG=robotics-ur5-bench:latest
docker run --rm --network none -v "$PWD":/workspace \
  -e ROBOTICS_IMAGE_ID=$(docker image inspect -f '{{.Id}}' $IMG) -e GIT_COMMIT=$(git rev-parse HEAD) \
  $IMG bash -c 'python3 -m pytest -q && python3 -m experiments.run_joint_tracking --simulator mujoco \
                && python3 -m experiments.run_joint_tracking --simulator pybullet'
```

**Validation experiment** (`experiments/configurations/validation_joint_tracking.yaml`): the same UR5 model, controller (PD + each simulator's own gravity/Coriolis compensation), trajectory and 1 ms timestep in every simulator. It checks that the simulators are set up equivalently before the six tasks are implemented.

## Robot model

`models/ur5/` holds one UR5 URDF generated from the official `ur_description` package (see `models/ur5/SOURCE.md`). All simulators load this file; nobody hand-edits a per-simulator copy.

## Reporting rule

Only results produced by committed code and configs are reported; every result records the simulator version, image ID and config file.

## License

[MIT](LICENSE). Robot models and simulators keep their own licenses (e.g. the UR description is BSD-3-Clause); see `THIRD_PARTY.md` once third-party assets are added.
