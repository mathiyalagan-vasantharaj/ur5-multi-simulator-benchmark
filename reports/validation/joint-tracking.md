# Validation: cross-simulator joint tracking

**Question:** before the six tasks are implemented, do MuJoCo, PyBullet and Gazebo receive the same UR5 model, controller and timestep?

**Setup:** `experiments/configurations/validation_joint_tracking.yaml`.
- **Robot:** UR5 from `models/ur5/ur5.urdf`; fixed base, contacts disabled, gravity −9.81 m/s².
- **Timestep:** 1 ms.
- **Motion:** a 2 s rest-to-rest quintic move from `q_start` to `q_goal`, then a 1 s hold.
- **Controller:** PD with 8 Hz bandwidth per joint, critically damped and inertia-scaled, plus gravity/Coriolis compensation torques:
  - MuJoCo and PyBullet: each simulator's own inverse dynamics.
  - Gazebo has no inverse-dynamics API, so it uses `common/dynamics.py`, a recursive Newton-Euler implementation on the same URDF. It matches MuJoCo's dynamics to 1×10⁻⁹ (`tests/test_dynamics.py`).
- **Code commit:** `dd17bcd`.
- **Images:**
  - `robotics-ur5-bench` (`e47513df961b`) for MuJoCo and PyBullet;
  - `robotics-ros-jazzy-gazebo` (`c03e3ef6f9a6`) for Gazebo, through the gz-sim Python API with no ROS in the loop.
- **Image availability (2026-12-05):** `c03e3ef6f9a6` was removed from the reference machine when ROS 2 Jazzy was dropped there; rebuild it from `robotics-dev-environments` tag `v0.1.0` (`scripts/build-jazzy.sh`). Gazebo runs now use `robotics-gazebo-harmonic` (same gz-sim 8 series, no ROS). `e47513df961b` is kept locally as `robotics-ur5-bench:20261204`.

## Results (`experiments/raw_data/validation_joint_tracking_*.json`)

| | mujoco 3.17.0 | pybullet 3.2.7 | gazebo gz-sim 8.15.0 (DART) |
|---|---|---|---|
| Moving mass (kg) | 17.0489 | 17.0489 | 17.0489 |
| RMS tracking error per joint (rad) | 0.000393, 0.000099, 0.000083, 0.000167, 0.001405, 0.000055 | identical | identical |
| Max tracking error (rad) | 0.002389 | 0.002389 | 0.002389 |
| Final error after 1 s hold (rad) | < 5×10⁻⁷ | < 5×10⁻⁷ | < 5×10⁻⁷ |
| Real-time factor, whole control loop | 55.51 | 31.72 | 0.44 |
| Real-time factor, simulator step only | 381.73 | 130.65 | 1.38 |

**Cross-checks:**
- **MuJoCo vs PyBullet:** at full double precision, the joint trajectories differ by at most 2.2×10⁻¹⁶ rad.
- **MuJoCo vs Gazebo:** in the CSVs (precision 1×10⁻⁶), every `q`, `q_ref` and `tau` sample is identical except for differences of at most 1×10⁻⁶ (one rounding unit).
- **Negative control:** running MuJoCo at a 2 ms timestep gives differences of 2.3×10⁻⁵ rad, so the comparison does detect real changes.

## Interpretation
- **The setup is equivalent.** Without contacts, all three engines integrate the same rigid-body equations (semi-implicit Euler at 1 ms) from the same model, and they agree to round-off. So the shared model, adapters and controller are equivalent across simulators.
- **Where differences will come from.** In the benchmark, simulators will differ in their **contact and constraint solvers, friction and actuator models**. The six tasks exercise these; this experiment deliberately excludes them.
- **Timing is not a performance result.** Real-time factors here are indicative only: one run each, CPU governor not fixed, and they vary between runs (an earlier MuJoCo run gave 51.7, then 38.6).
- **Gazebo's slow loop:**
  - Its whole-loop speed is dominated by the Python dynamics calculation (1.6 ms per call).
  - Even its step-only time includes waking Gazebo's server thread for every 1 ms step.
  - The same server runs 3000 steps at 21× real time when called in a tight loop.
- **Fair speed comparisons need:** a compiled dynamics library or Gazebo's own controller plugins, repeated runs, and a fixed governor.

## Issues found and fixed during validation
1. **Inertia-less frame links.** PyBullet assigns 1 kg to URDF links without `<inertial>` (the frames `flange`, `tool0` and `ft_frame`); MuJoCo assigns 0 kg. That made the arm 3 kg heavier in PyBullet. Fixed in the shared model by giving these links an explicit negligible inertia.
2. **Unstable gains.** The initial uniform gains were unstable in MuJoCo's explicit integration for the light wrist joint (M₆₆ = 1.3×10⁻⁴ kg m²). Fixed with inertia-scaled gains.
3. **Gazebo stepping.**
   - A blocking paused `Server.run` never completes. Entities are now resolved on the first real step.
   - ROS's `launch_testing` pytest plugin prevents test collection, so tests run with `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`.
