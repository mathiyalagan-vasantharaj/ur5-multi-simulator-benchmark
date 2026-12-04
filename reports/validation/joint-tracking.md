# Validation: cross-simulator joint tracking (2026-12-04)

**Question:** are MuJoCo and PyBullet set up equivalently (same UR5 model, controller, timestep) before the six tasks are implemented?

**Setup:** `experiments/configurations/validation_joint_tracking.yaml`. UR5 from `models/ur5/ur5.urdf` (fixed base, contacts disabled, gravity −9.81 m/s²), 1 ms timestep, 2 s rest-to-rest quintic move from `q_start` to `q_goal`, then 1 s hold. Controller: PD (8 Hz bandwidth per joint, critically damped, inertia-scaled) + each simulator's own gravity/Coriolis torques. Image `robotics-ur5-bench` (`sha256:e47513df961b…`), code commit `35f07b4`.

## Results (`experiments/raw_data/validation_joint_tracking_*.json`)

| | MuJoCo 3.17.0 | PyBullet 3.2.7 |
|---|---|---|
| Moving mass | 17.0489 kg | 17.0489 kg |
| RMS tracking error per joint (rad) | 0.000393, 0.000099, 0.000083, 0.000167, 0.001405, 0.000055 | identical |
| Max tracking error | 0.002389 rad | 0.002389 rad |
| Final error after 1 s hold | < 5×10⁻⁷ rad | < 5×10⁻⁷ rad |
| Real-time factor (single core, headless) | 38.58 | 27.89 |

**Cross-check:** at full double precision the two joint trajectories differ by at most **2.2×10⁻¹⁶ rad** over 2000 steps. Negative control: the same comparison with MuJoCo at a 2 ms timestep differs by 2.3×10⁻⁵ rad, so the comparison is sensitive.

## Interpretation
- Without contacts, both engines integrate the same rigid-body equations (semi-implicit Euler at 1 ms) from the same model, and agree to round-off. The shared model, adapters and controller are therefore equivalent.
- Differences between simulators in the benchmark will come from **contact and constraint solvers, friction, and actuator models**, which the six tasks exercise; this experiment intentionally excludes them.
- Real-time factors are indicative only: one run each, CPU governor not fixed. An earlier identical run gave 51.7 (MuJoCo) and 28.4 (PyBullet), i.e. run-to-run variation is large; timing comparisons in the tasks need repeated runs and a fixed governor.

## Issues found and fixed during validation
1. PyBullet assigns 1 kg to URDF links without `<inertial>` (frames `flange`, `tool0`, `ft_frame`), MuJoCo 0 kg → +3 kg in PyBullet. Fixed in the shared model (explicit negligible inertia).
2. Initial uniform gains were unstable in MuJoCo's explicit integration for the light wrist joint (M₆₆ = 1.3×10⁻⁴ kg m²). Fixed with inertia-scaled gains.
