"""Run the joint-tracking validation in one simulator and write raw CSV + JSON summary.

Usage: python3 -m experiments.run_joint_tracking --simulator mujoco [--config ...] [--out experiments/raw_data]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import yaml

from common.control import pd_with_bias
from common.results import provenance, write_run
from common.trajectory import quintic
from common.urdf import revolute_effort_limits
from simulators.registry import make_adapter

ROOT = Path(__file__).resolve().parents[1]


def run(simulator: str, config_path: Path) -> tuple[list[str], list[list[float]], dict]:
    cfg = yaml.safe_load(config_path.read_text())
    urdf = str(ROOT / cfg["robot_urdf"])
    sim = make_adapter(simulator)
    sim.load_robot(urdf, cfg["timestep_s"])
    names = [j.name for j in sim.joints()]
    effort = np.array([revolute_effort_limits(urdf)[n] for n in names])
    q0, q1 = np.array(cfg["q_start"]), np.array(cfg["q_goal"])
    kp, kd = np.array(cfg["kp"], float), np.array(cfg["kd"], float)
    sim.reset(q0)
    total = cfg["move_duration_s"] + cfg["hold_duration_s"]
    steps = int(round(total / cfg["timestep_s"]))
    rows, errs = [], []
    step_wall = 0.0
    wall0 = time.perf_counter()
    for _ in range(steps):
        t = sim.sim_time
        q, qd = sim.joint_state()
        q_ref, qd_ref = quintic(q0, q1, cfg["move_duration_s"], t)
        tau = pd_with_bias(q, qd, q_ref, qd_ref, kp, kd, sim.bias_torques(), effort)
        sim.apply_torques(tau)
        s0 = time.perf_counter()
        sim.step()
        step_wall += time.perf_counter() - s0
        errs.append(q_ref - q)
        rows.append([round(t, 6), *q_ref.round(6), *q.round(6), *tau.round(4)])
    wall = time.perf_counter() - wall0
    q_final, _ = sim.joint_state()
    errs = np.array(errs)
    summary = {
        **provenance(sim.version(), str(config_path.relative_to(ROOT))),
        "joints": names,
        "steps": steps,
        "sim_time_s": round(sim.sim_time, 6),
        "wall_time_s": round(wall, 4),
        # Whole control loop (includes controller and, for Gazebo, the Python RNEA) vs. simulator stepping only.
        "real_time_factor": round(sim.sim_time / wall, 2),
        "step_wall_time_s": round(step_wall, 4),
        "step_real_time_factor": round(sim.sim_time / step_wall, 2),
        "rms_tracking_error_rad": np.sqrt((errs**2).mean(axis=0)).round(6).tolist(),
        "max_tracking_error_rad": float(np.abs(errs).max().round(6)),
        "final_error_rad": float(np.abs(q1 - q_final).max().round(6)),
        "moving_mass_kg": round(sim.moving_mass(), 4),
    }
    sim.close()
    header = ["t"] + [f"q_ref_{n}" for n in names] + [f"q_{n}" for n in names] + [f"tau_{n}" for n in names]
    return header, rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulator", required=True, choices=["mujoco", "pybullet", "gazebo"])
    ap.add_argument("--config", default=str(ROOT / "experiments/configurations/validation_joint_tracking.yaml"))
    ap.add_argument("--out", default=str(ROOT / "experiments/raw_data"))
    a = ap.parse_args()
    header, rows, summary = run(a.simulator, Path(a.config).resolve())
    stem = f"validation_joint_tracking_{a.simulator}"
    c, j = write_run(Path(a.out), stem, header, rows, summary)
    print(f"{a.simulator}: rms={summary['rms_tracking_error_rad']} max={summary['max_tracking_error_rad']} "
          f"final={summary['final_error_rad']} rtf={summary['real_time_factor']} step_rtf={summary['step_real_time_factor']} "
          f"-> {c.name}, {j.name}")


if __name__ == "__main__":
    main()
