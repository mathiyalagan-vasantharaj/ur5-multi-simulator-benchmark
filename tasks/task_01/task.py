"""Task 1 (precision): peg-in-hole.

Source: original project brief (task type "Precision", example "Peg-in-Hole", focus "physics and contact accuracy";
kickoff focus areas: position/orientation accuracy, peg-to-hole alignment, contact dynamics during insertion,
success rate, completion time). Quantitative parameters below are this benchmark's definition.
A cylindrical peg is rigidly mounted on tool0 (the UR5 model has no gripper). The controller knows the hole
position with a seeded estimation error, so the peg may touch the hole edge and contact handling decides the outcome.
"""
from __future__ import annotations

import numpy as np

from common.scene import Body, Scene, ToolLink, cylinder_inertia, robot_with_tools
from tasks.framework import Q_HOME, R_DOWN, Plan, Runner

NAME = "task_01_peg_in_hole"
PARAMS = {
    "peg_radius": 0.010, "peg_length": 0.10, "peg_mass": 0.1, "peg_offset": 0.002,
    "clearance_per_side": 0.0015, "hole_depth": 0.04, "block_size": 0.12,
    "hole_nominal_xy": [0.45, 0.05], "hole_random_offset": 0.02,
    "estimate_error_sigma": 0.001,
    "approach_height": 0.05, "insert_depth": 0.035, "success_depth": 0.03,
    "approach_s": 2.5, "settle_s": 0.3, "insert_s": 3.5, "hold_s": 0.5,
}


def setup(urdf: str, trial: int, p=PARAMS):
    rng = np.random.default_rng(trial)
    hole = np.array(p["hole_nominal_xy"]) + rng.uniform(-p["hole_random_offset"], p["hole_random_offset"], 2)
    estimate = hole + rng.normal(0.0, p["estimate_error_sigma"], 2)
    r, L, m = p["peg_radius"], p["peg_length"], p["peg_mass"]
    c = p["peg_offset"] + L / 2
    peg = ToolLink("peg", "tool0", (0, 0, 0), (0, 0, 0), [("cylinder", (r, L), (0, 0, c), (0.8, 0.8, 0.8, 1))],
                   m, (0, 0, c), cylinder_inertia(m, r, L))
    robot, tmp = robot_with_tools(urdf, [peg])
    s, B, D = 2 * (r + p["clearance_per_side"]), p["block_size"], p["hole_depth"]
    w = (B - s) / 2
    x0, y0 = hole
    grey = (0.5, 0.5, 0.55, 1)
    scene = Scene(bodies=[
        Body("table", "box", (0.6, 0.8, 0.05), (0.45, 0.0, -0.025)),
        Body("block_xm", "box", (w, B, D), (x0 - s / 2 - w / 2, y0, D / 2), rgba=grey),
        Body("block_xp", "box", (w, B, D), (x0 + s / 2 + w / 2, y0, D / 2), rgba=grey),
        Body("block_ym", "box", (s, w, D), (x0, y0 - s / 2 - w / 2, D / 2), rgba=grey),
        Body("block_yp", "box", (s, w, D), (x0, y0 + s / 2 + w / 2, D / 2), rgba=grey),
    ])
    return robot, tmp, scene, hole, estimate, p["peg_offset"] + L


def run_trial(simulator: str, urdf: str, trial: int, _ctx=None, p=PARAMS) -> dict:
    robot, tmp, scene, hole, est, tip = setup(urdf, trial, p)
    run = Runner(simulator, robot, scene)
    kin = run.kin
    D = p["hole_depth"]

    def tool_target(xy, z_tip):
        return np.array([xy[0], xy[1], z_tip]) - R_DOWN @ np.array([0, 0, tip])

    q_above = kin.ik(tool_target(est, D + p["approach_height"]), R_DOWN, Q_HOME)
    run.reset(Q_HOME)
    pl = Plan(Q_HOME)
    pl.joint_move(q_above, p["approach_s"])
    pl.hold(p["settle_s"])
    n_before_insert = len(pl.q)
    pl.line(kin, tool_target(est, D - p["insert_depth"]), R_DOWN, p["insert_s"])
    pl.hold(p["hold_s"])
    run.run_plan(pl)
    q = np.array(run.log.q)[:, :6]
    tips = np.array([kin.fk(qi)[1] + kin.fk(qi)[0] @ [0, 0, tip] for qi in q[n_before_insert - 1::5]])
    t = np.array(run.log.t)[n_before_insert - 1::5]
    depth = D - tips[:, 2]
    lateral = np.linalg.norm(tips[:, :2] - hole, axis=1)
    inside = depth > 0
    reached = np.nonzero(depth >= p["success_depth"])[0]
    m = run.metrics()
    m.update({
        "task": NAME, "trial": trial,
        "estimate_error_m": round(float(np.linalg.norm(est - hole)), 6),
        "final_depth_m": round(float(depth[-1]), 5),
        "final_lateral_error_m": round(float(lateral[-1]), 6),
        "max_lateral_error_inside_m": round(float(lateral[inside].max()), 6) if inside.any() else None,
        "time_to_success_depth_s": round(float(t[reached[0]] - t[0]), 3) if len(reached) else None,
        "insertion_tracking_max_rad": round(float(np.abs(q[n_before_insert:] - np.array(run.log.q_ref)[n_before_insert:]).max()), 6),
        "task_duration_s": round(p["approach_s"] + p["settle_s"] + p["insert_s"] + p["hold_s"], 3),
    })
    m["success"] = bool(depth[-1] >= p["success_depth"] and m["physics_failure"] is None)
    run.sim.close()
    tmp.cleanup()
    return m
