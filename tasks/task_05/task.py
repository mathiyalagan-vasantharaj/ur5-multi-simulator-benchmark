"""Task 5 (path planning): pick-and-place with an optimized path.

Source: the original project implementation `ur5_path_planning_v5_enhanced_outputs.py` (same start/goal joint
configurations, obstacle, safe-waypoint candidates, interpolation counts and ranking). Collision checking uses
the exact distance to the robot's collision meshes (common/collision.py) instead of PyBullet contact points, so
the planner is simulator-independent. The chosen path is then executed with the product box in each simulator.
"""
from __future__ import annotations

import itertools

import numpy as np

from common.collision import RobotCollisionModel
from common.scene import Body, Scene
from tasks.framework import Plan, Runner

NAME = "task_05_path_planned_pick_and_place"
PARAMS = {
    "q_start": [-1.102407, -0.525261, -0.795183, -0.250352, -1.570796, -2.673203],
    "q_goal": [0.982560, -0.970519, 0.000000, -0.617988, -1.569492, -0.588225],
    "safe_waypoints": [
        [-1.007738, -0.363239, -1.230818, 0.023262, -1.570796, -2.578535],
        [-1.218892, -0.735876, -0.407891, -0.427129, -1.570786, -2.789690],
        [-1.439050, -0.954614, 0.000000, -0.627669, -1.569949, -3.009841],
        [0.892591, -0.928458, 0.000000, -0.671444, -1.568629, -0.678174],
        [0.822784, -0.889293, 0.000000, -0.722602, -1.567699, -0.747949],
        [0.698933, -0.847268, 0.000000, -0.761475, -1.567917, -0.871808],
        [-1.369451, -0.970519, 0.000000, -0.617988, -1.569492, -2.940236],
        [-1.261119, -0.928458, 0.000000, -0.671444, -1.568629, -2.831884],
        [1.030757, -1.065360, 0.000000, -0.537183, -1.568480, -0.540002],
    ],
    "obstacle_center": [0.45, 0.00, 0.52],
    "obstacle_radius": 0.08,
    "steps_direct": 180, "steps_one_waypoint": 90, "steps_two_waypoints": 70,
    "product_box_size": [0.12, 0.12, 0.08], "product_box_mass": 0.3,
    "goal_pad_size": [0.16, 0.16, 0.05],
    "grasp_gap": 0.005,
    "move_duration_s": 6.0, "settle_s": 0.5, "after_release_s": 1.5,
    "place_tolerance_xy_m": 0.04,
}


def _interp(q1, q2, steps):
    q1, q2 = np.asarray(q1, float), np.asarray(q2, float)
    return np.array([q1 + (q2 - q1) * i / (steps - 1) for i in range(steps)])


def _join(segments):
    out = list(segments[0])
    for seg in segments[1:]:
        out.extend(seg[1:])
    return np.array(out)


def evaluate_path(cm: RobotCollisionModel, path: np.ndarray, p=PARAMS) -> dict:
    d = np.array([cm.sphere_distance(q, p["obstacle_center"], p["obstacle_radius"]) for q in path])
    second = path[2:] - 2 * path[1:-1] + path[:-2]
    return {"samples": len(path),
            "path_length_joint_space": float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
            "smoothness_cost": float(np.linalg.norm(second, axis=1).sum()),
            "collision_samples": int((d < 0).sum()),
            "min_obstacle_distance_m": float(d.min()),
            "success": bool((d >= 0).all())}


def plan(urdf: str, p=PARAMS) -> dict:
    """The original v5 method: direct path vs. best one- or two-waypoint path."""
    cm = RobotCollisionModel(urdf)
    qs, qg, wps = np.array(p["q_start"]), np.array(p["q_goal"]), [np.array(w) for w in p["safe_waypoints"]]
    direct = evaluate_path(cm, _interp(qs, qg, p["steps_direct"]))
    cands = []
    for i, w in enumerate(wps):
        n = p["steps_one_waypoint"]
        path = _join([_interp(qs, w, n), _interp(w, qg, n)])
        cands.append((evaluate_path(cm, path), [i + 1], [qs, w, qg]))
    for i, j in itertools.permutations(range(len(wps)), 2):
        n = p["steps_two_waypoints"]
        path = _join([_interp(qs, wps[i], n), _interp(wps[i], wps[j], n), _interp(wps[j], qg, n)])
        cands.append((evaluate_path(cm, path), [i + 1, j + 1], [qs, wps[i], wps[j], qg]))
    key = lambda c: (c[0]["collision_samples"], c[0]["path_length_joint_space"], c[0]["smoothness_cost"])  # noqa: E731
    best = sorted(cands, key=key)[0]
    return {"direct": direct, "best": {**best[0], "waypoints": best[1]}, "best_keyframes": best[2],
            "candidates_evaluated": len(cands)}


def prepare(urdf: str) -> dict:
    return plan(urdf)


def context_summary(ctx: dict) -> dict:
    return {"direct": ctx["direct"], "best": ctx["best"], "candidates_evaluated": ctx["candidates_evaluated"]}


def scene_for(kin, p=PARAMS) -> tuple[Scene, dict]:
    _, ps = kin.fk(np.array(p["q_start"]))
    _, pg = kin.fk(np.array(p["q_goal"]))
    bx, by, bz = p["product_box_size"]
    box_c = ps - [0, 0, p["grasp_gap"] + bz / 2]
    pad_top = pg[2] - p["grasp_gap"] - bz
    gx, gy, gz = p["goal_pad_size"]
    s = Scene(bodies=[
        Body("obstacle", "sphere", (p["obstacle_radius"],), tuple(p["obstacle_center"]), rgba=(1, 0, 0, 1)),
        Body("product_box", "box", (bx, by, bz), tuple(box_c), mass=p["product_box_mass"], rgba=(0, 0.2, 1, 1)),
        Body("start_pedestal", "box", (0.10, 0.10, box_c[2] - bz / 2), (ps[0], ps[1], (box_c[2] - bz / 2) / 2)),
        Body("goal_pad", "box", (gx, gy, gz), (pg[0], pg[1], pad_top - gz / 2), rgba=(0, 1, 0, 1)),
        Body("goal_pedestal", "box", (0.12, 0.12, pad_top - gz), (pg[0], pg[1], (pad_top - gz) / 2)),
    ])
    return s, {"pad_xy": pg[:2], "box_rest_z": pad_top + bz / 2}


def _box_sphere_distance(pos, R, size, c, r):
    local = R.T @ (np.asarray(c) - pos)
    closest = np.clip(local, -np.asarray(size) / 2, np.asarray(size) / 2)
    return float(np.linalg.norm(local - closest)) - r


def run_trial(simulator: str, urdf: str, trial: int, plan_result: dict, p=PARAMS) -> dict:
    from common.scene import quat_to_mat
    from common.dynamics import UrdfDynamics
    from tasks.framework import Kinematics
    kin0 = Kinematics(UrdfDynamics(urdf))
    scene, info = scene_for(kin0, p)
    run = Runner(simulator, urdf, scene)
    cm = RobotCollisionModel(urdf, run.dyn)
    keys = plan_result["best_keyframes"]
    run.reset(np.array(p["q_start"]))
    pl = Plan(np.array(p["q_start"]))
    pl.hold(p["settle_s"])
    pl.event("attach")
    lengths = [np.linalg.norm(np.asarray(b) - np.asarray(a)) for a, b in zip(keys, keys[1:])]
    for k, ln in zip(keys[1:], lengths):
        pl.joint_move(k, p["move_duration_s"] * ln / sum(lengths))
    pl.event("release")
    pl.hold(p["after_release_s"])
    clear = {"robot": np.inf, "box": np.inf}

    def on_event(ev, q, qd):
        if ev[0] == "attach":
            run.attach("product_box", q[:6])
        else:
            run.release("product_box", q[:6], qd[:6])

    def on_tick(k, t, q, qd):
        if k % 5 == 0:
            clear["robot"] = min(clear["robot"], cm.sphere_distance(q[:6], p["obstacle_center"], p["obstacle_radius"]))
            pos, quat = run.sim.body_pose("product_box")
            clear["box"] = min(clear["box"], _box_sphere_distance(pos, quat_to_mat(quat), p["product_box_size"],
                                                                  p["obstacle_center"], p["obstacle_radius"]))

    run.run_plan(pl, on_event, on_tick)
    pos, _ = run.sim.body_pose("product_box")
    place_err = float(np.linalg.norm(pos[:2] - info["pad_xy"]))
    placed = place_err < p["place_tolerance_xy_m"] and abs(pos[2] - info["box_rest_z"]) < 0.01
    m = run.metrics()
    m.update({
        "task": NAME, "trial": trial,
        "planned_waypoints": plan_result["best"]["waypoints"],
        "executed_min_robot_obstacle_distance_m": round(clear["robot"], 5),
        "executed_min_box_obstacle_distance_m": round(clear["box"], 5),
        "place_error_xy_m": round(place_err, 5),
        "box_final_z_m": round(float(pos[2]), 5),
        "task_duration_s": round(p["move_duration_s"], 3),
        "success": bool(placed and clear["robot"] > 0 and m["physics_failure"] is None),
    })
    run.sim.close()
    return m

