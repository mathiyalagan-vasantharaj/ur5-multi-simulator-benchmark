"""Task 3 (dynamics): pendulum balancing.

Source: original project brief (task type "Dynamics", example "Pendulum Balancing", focus "torque control,
stability"; kickoff focus areas: torque control, system stability, dynamic response, energy efficiency).
Quantitative parameters below are this benchmark's definition.
An inverted pendulum hangs on a passive (unactuated) joint at tool0. The arm moves the tool horizontally
(cart-pole principle) under an LQR law; joint torques come from computed-torque control on the full model.
"""
from __future__ import annotations

import numpy as np

from common.scene import Scene, ToolLink, robot_with_tools
from tasks.framework import CTRL_EVERY, DT, Q_HOME, R_DOWN, Runner

NAME = "task_03_pendulum_balancing"
PARAMS = {
    "rod_length": 0.40, "rod_radius": 0.006, "rod_mass": 0.05, "tip_radius": 0.02, "tip_mass": 0.20,
    "tool_position": [0.45, 0.0, 0.40], "initial_angle_max_rad": 0.05,
    "duration_s": 10.0, "fail_angle_rad": 0.5, "max_tool_excursion_m": 0.25,
    "lqr_Q": [10.0, 1.0, 100.0, 10.0], "lqr_R": 1.0,
}


def pendulum_link(p=PARAMS) -> ToolLink:
    L, mr, mt = p["rod_length"], p["rod_mass"], p["tip_mass"]
    m = mr + mt
    com = (mr * L / 2 + mt * L) / m
    # inertia about the COM, around the joint axis (x and y are equivalent for a rod along z)
    i_rod = mr * L ** 2 / 12 + mr * (L / 2 - com) ** 2
    i_tip = 2 / 5 * mt * p["tip_radius"] ** 2 + mt * (L - com) ** 2
    ixx = i_rod + i_tip
    izz = 2 / 5 * mt * p["tip_radius"] ** 2 + mr * p["rod_radius"] ** 2 / 2
    # tool0 z points down; the pendulum points up, i.e. along -z of the tool frame. Joint axis: tool x.
    return ToolLink("pendulum", "tool0", (0, 0, -0.03), (0, 0, 0),
                    [("cylinder", (p["rod_radius"], L), (0, 0, -L / 2), (0.2, 0.2, 0.2, 1)),
                     ("sphere", (p["tip_radius"],), (0, 0, -L), (0.9, 0.5, 0.1, 1))],
                    m, (0, 0, -com), (ixx, ixx, izz), joint="revolute", axis=(1, 0, 0))


def lqr_gains(p=PARAMS) -> np.ndarray:
    """Discrete LQR for x = [y, y', th, th'], input u = tool acceleration along world y."""
    L, mr, mt, g = p["rod_length"], p["rod_mass"], p["tip_mass"], 9.81
    m = mr + mt
    lc = (mr * L / 2 + mt * L) / m
    ip = mr * L ** 2 / 3 + mt * L ** 2 + 2 / 5 * mt * p["tip_radius"] ** 2  # about the pivot
    a, b = m * g * lc / ip, m * lc / ip
    h = DT * CTRL_EVERY
    A = np.eye(4) + h * np.array([[0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, a, 0]])
    B = h * np.array([[0], [1], [0], [-b]])
    Q, R = np.diag(p["lqr_Q"]), np.array([[p["lqr_R"]]])
    P = Q.copy()
    for _ in range(20000):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        Pn = Q + A.T @ P @ (A - B @ K)
        if np.abs(Pn - P).max() < 1e-10:
            break
        P = Pn
    return K[0]


def run_trial(simulator: str, urdf: str, trial: int, _ctx=None, p=PARAMS) -> dict:
    rng = np.random.default_rng(trial)
    robot, tmp = robot_with_tools(urdf, [pendulum_link(p)])
    run = Runner(simulator, robot, Scene())
    kin = run.kin
    p0 = np.array(p["tool_position"])
    q0 = kin.ik(p0, R_DOWN, Q_HOME)
    th0 = float(rng.uniform(-p["initial_angle_max_rad"], p["initial_angle_max_rad"]))
    run.reset(np.concatenate([q0, [th0]]))
    K = lqr_gains(p)
    h = DT * CTRL_EVERY
    st = {"y": 0.0, "v": 0.0, "q": q0.copy(), "qd": np.zeros(6)}
    hist = {"th": [], "y": [], "u": []}
    # Sign of the pendulum angle for tool motion along world y: tool x axis = world x (R_DOWN), so a positive
    # joint angle tilts the tip towards world +y ... measured below from the model instead of assumed.
    R_t, _ = kin.fk(q0)
    Rp, pp = kin.fk(q0, "pendulum", [0.1])
    tip_dir = Rp @ np.array([0, 0, -1.0])
    sign = 1.0 if tip_dir[1] > 0 else -1.0

    def abs_angle(q):
        """Pendulum angle from the world vertical in the y-z plane (positive: tip towards +y)."""
        Rp, pp = kin.fk(q[:6], "pendulum", [q[6]])
        d = Rp @ np.array([0, 0, -1.0])
        return float(np.arctan2(d[1], d[2]))

    def ref(k, q, qd):
        # Full-state feedback on measured quantities: tool position/velocity (FK, Jacobian) and the absolute
        # pendulum angle (tool tilt from wrist compliance included) and its rate.
        th = abs_angle(q)
        thd = (th - st.get("th_prev", th)) / h
        st["th_prev"] = th
        _, pt = kin.fk(q[:6])
        vt = kin.jacobian(q[:6]) @ qd[:6]
        x = np.array([pt[1] - p0[1], vt[1], th, thd])
        u = float(-K @ x)
        u = float(np.clip(u, -8.0, 8.0))
        st["v"] += u * h
        st["y"] += st["v"] * h
        target = p0 + np.array([0, st["y"], 0])
        J = kin.jacobian(st["q"])
        v6 = np.array([0, st["v"], 0, 0, 0, 0])
        q_new = kin.ik(target, R_DOWN, st["q"], iters=3)
        qd_new = np.linalg.solve(J, v6)
        qdd = (qd_new - st["qd"]) / h
        st["q"], st["qd"] = q_new, qd_new
        hist["u"].append(u)
        return q_new, qd_new, qdd

    def on_tick(k, t, q, qd):
        hist["th"].append(abs_angle(q))
        _, pt = kin.fk(q[:6])
        hist["y"].append(pt[1] - p0[1])
        if abs(q[6]) > p["fail_angle_rad"]:
            return False
        return None

    n = int(round(p["duration_s"] / h))
    run.run(ref, n, on_tick)
    th, y, u = np.array(hist["th"]), np.array(hist["y"]), np.array(hist["u"])
    m = run.metrics()
    balanced = len(th) >= n and np.abs(th).max() < p["fail_angle_rad"] and np.abs(y).max() < p["max_tool_excursion_m"]
    tail = th[len(th) // 2:]
    m.update({
        "task": NAME, "trial": trial, "initial_angle_rad": round(th0, 5),
        "balanced_time_s": round(len(th) * h, 3),
        "max_angle_rad": round(float(np.abs(th).max()), 5),
        "rms_angle_second_half_rad": round(float(np.sqrt((tail ** 2).mean())), 6) if len(tail) else None,
        "max_tool_excursion_m": round(float(np.abs(y).max()), 5),
        "control_effort_rms_mps2": round(float(np.sqrt((u ** 2).mean())), 5),
        "joint_torque_energy_proxy": round(float((np.array(run.log.tau) ** 2).sum() * h), 3),
        "task_duration_s": p["duration_s"],
        "lqr_gain": [round(float(k), 4) for k in K],
    })
    m["success"] = bool(balanced and m["physics_failure"] is None)
    run.sim.close()
    tmp.cleanup()
    return m
