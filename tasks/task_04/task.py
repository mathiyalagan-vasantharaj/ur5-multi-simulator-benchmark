"""Task 4 (repetitive physics): hammering / tapping.

Source: original project brief (task type "Repetitive Physics", example "Hammering/Tapping", focus "contact
dynamics under repeated impacts"). Quantitative parameters below are this benchmark's definition.
A hammer (handle + head) is rigidly mounted on tool0. The same strike cycle is commanded 20 times onto a
static plate; the commanded strike ends 20 mm below the plate surface so that the plate stops the head.
"""
from __future__ import annotations

import numpy as np

from common.scene import Body, Scene, ToolLink, cylinder_inertia, robot_with_tools
from tasks.framework import CTRL_EVERY, DT, Q_HOME, R_DOWN, Plan, Runner

NAME = "task_04_hammering"
PARAMS = {
    "handle_radius": 0.012, "handle_length": 0.15, "handle_mass": 0.15,
    "head_radius": 0.02, "head_length": 0.05, "head_mass": 0.5, "mount_offset": 0.002,
    "plate_size": [0.20, 0.20, 0.04], "plate_nominal_xy": [0.45, 0.0], "plate_random_offset": 0.02,
    "hover_height": 0.08, "strike_overtravel": 0.02, "cycles": 20,
    "approach_s": 2.0, "strike_s": 0.25, "retract_s": 0.35,
    "impact_threshold_m": 0.001, "max_strike_spread_m": 0.002,
}


def hammer(p=PARAMS) -> tuple[ToolLink, float]:
    o, hl, hr = p["mount_offset"], p["handle_length"], p["handle_radius"]
    gl, gr = p["head_length"], p["head_radius"]
    mh, mg = p["handle_mass"], p["head_mass"]
    ch, cg = o + hl / 2, o + hl + gl / 2
    m = mh + mg
    com = (mh * ch + mg * cg) / m
    ih, ig = cylinder_inertia(mh, hr, hl), cylinder_inertia(mg, gr, gl)
    ixx = ih[0] + mh * (ch - com) ** 2 + ig[0] + mg * (cg - com) ** 2
    link = ToolLink("hammer", "tool0", (0, 0, 0), (0, 0, 0),
                    [("cylinder", (hr, hl), (0, 0, ch), (0.55, 0.35, 0.2, 1)),
                     ("cylinder", (gr, gl), (0, 0, cg), (0.3, 0.3, 0.35, 1))],
                    m, (0, 0, com), (ixx, ixx, ih[2] + ig[2]))
    return link, o + hl + gl  # strike face along tool z


def run_trial(simulator: str, urdf: str, trial: int, _ctx=None, p=PARAMS) -> dict:
    rng = np.random.default_rng(trial)
    xy = np.array(p["plate_nominal_xy"]) + rng.uniform(-p["plate_random_offset"], p["plate_random_offset"], 2)
    tool, face = hammer(p)
    robot, tmp = robot_with_tools(urdf, [tool])
    px, py, pz = p["plate_size"]
    scene = Scene(bodies=[Body("table", "box", (0.6, 0.8, 0.05), (0.45, 0.0, -0.025)),
                          Body("plate", "box", (px, py, pz), (xy[0], xy[1], pz / 2), rgba=(0.3, 0.3, 0.35, 1),
                               friction=0.6)])
    run = Runner(simulator, robot, scene)
    kin = run.kin
    top = pz

    def tool_at(z_face):
        return np.array([xy[0], xy[1], z_face]) - R_DOWN @ np.array([0, 0, face])

    q_hover = kin.ik(tool_at(top + p["hover_height"]), R_DOWN, Q_HOME)
    cyc = Plan(q_hover)
    cyc.line(kin, tool_at(top - p["strike_overtravel"]), R_DOWN, p["strike_s"])
    cyc.line(kin, tool_at(top + p["hover_height"]), R_DOWN, p["retract_s"])
    one = cyc.q[1:]
    run.reset(Q_HOME)
    pl = Plan(Q_HOME)
    pl.joint_move(q_hover, p["approach_s"])
    start = len(pl.q)
    for _ in range(p["cycles"]):
        pl.q += [q.copy() for q in one]
    run.run_plan(pl)
    q = np.array(run.log.q)[:, :6]
    n_cyc = len(one)
    faces = np.array([kin.fk(qi)[1] + kin.fk(qi)[0] @ [0, 0, face] for qi in q[start - 1:]])
    tau = np.array(run.log.tau)[start - 1:]
    pen, strike_xy, peak_tau = [], [], []
    for c in range(p["cycles"]):
        seg = faces[c * n_cyc:(c + 1) * n_cyc]
        if len(seg) < n_cyc:
            break
        i = int(seg[:, 2].argmin())
        pen.append(top - seg[i, 2])
        strike_xy.append(seg[i, :2])
        peak_tau.append(np.abs(tau[c * n_cyc:(c + 1) * n_cyc]).max())
    pen, strike_xy = np.array(pen), np.array(strike_xy)
    impacts = int((pen > -p["impact_threshold_m"]).sum())
    spread = float(np.linalg.norm(strike_xy - strike_xy.mean(0), axis=1).max()) if len(strike_xy) else None
    m = run.metrics()
    h = DT * CTRL_EVERY
    m.update({
        "task": NAME, "trial": trial, "cycles_completed": int(len(pen)), "impacts_detected": impacts,
        "penetration_mean_m": round(float(pen.mean()), 6), "penetration_std_m": round(float(pen.std()), 6),
        "penetration_drift_m": round(float(pen[-5:].mean() - pen[:5].mean()), 6),
        "strike_spread_xy_m": round(spread, 6),
        "peak_joint_torque_mean_nm": round(float(np.mean(peak_tau)), 3),
        "peak_joint_torque_std_nm": round(float(np.std(peak_tau)), 3),
        "task_duration_s": round(len(pl.q) * h, 3),
    })
    m["success"] = bool(impacts == p["cycles"] and spread is not None and spread < p["max_strike_spread_m"]
                        and m["physics_failure"] is None)
    run.sim.close()
    tmp.cleanup()
    return m
