"""Shared task machinery: kinematics, computed-torque control, trajectories, kinematic grasp, metrics.

Everything here is simulator-independent. A task builds a scene and reference motions; the simulator only
integrates physics. Control: computed torque with the shared URDF dynamics at 500 Hz (physics at 1 kHz).
"""
from __future__ import annotations

import resource
import time
from dataclasses import dataclass, field

import numpy as np

from common.dynamics import UrdfDynamics
from common.scene import Scene, mat_to_quat, quat_to_mat
from common.urdf import revolute_effort_limits
from simulators.registry import make_adapter

ARM = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
R_DOWN = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])  # tool z axis pointing at the floor
Q_HOME = np.array([0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
WN = 2 * np.pi * 8.0  # closed-loop bandwidth of every joint (rad/s), critically damped
KP, KD = WN ** 2, 2 * WN
DT, CTRL_EVERY = 0.001, 2


# ------------------------------------------------------------------ kinematics
class Kinematics:
    def __init__(self, dyn: UrdfDynamics, tip: str = "tool0"):
        self.dyn, self.tip = dyn, tip
        self.joint_child = {e[0]: e[2] for e in dyn.order}
        self.axis = {e[0]: e[5] for e in dyn.order}

    def fk(self, q6: np.ndarray, link: str | None = None, q_extra=()):
        q = np.concatenate([q6, q_extra, np.zeros(len(self.dyn.actuated) - 6 - len(q_extra))])
        R, p = self.dyn.link_poses(q)[link or self.tip]
        return R, p

    def jacobian(self, q6: np.ndarray) -> np.ndarray:
        q = np.concatenate([q6, np.zeros(len(self.dyn.actuated) - 6)])
        poses = self.dyn.link_poses(q)
        p_tip = poses[self.tip][1]
        J = np.zeros((6, 6))
        for k, name in enumerate(ARM):
            R, p = poses[self.joint_child[name]]
            z = R @ self.axis[name]
            J[:3, k], J[3:, k] = np.cross(z, p_tip - p), z
        return J

    def ik(self, p_target, R_target, q_init, iters: int = 100, tol: float = 1e-7) -> np.ndarray:
        q = np.array(q_init, float)
        for _ in range(iters):
            R, p = self.fk(q)
            Re = R_target @ R.T
            ang = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) / 2
            e = np.concatenate([np.asarray(p_target) - p, ang])
            if e @ e < tol * tol:
                break
            J = self.jacobian(q)
            q = q + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), e)
        return q


# ------------------------------------------------------------------ trajectories (dense, at control rate)
def quintic_s(n: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


class Plan:
    """A dense joint reference sampled at the control period; velocities/accelerations by differences."""

    def __init__(self, q0: np.ndarray):
        self.q = [np.array(q0, float)]
        self.events: dict[int, list] = {}

    @property
    def last(self) -> np.ndarray:
        return self.q[-1]

    def hold(self, duration: float):
        self.q += [self.last.copy() for _ in range(int(round(duration / (DT * CTRL_EVERY))))]

    def joint_move(self, q1, duration: float):
        q0, q1 = self.last, np.asarray(q1, float)
        self.q += [q0 + (q1 - q0) * s for s in quintic_s(int(round(duration / (DT * CTRL_EVERY))) + 1)[1:]]

    def line(self, kin: Kinematics, p1, R, duration: float):
        """Straight tool-tip line from the current pose to p1 with orientation R (quintic timing)."""
        _, p0 = kin.fk(self.last)
        q = self.last
        for s in quintic_s(int(round(duration / (DT * CTRL_EVERY))) + 1)[1:]:
            q = kin.ik(p0 + (np.asarray(p1) - p0) * s, R, q)
            self.q.append(q)

    def event(self, name: str, *args):
        self.events.setdefault(len(self.q) - 1, []).append((name, *args))

    def arrays(self):
        q = np.array(self.q)
        h = DT * CTRL_EVERY
        qd = np.gradient(q, h, axis=0)
        qdd = np.gradient(qd, h, axis=0)
        qd[0] = qd[-1] = 0
        return q, qd, qdd


# ------------------------------------------------------------------ the control loop
@dataclass
class TrialLog:
    t: list = field(default_factory=list)
    q: list = field(default_factory=list)
    q_ref: list = field(default_factory=list)
    tau: list = field(default_factory=list)
    failure: str | None = None


class Runner:
    def __init__(self, simulator: str, urdf: str, scene: Scene | None, tip: str = "tool0"):
        self.sim_name = simulator
        self.sim = make_adapter(simulator)
        self.sim.load_robot(urdf, DT, scene)
        self.dyn = UrdfDynamics(urdf)
        self.kin = Kinematics(self.dyn, tip)
        self.n = len(self.dyn.actuated)
        eff = revolute_effort_limits(urdf)
        self.effort = np.array([eff[n] for n in self.dyn.actuated])
        self.attached: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.belt: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # name -> (position, velocity)
        self.log = TrialLog()
        self.steps = 0
        self.wall = 0.0
        self.cpu = 0.0

    # ---- grasp: the UR5 model has no gripper; grasped objects follow tool0 kinematically (all simulators)
    def attach(self, name: str, q6):
        R, p = self.kin.fk(q6)
        pos, quat = self.sim.body_pose(name)
        self.attached[name] = (R.T @ quat_to_mat(quat), R.T @ (pos - p))
        self.belt.pop(name, None)

    def release(self, name: str, q6, qd6):
        R, p = self.kin.fk(q6)
        Rrel, prel = self.attached.pop(name)
        v = (self.kin.jacobian(q6) @ qd6)[:3]
        self.sim.set_body_pose(name, p + R @ prel, mat_to_quat(R @ Rrel), v)

    def _update_kinematic_bodies(self, q6, qd6):
        if self.attached:
            R, p = self.kin.fk(q6)
            v = (self.kin.jacobian(q6) @ qd6)[:3]
            for name, (Rrel, prel) in self.attached.items():
                self.sim.set_body_pose(name, p + R @ prel, mat_to_quat(R @ Rrel), v)
        h = DT * CTRL_EVERY
        for name, (pos, vel) in list(self.belt.items()):
            pos = pos + vel * h
            self.belt[name] = (pos, vel)
            self.sim.set_body_pose(name, pos, (1.0, 0.0, 0.0, 0.0), vel)

    def reset(self, q0):
        q0 = np.concatenate([q0, np.zeros(self.n - len(q0))])
        self.sim.reset(q0)

    def run(self, ref, n_ctrl: int, on_tick=None):
        """ref(k, q, qd) -> (q_ref6, qd_ref6, qdd_ref6) for control tick k; on_tick(k, t, q, qd) is called after."""
        w0, c0 = time.perf_counter(), time.process_time()
        for k in range(n_ctrl):
            q, qd = self.sim.joint_state()
            if not (np.all(np.isfinite(q)) and np.all(np.isfinite(qd))) or np.abs(qd).max() > 50:
                self.log.failure = f"unstable state at t={self.sim.sim_time:.3f}s"
                break
            q_ref, qd_ref, qdd_ref = ref(k, q, qd)
            qdd = np.zeros(self.n)
            qdd[:6] = qdd_ref + KP * (q_ref - q[:6]) + KD * (qd_ref - qd[:6])
            tau = np.clip(self.dyn.rnea(q, qd, qdd), -self.effort, self.effort)
            tau[6:] = 0.0  # passive joints
            self.sim.apply_torques(tau)
            for _ in range(CTRL_EVERY):
                self.sim.step()
                self.steps += 1
            q2, qd2 = self.sim.joint_state()
            self._update_kinematic_bodies(q2[:6], qd2[:6])
            lg = self.log
            lg.t.append(self.sim.sim_time)
            lg.q.append(q2.copy())
            lg.q_ref.append(q_ref.copy())
            lg.tau.append(tau[:6].copy())
            if on_tick is not None and on_tick(k, self.sim.sim_time, q2, qd2) is False:
                break
        self.wall += time.perf_counter() - w0
        self.cpu += time.process_time() - c0

    def run_plan(self, plan: Plan, on_event=None, on_tick=None):
        q, qd, qdd = plan.arrays()

        def ref(k, *_):
            return q[k], qd[k], qdd[k]

        def tick(k, t, qm, qdm):
            for ev in plan.events.get(k, []):
                on_event(ev, qm, qdm)
            return on_tick(k, t, qm, qdm) if on_tick else None

        self.run(ref, len(q), tick)

    def metrics(self) -> dict:
        lg = self.log
        q, qr = np.array(lg.q)[:, :6], np.array(lg.q_ref)
        h = DT * CTRL_EVERY
        jerk = np.diff(q, 3, axis=0) / h ** 3 if len(q) > 3 else np.zeros((1, 6))
        return {
            "simulator": self.sim.version(),
            "physics_failure": lg.failure,
            "sim_time_s": round(self.sim.sim_time, 4),
            "wall_time_s": round(self.wall, 3),
            "real_time_factor": round(self.sim.sim_time / self.wall, 3) if self.wall else None,
            "cpu_time_s": round(self.cpu, 3),
            "cpu_load": round(self.cpu / self.wall, 3) if self.wall else None,
            "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            "tracking_rms_rad": round(float(np.sqrt(((qr - q) ** 2).mean())), 6),
            "tracking_max_rad": round(float(np.abs(qr - q).max()), 6),
            "joint_jerk_rms": round(float(np.sqrt((jerk ** 2).mean())), 2),
        }
