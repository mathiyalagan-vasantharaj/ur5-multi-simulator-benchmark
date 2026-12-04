"""PyBullet adapter: torque control with default joint motors disabled, DIRECT (headless) mode.

Robot self-collision is off (PyBullet default without URDF_USE_SELF_COLLISION); the robot collides with scene bodies.
"""
from __future__ import annotations

from importlib.metadata import version as pkg_version

import numpy as np
import pybullet as p

from common.adapter import JointInfo, SimulatorAdapter
from common.scene import Scene


class PyBulletAdapter(SimulatorAdapter):
    name = "pybullet"

    def load_robot(self, urdf_path: str, timestep: float, scene: Scene | None = None) -> None:
        self.cid = p.connect(p.DIRECT)
        p.setGravity(0, 0, -9.81, physicsClientId=self.cid)
        p.setTimeStep(timestep, physicsClientId=self.cid)
        self.dt = timestep
        self.robot = p.loadURDF(urdf_path, useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE,
                                physicsClientId=self.cid)
        n = p.getNumJoints(self.robot, physicsClientId=self.cid)
        self.info = [p.getJointInfo(self.robot, j, physicsClientId=self.cid) for j in range(n)]
        self.idx = [i[0] for i in self.info if i[2] == p.JOINT_REVOLUTE]
        for j in range(-1, n):
            p.changeDynamics(self.robot, j, linearDamping=0, angularDamping=0, jointDamping=0,
                             physicsClientId=self.cid)
        # Disable the default velocity motors so that only our torques act.
        p.setJointMotorControlArray(self.robot, self.idx, p.VELOCITY_CONTROL, forces=[0.0] * len(self.idx),
                                    physicsClientId=self.cid)
        self.t = 0.0
        self._tau = [0.0] * len(self.idx)
        self.scene, self.bodies = scene, {}
        if scene is None:
            return
        for j in range(-1, n):
            p.changeDynamics(self.robot, j, lateralFriction=0.8, physicsClientId=self.cid)
        for b in scene.bodies:
            if b.shape == "box":
                kw = {"halfExtents": [s / 2 for s in b.size]}
            elif b.shape == "sphere":
                kw = {"radius": b.size[0]}
            else:
                kw = {"radius": b.size[0], "height": b.size[1]}
            shape = {"box": p.GEOM_BOX, "sphere": p.GEOM_SPHERE, "cylinder": p.GEOM_CYLINDER}[b.shape]
            col = p.createCollisionShape(shape, physicsClientId=self.cid, **kw)
            kwv = dict(kw)
            if b.shape == "cylinder":
                kwv["length"] = kwv.pop("height")
            vis = p.createVisualShape(shape, rgbaColor=list(b.rgba), physicsClientId=self.cid, **kwv)
            w, x, y, z = b.quat
            bid = p.createMultiBody(b.mass, col, vis, list(b.pos), [x, y, z, w], physicsClientId=self.cid)
            p.changeDynamics(bid, -1, lateralFriction=b.friction, physicsClientId=self.cid)
            self.bodies[b.name] = bid

    def joints(self) -> list[JointInfo]:
        return [JointInfo(i[1].decode(), float(i[8]), float(i[9])) for i in self.info if i[0] in self.idx]

    def moving_mass(self) -> float:
        parent = {i[0]: i[16] for i in self.info}
        total = 0.0
        for link in parent:
            a, moving = link, False
            while a >= 0:
                if a in self.idx:
                    moving = True
                    break
                a = parent[a]
            if moving:
                total += p.getDynamicsInfo(self.robot, link, physicsClientId=self.cid)[0]
        return float(total)

    def reset(self, q0: np.ndarray) -> None:
        for j, q in zip(self.idx, q0):
            p.resetJointState(self.robot, j, float(q), 0.0, physicsClientId=self.cid)
        self.t = 0.0

    def joint_state(self):
        s = p.getJointStates(self.robot, self.idx, physicsClientId=self.cid)
        return np.array([x[0] for x in s]), np.array([x[1] for x in s])

    def bias_torques(self) -> np.ndarray:
        q, qd = self.joint_state()
        return np.array(p.calculateInverseDynamics(self.robot, q.tolist(), qd.tolist(), [0.0] * len(q),
                                                   physicsClientId=self.cid))

    def apply_torques(self, tau: np.ndarray) -> None:
        # PyBullet applies a TORQUE_CONTROL command for one stepSimulation only; step() re-sends it so the torque
        # persists until changed, as in the other simulators.
        self._tau = np.concatenate([tau, np.zeros(len(self.idx) - len(tau))]).tolist()

    def step(self) -> None:
        p.setJointMotorControlArray(self.robot, self.idx, p.TORQUE_CONTROL, forces=self._tau,
                                    physicsClientId=self.cid)
        p.stepSimulation(physicsClientId=self.cid)
        self.t += self.dt

    # ------------------------------------------------------------ scene bodies
    def body_pose(self, name: str):
        pos, (x, y, z, w) = p.getBasePositionAndOrientation(self.bodies[name], physicsClientId=self.cid)
        return np.array(pos), np.array([w, x, y, z])

    def set_body_pose(self, name: str, pos, quat, lin_vel=(0.0, 0.0, 0.0)) -> None:
        w, x, y, z = quat
        p.resetBasePositionAndOrientation(self.bodies[name], list(pos), [x, y, z, w], physicsClientId=self.cid)
        p.resetBaseVelocity(self.bodies[name], list(lin_vel), [0, 0, 0], physicsClientId=self.cid)

    def render(self, camera: str) -> np.ndarray:
        c = next(c for c in self.scene.cameras if c.name == camera)
        view = p.computeViewMatrix(c.pos, c.target, c.up, physicsClientId=self.cid)
        proj = p.computeProjectionMatrixFOV(c.fovy_deg, c.width / c.height, 0.05, 10.0, physicsClientId=self.cid)
        _, _, rgba, _, _ = p.getCameraImage(c.width, c.height, view, proj, renderer=p.ER_TINY_RENDERER,
                                            physicsClientId=self.cid)
        return np.reshape(np.array(rgba, dtype=np.uint8), (c.height, c.width, 4))[:, :, :3].copy()

    @property
    def sim_time(self) -> float:
        return self.t

    def version(self) -> str:
        return f"pybullet {pkg_version('pybullet')}"

    def close(self) -> None:
        p.disconnect(physicsClientId=self.cid)
