"""PyBullet adapter: torque control with default joint motors disabled, DIRECT (headless) mode."""
from __future__ import annotations

from importlib.metadata import version as pkg_version

import numpy as np
import pybullet as p

from common.adapter import JointInfo, SimulatorAdapter


class PyBulletAdapter(SimulatorAdapter):
    name = "pybullet"

    def load_robot(self, urdf_path: str, timestep: float) -> None:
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
        p.setJointMotorControlArray(self.robot, self.idx, p.TORQUE_CONTROL, forces=tau.tolist(),
                                    physicsClientId=self.cid)

    def step(self) -> None:
        p.stepSimulation(physicsClientId=self.cid)
        self.t += self.dt

    @property
    def sim_time(self) -> float:
        return self.t

    def version(self) -> str:
        return f"pybullet {pkg_version('pybullet')}"

    def close(self) -> None:
        p.disconnect(physicsClientId=self.cid)
