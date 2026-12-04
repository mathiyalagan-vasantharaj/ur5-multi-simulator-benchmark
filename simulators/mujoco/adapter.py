"""MuJoCo adapter: loads the shared URDF directly (no hand-written MJCF), Euler integrator, step1/step2 split."""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from common.adapter import JointInfo, SimulatorAdapter

_COMPILER = '<mujoco><compiler fusestatic="false" discardvisual="false" strippath="true"/></mujoco>'


class MuJoCoAdapter(SimulatorAdapter):
    name = "mujoco"

    def load_robot(self, urdf_path: str, timestep: float) -> None:
        path = Path(urdf_path)
        xml = path.read_text()
        # Insert MuJoCo compiler options right after the <robot ...> start tag (URDF extension element).
        end = xml.index(">", xml.index("<robot")) + 1
        xml = xml[:end] + _COMPILER + xml[end:]
        assets = {p.name: p.read_bytes() for p in path.parent.glob("*.stl")}
        spec = mujoco.MjSpec.from_string(xml, assets=assets)
        spec.option.timestep = timestep
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        assert all(self.m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE for i in range(self.m.njnt))
        mujoco.mj_step1(self.m, self.d)

    def joints(self) -> list[JointInfo]:
        return [JointInfo(self.m.joint(i).name, float(self.m.jnt_range[i, 0]), float(self.m.jnt_range[i, 1]))
                for i in range(self.m.njnt)]

    def moving_mass(self) -> float:
        total = 0.0
        for b in range(1, self.m.nbody):
            a, moving = b, False
            while a > 0:
                if self.m.body_jntnum[a] > 0:
                    moving = True
                    break
                a = self.m.body_parentid[a]
            total += self.m.body_mass[b] if moving else 0.0
        return float(total)

    def reset(self, q0: np.ndarray) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[:] = q0
        mujoco.mj_step1(self.m, self.d)

    def joint_state(self):
        return self.d.qpos.copy(), self.d.qvel.copy()

    def bias_torques(self) -> np.ndarray:
        return self.d.qfrc_bias.copy()

    def apply_torques(self, tau: np.ndarray) -> None:
        self.d.qfrc_applied[:] = tau

    def step(self) -> None:
        mujoco.mj_step2(self.m, self.d)
        mujoco.mj_step1(self.m, self.d)

    @property
    def sim_time(self) -> float:
        return float(self.d.time)

    def version(self) -> str:
        return f"mujoco {mujoco.__version__}"
