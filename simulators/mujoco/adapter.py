"""MuJoCo adapter: loads the shared URDF directly (no hand-written MJCF), Euler integrator, step1/step2 split.

Without a scene, contacts are disabled (validation experiment). With a scene, the robot collides with scene
bodies but not with itself, and scene bodies collide with each other.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from common.adapter import JointInfo, SimulatorAdapter
from common.scene import Scene

_COMPILER = '<mujoco><compiler fusestatic="false" discardvisual="false" strippath="true"/></mujoco>'
_GEOM = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
         "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER}


def _size(shape, size):
    if shape == "box":
        return [s / 2 for s in size]
    if shape == "cylinder":
        return [size[0], size[1] / 2, 0]
    return [size[0], 0, 0]


class MuJoCoAdapter(SimulatorAdapter):
    name = "mujoco"

    def load_robot(self, urdf_path: str, timestep: float, scene: Scene | None = None) -> None:
        path = Path(urdf_path)
        xml = path.read_text()
        # Insert MuJoCo compiler options right after the <robot ...> start tag (URDF extension element).
        end = xml.index(">", xml.index("<robot")) + 1
        xml = xml[:end] + _COMPILER + xml[end:]
        assets = {p.name: p.read_bytes() for p in path.parent.glob("*.stl")}
        spec = mujoco.MjSpec.from_string(xml, assets=assets)
        spec.option.timestep = timestep
        self.scene = scene
        if scene is None:
            spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        else:
            for g in spec.geoms:  # robot: collides with the scene, never with itself
                if g.contype or g.conaffinity:
                    g.contype, g.conaffinity = 1, 0
                    g.friction = [0.8, 0.005, 0.0001]
            for b in scene.bodies:
                body = spec.worldbody.add_body(name=b.name, pos=list(b.pos), quat=list(b.quat))
                if not b.static:
                    body.add_freejoint()
                geom = body.add_geom(type=_GEOM[b.shape], size=_size(b.shape, b.size), rgba=list(b.rgba),
                                     friction=[b.friction, 0.005, 0.0001], contype=1, conaffinity=1)
                if not b.static:
                    geom.mass = b.mass
            for c in scene.cameras:
                z = np.array(c.pos, float) - np.array(c.target, float)
                z /= np.linalg.norm(z)
                x = np.cross(c.up, z)
                x /= np.linalg.norm(x)
                y = np.cross(z, x)
                spec.worldbody.add_camera(name=c.name, pos=list(c.pos), xyaxes=[*x, *y], fovy=c.fovy_deg)
            spec.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.8, 0.8, 0.8])
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        hinges = [i for i in range(self.m.njnt) if self.m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
        self._jid = np.array(hinges)
        self._qadr = self.m.jnt_qposadr[self._jid]
        self._dadr = self.m.jnt_dofadr[self._jid]
        self._renderers: dict = {}
        mujoco.mj_step1(self.m, self.d)

    def joints(self) -> list[JointInfo]:
        return [JointInfo(self.m.joint(i).name, float(self.m.jnt_range[i, 0]), float(self.m.jnt_range[i, 1]))
                for i in self._jid]

    def moving_mass(self) -> float:
        total = 0.0
        for b in range(1, self.m.nbody):
            a, moving = b, False
            while a > 0:
                if any(self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
                       for j in range(self.m.body_jntadr[a], self.m.body_jntadr[a] + self.m.body_jntnum[a])):
                    moving = True
                    break
                a = self.m.body_parentid[a]
            total += self.m.body_mass[b] if moving else 0.0
        return float(total)

    def reset(self, q0: np.ndarray) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self._qadr[:len(q0)]] = q0
        mujoco.mj_step1(self.m, self.d)

    def joint_state(self):
        return self.d.qpos[self._qadr].copy(), self.d.qvel[self._dadr].copy()

    def bias_torques(self) -> np.ndarray:
        return self.d.qfrc_bias[self._dadr].copy()

    def apply_torques(self, tau: np.ndarray) -> None:
        self.d.qfrc_applied[:] = 0.0
        self.d.qfrc_applied[self._dadr[:len(tau)]] = tau

    def step(self) -> None:
        mujoco.mj_step2(self.m, self.d)
        mujoco.mj_step1(self.m, self.d)

    # ------------------------------------------------------------ scene bodies
    def body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        b = self.m.body(name).id
        return self.d.xpos[b].copy(), self.d.xquat[b].copy()

    def set_body_pose(self, name: str, pos, quat, lin_vel=(0.0, 0.0, 0.0)) -> None:
        j = self.m.body_jntadr[self.m.body(name).id]
        qa, da = self.m.jnt_qposadr[j], self.m.jnt_dofadr[j]
        self.d.qpos[qa:qa + 3], self.d.qpos[qa + 3:qa + 7] = pos, quat
        self.d.qvel[da:da + 6] = [*lin_vel, 0.0, 0.0, 0.0]
        mujoco.mj_step1(self.m, self.d)

    def render(self, camera: str) -> np.ndarray:
        c = next(c for c in self.scene.cameras if c.name == camera)
        r = self._renderers.get(camera) or mujoco.Renderer(self.m, c.height, c.width)
        self._renderers[camera] = r
        r.update_scene(self.d, camera=camera)
        return r.render().copy()

    @property
    def sim_time(self) -> float:
        return float(self.d.time)

    def version(self) -> str:
        return f"mujoco {mujoco.__version__}"

    def close(self) -> None:
        for r in self._renderers.values():
            r.close()
        self._renderers = {}
