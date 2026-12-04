"""Gazebo Harmonic adapter (gz-sim 8, Python bindings), no ROS in the loop.

The shared URDF is converted with `gz sdf -p` (fixed joints are lumped, as Gazebo always does) and placed in a
world with only gravity: no ground, self-collision off, so there are no contacts. Physics: DART (default).
Gazebo exposes no inverse dynamics, so bias torques come from common.dynamics (RNEA on the same URDF,
validated against MuJoCo).
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
os.environ.setdefault("GZ_IP", "127.0.0.1")  # transport stays local (also works with --network none)

import gz.math7 as gzm  # noqa: E402  (also registers Pose3d for the gz.sim8 bindings)
from gz.sim8 import Joint, Link, Model, TestFixture, World, world_entity  # noqa: E402

from common.adapter import JointInfo, SimulatorAdapter  # noqa: E402
from common.dynamics import UrdfDynamics  # noqa: E402
from common.scene import Scene, inertia, quat_to_mat, mat_to_rpy  # noqa: E402

_WORLD = """<?xml version="1.0"?>
<sdf version="1.9">
  <world name="benchmark">
    <physics name="fixed_step" type="dart">
      <max_step_size>{dt}</max_step_size>
      <real_time_factor>0</real_time_factor>
    </physics>
    <gravity>0 0 -9.81</gravity>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    {model}
  </world>
</sdf>
"""


_SURFACE = ("<surface><friction><ode><mu>{mu}</mu><mu2>{mu}</mu2></ode></friction></surface>")


def _geometry(shape, size) -> str:
    if shape == "box":
        return f"<box><size>{size[0]} {size[1]} {size[2]}</size></box>"
    if shape == "sphere":
        return f"<sphere><radius>{size[0]}</radius></sphere>"
    return f"<cylinder><radius>{size[0]}</radius><length>{size[1]}</length></cylinder>"


def _body_sdf(b) -> str:
    roll, pitch, yaw = mat_to_rpy(quat_to_mat(b.quat))
    geom = _geometry(b.shape, b.size)
    rgba = " ".join(map(str, b.rgba))
    inertial = ""
    if not b.static:
        ixx, iyy, izz = inertia(b.shape, b.mass, b.size)
        inertial = (f"<inertial><mass>{b.mass}</mass><inertia><ixx>{ixx}</ixx><iyy>{iyy}</iyy><izz>{izz}</izz>"
                    "<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>")
    return (f"<model name='{b.name}'><static>{str(b.static).lower()}</static>"
            f"<pose>{b.pos[0]} {b.pos[1]} {b.pos[2]} {roll} {pitch} {yaw}</pose><link name='link'>{inertial}"
            f"<collision name='c'><geometry>{geom}</geometry>{_SURFACE.format(mu=b.friction)}</collision>"
            f"<visual name='v'><geometry>{geom}</geometry><material><diffuse>{rgba}</diffuse></material></visual>"
            "</link></model>")


class GazeboAdapter(SimulatorAdapter):
    name = "gazebo"

    def load_robot(self, urdf_path: str, timestep: float, scene: Scene | None = None) -> None:
        path = Path(urdf_path).resolve()
        sdf = subprocess.run(["gz", "sdf", "-p", str(path)], check=True, capture_output=True, text=True).stdout
        model = ET.fromstring(sdf).find("model")
        for uri in model.iter("uri"):
            uri.text = (path.parent / uri.text).as_uri()
        ET.SubElement(model, "self_collide").text = "false"
        self._sdf_model = model
        self.scene = scene
        extra = ""
        if scene is not None:
            for col in model.iter("collision"):
                col.append(ET.fromstring(_SURFACE.format(mu=0.8)))
            extra = "".join(_body_sdf(b) for b in scene.bodies)
        self._tmp = tempfile.TemporaryDirectory(prefix="robotics-gz-")
        world_file = Path(self._tmp.name) / "world.sdf"
        world_file.write_text(_WORLD.format(dt=timestep, model=ET.tostring(model, encoding="unicode") + extra))
        self.dt = timestep
        self.dyn = UrdfDynamics(str(path))
        self.names = self.dyn.actuated
        n = len(self.names)
        self._q, self._qd, self._tau = np.zeros(n), np.zeros(n), np.zeros(n)
        self._reset_to: np.ndarray | None = None
        self._t, self._t0 = 0.0, 0.0
        self._joints = None
        self._poses: dict = {}
        self._pose_cmds: dict = {}
        fixture = TestFixture(str(world_file))
        fixture.on_pre_update(self._pre)
        fixture.on_post_update(self._post)
        fixture.finalize()
        self._fixture = fixture
        # Entities and state components are resolved in the first step's pre-update (a paused run never
        # completes iterations, so the server is not run here).
        self._server = fixture.server()

    def _ensure_joints(self, ecm):
        if self._joints is None:
            model = Model(World(world_entity(ecm)).model_by_name(ecm, self._sdf_model.get("name")))
            self._joints = [Joint(model.joint_by_name(ecm, n)) for n in self.names]
            for j in self._joints:
                j.enable_position_check(ecm, True)
                j.enable_velocity_check(ecm, True)

    def _pre(self, info, ecm):
        self._ensure_joints(ecm)
        for name, (pos, quat, vel) in self._pose_cmds.items():
            model = Model(World(world_entity(ecm)).model_by_name(ecm, name))
            model.set_world_pose_cmd(ecm, gzm.Pose3d(gzm.Vector3d(*pos), gzm.Quaterniond(*quat)))
            link = Link(model.canonical_link(ecm))
            link.set_linear_velocity(ecm, gzm.Vector3d(*vel))
            link.set_angular_velocity(ecm, gzm.Vector3d(0, 0, 0))
        self._pose_cmds = {}
        if self._reset_to is not None:
            for j, q in zip(self._joints, self._reset_to):
                j.reset_position(ecm, [float(q)])
                j.reset_velocity(ecm, [0.0])
            self._reset_to = None
        if not info.paused:
            for j, t in zip(self._joints, self._tau):
                j.set_force(ecm, [float(t)])

    def _post(self, info, ecm):
        self._ensure_joints(ecm)
        q = [j.position(ecm) for j in self._joints]
        qd = [j.velocity(ecm) for j in self._joints]
        if all(v is not None for v in q + qd):
            self._q = np.array([v[0] for v in q])
            self._qd = np.array([v[0] for v in qd])
        self._t = info.sim_time.total_seconds()
        if self.scene is not None:
            world = World(world_entity(ecm))
            for b in self.scene.bodies:
                if b.static:
                    continue
                pose = Link(Model(world.model_by_name(ecm, b.name)).canonical_link(ecm)).world_pose(ecm)
                if pose is not None:
                    q = pose.rot()
                    self._poses[b.name] = (np.array([pose.pos().x(), pose.pos().y(), pose.pos().z()]),
                                           np.array([q.w(), q.x(), q.y(), q.z()]))

    def joints(self) -> list[JointInfo]:
        out = []
        for name in self.names:
            j = next(e for e in self._sdf_model.findall("joint") if e.get("name") == name)
            lim = j.find("axis/limit")
            out.append(JointInfo(name, float(lim.find("lower").text), float(lim.find("upper").text)))
        return out

    def moving_mass(self) -> float:
        fixed_to_world = {j.find("child").text for j in self._sdf_model.findall("joint")
                          if j.get("type") == "fixed" and j.find("parent").text == "world"}
        return float(sum(float(lk.find("inertial/mass").text) for lk in self._sdf_model.findall("link")
                         if lk.get("name") not in fixed_to_world and lk.find("inertial/mass") is not None))

    def reset(self, q0: np.ndarray) -> None:
        # Positions are written in the pre-update of the next iteration, before physics integrates.
        self._reset_to = np.asarray(q0, float).copy()
        self._q, self._qd = self._reset_to.copy(), np.zeros_like(self._reset_to)
        self._tau = np.zeros_like(self._q)
        self._t0 = self._t

    def joint_state(self):
        return self._q.copy(), self._qd.copy()

    def bias_torques(self) -> np.ndarray:
        return self.dyn.bias(self._q, self._qd)

    def apply_torques(self, tau: np.ndarray) -> None:
        self._tau = np.asarray(tau, float).copy()

    def step(self) -> None:
        self._server.run(True, 1, False)

    # ------------------------------------------------------------ scene bodies
    def body_pose(self, name: str):
        if name in self._poses:
            return self._poses[name][0].copy(), self._poses[name][1].copy()
        b = self.scene.body(name)
        return np.array(b.pos, float), np.array(b.quat, float)

    def set_body_pose(self, name: str, pos, quat, lin_vel=(0.0, 0.0, 0.0)) -> None:
        self._pose_cmds[name] = (tuple(map(float, pos)), tuple(map(float, quat)), tuple(map(float, lin_vel)))
        self._poses[name] = (np.array(pos, float), np.array(quat, float))

    def render(self, camera: str) -> np.ndarray:
        raise NotImplementedError("Gazebo camera sensors need gz-rendering (OGRE 2) with an OpenGL/EGL context; "
                                  "not available in the headless benchmark image")

    @property
    def sim_time(self) -> float:
        return self._t - self._t0

    def version(self) -> str:
        out = subprocess.run(["gz", "sim", "--versions"], capture_output=True, text=True).stdout.split()
        return f"gazebo gz-sim {out[0] if out else 'unknown'} (DART)"

    def close(self) -> None:
        self._server = None
        self._fixture = None
        if getattr(self, "_tmp", None):
            self._tmp.cleanup()
