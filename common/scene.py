"""Simulator-neutral task scene: rigid bodies around the robot, tools added to the robot URDF, cameras.

Every adapter builds exactly this description, so all simulators see the same geometry, masses and friction.
Sizes: box = full extents (x, y, z); sphere = (radius,); cylinder = (radius, length) along local z.
Orientations are quaternions (w, x, y, z).
"""
from __future__ import annotations

import shutil
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Body:
    name: str
    shape: str
    size: tuple
    pos: tuple
    quat: tuple = (1.0, 0.0, 0.0, 0.0)
    mass: float = 0.0  # 0 = static (fixed to the world)
    rgba: tuple = (0.6, 0.6, 0.6, 1.0)
    friction: float = 0.8

    @property
    def static(self) -> bool:
        return self.mass == 0.0


@dataclass
class Camera:
    name: str
    pos: tuple
    target: tuple
    up: tuple = (0.0, 1.0, 0.0)
    fovy_deg: float = 60.0
    width: int = 160
    height: int = 120


@dataclass
class Scene:
    bodies: list[Body] = field(default_factory=list)
    cameras: list[Camera] = field(default_factory=list)

    def body(self, name: str) -> Body:
        return next(b for b in self.bodies if b.name == name)


# ---------------------------------------------------------------- inertia and rotations
def box_inertia(m, x, y, z):
    return m / 12 * (y * y + z * z), m / 12 * (x * x + z * z), m / 12 * (x * x + y * y)


def cylinder_inertia(m, r, h):
    i = m * (3 * r * r + h * h) / 12
    return i, i, m * r * r / 2


def sphere_inertia(m, r):
    i = 2 / 5 * m * r * r
    return i, i, i


def inertia(shape: str, m: float, size) -> tuple:
    return {"box": lambda: box_inertia(m, *size), "cylinder": lambda: cylinder_inertia(m, *size),
            "sphere": lambda: sphere_inertia(m, size[0])}[shape]()


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R) -> np.ndarray:
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
        q = [0.0] * 4
        q[0] = (R[k, j] - R[j, k]) / s
        q[1 + i] = 0.25 * s
        q[1 + j] = (R[j, i] + R[i, j]) / s
        q[1 + k] = (R[k, i] + R[i, k]) / s
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def mat_to_rpy(R) -> tuple:
    pitch = np.arcsin(-np.clip(R[2, 0], -1, 1))
    return float(np.arctan2(R[2, 1], R[2, 2])), float(pitch), float(np.arctan2(R[1, 0], R[0, 0]))


# ---------------------------------------------------------------- tools attached to the robot URDF
@dataclass
class ToolLink:
    """A link added to the robot: geometry in its own frame, attached to `parent` by a fixed or passive joint."""
    name: str
    parent: str
    xyz: tuple
    rpy: tuple
    shapes: list  # [(shape, size, xyz, rgba)] collision/visual geometry
    mass: float
    com: tuple
    inertia: tuple  # ixx, iyy, izz about the COM
    joint: str = "fixed"  # or "continuous" (passive, unactuated)
    axis: tuple = (0.0, 0.0, 1.0)


def _geom(parent, shape, size):
    g = ET.SubElement(parent, "geometry")
    if shape == "box":
        ET.SubElement(g, "box", size=" ".join(f"{v:.6g}" for v in size))
    elif shape == "sphere":
        ET.SubElement(g, "sphere", radius=f"{size[0]:.6g}")
    else:
        ET.SubElement(g, "cylinder", radius=f"{size[0]:.6g}", length=f"{size[1]:.6g}")


def robot_with_tools(base_urdf: str, tools: list[ToolLink]) -> tuple[str, tempfile.TemporaryDirectory]:
    """Write the robot URDF plus tool links to a temporary directory (meshes copied); returns the path."""
    tmp = tempfile.TemporaryDirectory(prefix="robotics-task-")
    src = Path(base_urdf).resolve()
    for stl in src.parent.glob("*.stl"):
        shutil.copy(stl, tmp.name)
    root = ET.parse(src).getroot()
    for t in tools:
        link = ET.SubElement(root, "link", name=t.name)
        inr = ET.SubElement(link, "inertial")
        ET.SubElement(inr, "origin", xyz=" ".join(map(str, t.com)), rpy="0 0 0")
        ET.SubElement(inr, "mass", value=str(t.mass))
        ET.SubElement(inr, "inertia", ixx=str(t.inertia[0]), ixy="0", ixz="0", iyy=str(t.inertia[1]), iyz="0",
                      izz=str(t.inertia[2]))
        for k, (shape, size, xyz, rgba) in enumerate(t.shapes):
            for tag in ("visual", "collision"):
                el = ET.SubElement(link, tag, name=f"{t.name}_{tag}_{k}")
                ET.SubElement(el, "origin", xyz=" ".join(map(str, xyz)), rpy="0 0 0")
                _geom(el, shape, size)
                if tag == "visual":
                    mat = ET.SubElement(el, "material", name=f"{t.name}_mat_{k}")
                    ET.SubElement(mat, "color", rgba=" ".join(map(str, rgba)))
        j = ET.SubElement(root, "joint", name=f"{t.name}_joint", type=t.joint)
        ET.SubElement(j, "parent", link=t.parent)
        ET.SubElement(j, "child", link=t.name)
        ET.SubElement(j, "origin", xyz=" ".join(map(str, t.xyz)), rpy=" ".join(map(str, t.rpy)))
        if t.joint != "fixed":
            ET.SubElement(j, "axis", xyz=" ".join(map(str, t.axis)))
            ET.SubElement(j, "dynamics", damping="0", friction="0")
            # effort 0: never actuated (the controller clips commands to the effort limit)
            ET.SubElement(j, "limit", effort="0", velocity="100", lower="-3.14159", upper="3.14159")
    out = Path(tmp.name) / "robot.urdf"
    ET.ElementTree(root).write(out)
    return str(out), tmp
