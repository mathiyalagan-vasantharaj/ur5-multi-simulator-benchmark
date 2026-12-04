"""Map simulator names to adapters (imported lazily so each image needs only its own simulator)."""
from __future__ import annotations

from common.adapter import SimulatorAdapter


def make_adapter(name: str) -> SimulatorAdapter:
    if name == "mujoco":
        from simulators.mujoco.adapter import MuJoCoAdapter
        return MuJoCoAdapter()
    if name == "pybullet":
        from simulators.pybullet.adapter import PyBulletAdapter
        return PyBulletAdapter()
    if name == "gazebo":
        from simulators.gazebo.adapter import GazeboAdapter
        return GazeboAdapter()
    raise ValueError(f"unknown simulator: {name}")
