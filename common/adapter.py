"""Simulator-independent interface. Task code talks only to SimulatorAdapter."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class JointInfo:
    name: str
    lower: float
    upper: float


class SimulatorAdapter(ABC):
    """One implementation per simulator (simulators/<name>/adapter.py)."""

    name: str = "abstract"

    @abstractmethod
    def load_robot(self, urdf_path: str, timestep: float) -> None:
        """Load the robot with a fixed base, gravity -9.81 m/s^2 along z, contacts disabled."""

    @abstractmethod
    def joints(self) -> list[JointInfo]:
        """Actuated (revolute) joints in URDF order, with position limits as the simulator sees them."""

    @abstractmethod
    def moving_mass(self) -> float:
        """Total mass of all links that move with at least one joint (kg)."""

    @abstractmethod
    def reset(self, q0: np.ndarray) -> None:
        """Set joint positions, zero velocities and simulation time."""

    @abstractmethod
    def joint_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Current joint positions and velocities."""

    @abstractmethod
    def bias_torques(self) -> np.ndarray:
        """Gravity + Coriolis/centrifugal joint torques at the current state, from the simulator's own dynamics."""

    @abstractmethod
    def apply_torques(self, tau: np.ndarray) -> None:
        """Joint torques to apply during the next step."""

    @abstractmethod
    def step(self) -> None:
        """Advance one timestep."""

    @property
    @abstractmethod
    def sim_time(self) -> float:
        """Simulated time in seconds."""

    @abstractmethod
    def version(self) -> str:
        """Simulator name and version string."""

    def close(self) -> None:
        """Release simulator resources."""
