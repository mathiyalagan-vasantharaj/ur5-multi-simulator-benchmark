"""Joint-space reference trajectories."""
from __future__ import annotations

import numpy as np


def quintic(q0: np.ndarray, q1: np.ndarray, duration: float, t: float) -> tuple[np.ndarray, np.ndarray]:
    """Rest-to-rest quintic polynomial: position and velocity at time t (held at q1 after duration)."""
    s = np.clip(t / duration, 0.0, 1.0)
    pos = 10 * s**3 - 15 * s**4 + 6 * s**5
    vel = (30 * s**2 - 60 * s**3 + 30 * s**4) / duration if t < duration else 0.0
    return q0 + (q1 - q0) * pos, (q1 - q0) * vel
