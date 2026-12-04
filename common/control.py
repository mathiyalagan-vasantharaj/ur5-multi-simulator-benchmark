"""Identical control law for every simulator: PD + simulator-computed gravity/Coriolis compensation."""
from __future__ import annotations

import numpy as np


def pd_with_bias(q, qd, q_ref, qd_ref, kp, kd, bias, effort_limits):
    tau = kp * (q_ref - q) + kd * (qd_ref - qd) + bias
    return np.clip(tau, -effort_limits, effort_limits)
