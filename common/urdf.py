"""Minimal URDF reader for limits shared by all simulators (effort limits for torque clipping)."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np


def revolute_effort_limits(urdf_path: str) -> dict[str, float]:
    root = ET.parse(urdf_path).getroot()
    out: dict[str, float] = {}
    for j in root.findall("joint"):
        if j.get("type") in ("revolute", "continuous"):
            lim = j.find("limit")
            out[j.get("name")] = float(lim.get("effort")) if lim is not None and lim.get("effort") else np.inf
    return out
