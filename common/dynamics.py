"""Simulator-independent rigid-body dynamics from the URDF (recursive Newton-Euler).

Used where a simulator does not expose its own inverse dynamics (Gazebo). Validated against MuJoCo's
qfrc_bias in tests/test_dynamics.py. Handles revolute/continuous and fixed joints in a tree.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

GRAVITY = np.array([0.0, 0.0, -9.81])


def _rpy(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _origin(el) -> tuple[np.ndarray, np.ndarray]:
    o = el.find("origin") if el is not None else None
    xyz = np.array([float(v) for v in o.get("xyz", "0 0 0").split()]) if o is not None else np.zeros(3)
    rpy = [float(v) for v in o.get("rpy", "0 0 0").split()] if o is not None else [0.0, 0.0, 0.0]
    return xyz, _rpy(rpy)


class UrdfDynamics:
    """Bias torques (gravity + Coriolis/centrifugal) for the actuated joints, in URDF order."""

    def __init__(self, urdf_path: str, gravity: np.ndarray = GRAVITY):
        root = ET.parse(urdf_path).getroot()
        self.gravity = np.asarray(gravity, float)
        self.inertial = {}
        for link in root.findall("link"):
            i = link.find("inertial")
            if i is None:
                self.inertial[link.get("name")] = (0.0, np.zeros(3), np.zeros((3, 3)))
                continue
            com, r = _origin(i)
            a = i.find("inertia").attrib
            ixx, ixy, ixz, iyy, iyz, izz = (float(a[k]) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"))
            inertia = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
            self.inertial[link.get("name")] = (float(i.find("mass").get("value")), com, r @ inertia @ r.T)
        joints = root.findall("joint")
        children = {j.find("child").get("link") for j in joints}
        roots = [lk.get("name") for lk in root.findall("link") if lk.get("name") not in children]
        assert len(roots) == 1, f"URDF must have one root link, found {roots}"
        self.root = roots[0]
        # Topological order: parents before children.
        self.order, self.actuated = [], []
        frontier = [self.root]
        while frontier:
            parent = frontier.pop(0)
            for j in joints:
                if j.find("parent").get("link") != parent:
                    continue
                xyz, r = _origin(j)
                ax = j.find("axis")
                axis = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.array([1.0, 0, 0])
                moving = j.get("type") in ("revolute", "continuous")
                if moving:
                    self.actuated.append(j.get("name"))
                elif j.get("type") != "fixed":
                    raise ValueError(f"unsupported joint type {j.get('type')}")
                self.order.append((j.get("name"), parent, j.find("child").get("link"), xyz, r,
                                   axis / np.linalg.norm(axis), moving))
                frontier.append(j.find("child").get("link"))
        self.index = {n: k for k, n in enumerate(self.actuated)}
        self.limits = {}
        for j in joints:
            if j.get("name") in self.index:
                lim = j.find("limit")
                self.limits[j.get("name")] = (float(lim.get("lower", "-inf")), float(lim.get("upper", "inf")))
        # Links that move with at least one actuated joint.
        moving_links, parent_joint = set(), {e[2]: e for e in self.order}
        for link in self.inertial:
            a = link
            while a in parent_joint:
                if parent_joint[a][6]:
                    moving_links.add(link)
                    break
                a = parent_joint[a][1]
        self.moving_links = moving_links

    def moving_mass(self) -> float:
        return float(sum(self.inertial[k][0] for k in self.moving_links))

    def rnea(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
        """Joint torques for (q, qd, qdd); gravity is included as a base acceleration of -g."""
        R = {self.root: np.eye(3)}
        p = {self.root: np.zeros(3)}
        w = {self.root: np.zeros(3)}
        dw = {self.root: np.zeros(3)}
        dv = {self.root: -self.gravity}  # acceleration of each link frame origin
        z, F, N, c = {}, {}, {}, {}
        for name, par, ch, xyz, r, axis, moving in self.order:
            Rj = R[par] @ r
            p[ch] = p[par] + R[par] @ xyz
            d = p[ch] - p[par]
            dv[ch] = dv[par] + np.cross(dw[par], d) + np.cross(w[par], np.cross(w[par], d))
            if moving:
                k = self.index[name]
                z[ch] = Rj @ axis
                R[ch] = Rj @ _axis_angle(axis, q[k])
                w[ch] = w[par] + z[ch] * qd[k]
                dw[ch] = dw[par] + z[ch] * qdd[k] + np.cross(w[par], z[ch] * qd[k])
            else:
                R[ch], w[ch], dw[ch] = Rj, w[par], dw[par]
        for link in R:
            m, com, inertia = self.inertial.get(link, (0.0, np.zeros(3), np.zeros((3, 3))))
            c[link] = R[link] @ com
            a_c = dv[link] + np.cross(dw[link], c[link]) + np.cross(w[link], np.cross(w[link], c[link]))
            iw = R[link] @ inertia @ R[link].T
            F[link] = m * a_c
            N[link] = iw @ dw[link] + np.cross(w[link], iw @ w[link])
        f = {k: v.copy() for k, v in F.items()}
        n = {k: N[k] + np.cross(c[k], F[k]) for k in F}  # moments about each link frame origin
        tau = np.zeros(len(self.actuated))
        for name, par, ch, _, _, _, moving in reversed(self.order):
            if moving:
                tau[self.index[name]] = z[ch] @ n[ch]
            f[par] = f[par] + f[ch]
            n[par] = n[par] + n[ch] + np.cross(p[ch] - p[par], f[ch])
        return tau

    def bias(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        return self.rnea(q, qd, np.zeros_like(q))
