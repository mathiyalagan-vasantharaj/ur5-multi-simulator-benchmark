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

    def link_poses(self, q: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """World pose (rotation matrix, position) of every link frame."""
        R, p = {self.root: np.eye(3)}, {self.root: np.zeros(3)}
        for name, par, ch, xyz, r, axis, moving in self.order:
            p[ch] = p[par] + R[par] @ xyz
            R[ch] = R[par] @ r @ (_axis_angle(axis, q[self.index[name]]) if moving else np.eye(3))
        return {k: (R[k], p[k]) for k in R}

    def _prepare(self):
        """Integer-indexed copies of the tree for the fast recursion (built once)."""
        links = [self.root] + [e[2] for e in self.order]
        ix = {k: n for n, k in enumerate(links)}
        self._par = [ix[e[1]] for e in self.order]
        self._xyz = [e[3] for e in self.order]
        self._r = [e[4] for e in self.order]
        self._axis = [e[5] for e in self.order]
        self._dof = [self.index[e[0]] if e[6] else -1 for e in self.order]
        self._skew = [np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]) for a in self._axis]
        inert = [self.inertial.get(k, (0.0, np.zeros(3), np.zeros((3, 3)))) for k in links]
        self._m = np.array([v[0] for v in inert])
        self._com = [v[1] for v in inert]
        self._I = [v[2] for v in inert]
        self._nl = len(links)

    def rnea(self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray) -> np.ndarray:
        """Joint torques for (q, qd, qdd); gravity is included as a base acceleration of -g."""
        if not hasattr(self, "_par"):
            self._prepare()
        n = self._nl
        R = [None] * n
        p = np.zeros((n, 3))
        w = np.zeros((n, 3))
        dw = np.zeros((n, 3))
        dv = np.zeros((n, 3))
        z = np.zeros((n, 3))
        R[0] = np.eye(3)
        dv[0] = -self.gravity
        cross = np.cross
        for k in range(1, n):
            a, d = self._par[k - 1], self._dof[k - 1]
            Ra = R[a]
            p[k] = p[a] + Ra @ self._xyz[k - 1]
            dd = p[k] - p[a]
            dv[k] = dv[a] + cross(dw[a], dd) + cross(w[a], cross(w[a], dd))
            Rj = Ra @ self._r[k - 1]
            if d >= 0:
                K = self._skew[k - 1]
                s, c = np.sin(q[d]), np.cos(q[d])
                R[k] = Rj @ (np.eye(3) + s * K + (1 - c) * (K @ K))
                z[k] = Rj @ self._axis[k - 1]
                w[k] = w[a] + z[k] * qd[d]
                dw[k] = dw[a] + z[k] * qdd[d] + cross(w[a], z[k] * qd[d])
            else:
                R[k], w[k], dw[k] = Rj, w[a], dw[a]
        f = np.zeros((n, 3))
        nm = np.zeros((n, 3))
        for k in range(n):
            c = R[k] @ self._com[k]
            ac = dv[k] + cross(dw[k], c) + cross(w[k], cross(w[k], c))
            iw = R[k] @ self._I[k] @ R[k].T
            f[k] = self._m[k] * ac
            nm[k] = iw @ dw[k] + cross(w[k], iw @ w[k]) + cross(c, f[k])
        tau = np.zeros(len(self.actuated))
        for k in range(n - 1, 0, -1):
            a, d = self._par[k - 1], self._dof[k - 1]
            if d >= 0:
                tau[d] = z[k] @ nm[k]
            f[a] += f[k]
            nm[a] += nm[k] + cross(p[k] - p[a], f[k])
        return tau

    def bias(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        return self.rnea(q, qd, np.zeros_like(q))
