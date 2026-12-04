"""The simulator-independent RNEA (used for Gazebo) must match MuJoCo's own dynamics."""
import numpy as np
import pytest

from common.dynamics import UrdfDynamics
from tests.conftest import URDF

mujoco = pytest.importorskip("mujoco")


def test_rnea_matches_mujoco():
    from simulators.mujoco.adapter import MuJoCoAdapter
    sim = MuJoCoAdapter()
    sim.load_robot(URDF, 0.001)
    dyn = UrdfDynamics(URDF)
    assert dyn.actuated == [j.name for j in sim.joints()]
    rng = np.random.default_rng(0)
    for _ in range(20):
        q, qd, qdd = rng.uniform(-3, 3, 6), rng.uniform(-2, 2, 6), rng.uniform(-5, 5, 6)
        sim.reset(q)
        sim.d.qvel[:] = qd
        mujoco.mj_forward(sim.m, sim.d)
        np.testing.assert_allclose(dyn.bias(q, qd), sim.d.qfrc_bias, atol=1e-9)
        sim.d.qacc[:] = qdd
        mujoco.mj_inverse(sim.m, sim.d)
        np.testing.assert_allclose(dyn.rnea(q, qd, qdd), sim.d.qfrc_inverse, atol=1e-9)
