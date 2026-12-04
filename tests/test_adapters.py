"""Adapter contract and cross-simulator model equivalence."""
import numpy as np
import pytest

from simulators.registry import make_adapter
from tests.conftest import SIMULATORS, URDF

UR5_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]


def test_joint_names(simulator):
    sim = make_adapter(simulator)
    sim.load_robot(URDF, 0.001)
    assert [j.name for j in sim.joints()] == UR5_JOINTS
    sim.close()


def test_static_hold_with_gravity_compensation(simulator):
    """With bias torques only, the arm must stay where it is (dynamics and compensation agree)."""
    sim = make_adapter(simulator)
    sim.load_robot(URDF, 0.001)
    q0 = np.array([0.0, -1.2, 1.0, -1.0, -1.57, 0.0])
    sim.reset(q0)
    for _ in range(1000):
        sim.apply_torques(sim.bias_torques())
        sim.step()
    q, _ = sim.joint_state()
    assert np.abs(q - q0).max() < 1e-3
    assert abs(sim.sim_time - 1.0) < 1e-6
    sim.close()


@pytest.mark.skipif(len(SIMULATORS) < 2, reason="needs both MuJoCo and PyBullet in this environment")
def test_models_equivalent():
    sims = {}
    for s in SIMULATORS:
        sims[s] = make_adapter(s)
        sims[s].load_robot(URDF, 0.001)
    a, b = sims["mujoco"], sims["pybullet"]
    for ja, jb in zip(a.joints(), b.joints()):
        assert ja.name == jb.name
        assert ja.lower == pytest.approx(jb.lower, abs=1e-6) and ja.upper == pytest.approx(jb.upper, abs=1e-6)
    assert a.moving_mass() == pytest.approx(b.moving_mass(), rel=1e-6)
    q = np.array([0.3, -1.0, 1.2, -0.8, -1.3, 0.2])
    a.reset(q)
    b.reset(q)
    np.testing.assert_allclose(a.bias_torques(), b.bias_torques(), rtol=1e-3, atol=1e-3)
    for s in sims.values():
        s.close()
