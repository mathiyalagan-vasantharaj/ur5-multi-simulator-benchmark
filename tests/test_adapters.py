"""Adapter contract and cross-simulator model equivalence."""
import numpy as np
import pytest

from common.dynamics import UrdfDynamics
from simulators.registry import make_adapter
from tests.conftest import URDF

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


def test_model_matches_urdf_reference(simulator):
    """Each simulator against the same URDF reference, so equivalence holds transitively across images."""
    ref = UrdfDynamics(URDF)
    sim = make_adapter(simulator)
    sim.load_robot(URDF, 0.001)
    for j in sim.joints():
        assert (j.lower, j.upper) == pytest.approx(ref.limits[j.name], abs=1e-9)
    assert sim.moving_mass() == pytest.approx(ref.moving_mass(), rel=1e-6)
    q = np.array([0.3, -1.0, 1.2, -0.8, -1.3, 0.2])
    sim.reset(q)
    np.testing.assert_allclose(sim.bias_torques(), ref.bias(q, np.zeros(6)), atol=1e-6)
    sim.close()
