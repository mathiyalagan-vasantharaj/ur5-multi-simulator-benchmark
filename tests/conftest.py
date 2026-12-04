import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
URDF = str(ROOT / "models/ur5/ur5.urdf")
SIMULATORS = [s for s in ("mujoco", "pybullet") if importlib.util.find_spec(s)]


def pytest_generate_tests(metafunc):
    if "simulator" in metafunc.fixturenames:
        metafunc.parametrize("simulator", SIMULATORS)


@pytest.fixture
def urdf():
    return URDF
