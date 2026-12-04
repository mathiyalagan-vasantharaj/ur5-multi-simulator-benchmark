import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
URDF = str(ROOT / "models/ur5/ur5.urdf")


def _available(name: str) -> bool:
    module = "gz.sim8" if name == "gazebo" else name
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:  # parent package "gz" missing
        return False


SIMULATORS = [s for s in ("mujoco", "pybullet", "gazebo") if _available(s)]


def pytest_generate_tests(metafunc):
    if "simulator" in metafunc.fixturenames:
        metafunc.parametrize("simulator", SIMULATORS)


@pytest.fixture
def urdf():
    return URDF
