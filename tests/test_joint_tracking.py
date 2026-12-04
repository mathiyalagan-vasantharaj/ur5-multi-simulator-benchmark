"""The validation experiment must track the reference closely in every simulator."""
from pathlib import Path

from experiments.run_joint_tracking import ROOT, run


def test_tracking(simulator):
    _, rows, summary = run(simulator, ROOT / "experiments/configurations/validation_joint_tracking.yaml")
    assert summary["steps"] == 3000 and len(rows) == 3000
    assert summary["max_tracking_error_rad"] < 0.01
    assert summary["final_error_rad"] < 0.001
