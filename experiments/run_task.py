"""Run N trials of one benchmark task in one simulator; write per-trial records and a summary.

Usage: python3 -m experiments.run_task --task task_05 --simulator mujoco [--trials 10] [--out experiments/raw_data]
Each task module (tasks/<task>/task.py) defines NAME, PARAMS, optional prepare(urdf) and
run_trial(simulator, urdf, trial, context). Trial i uses random seed i, identical in every simulator.
"""
from __future__ import annotations

import argparse
import importlib
import json
import statistics
from pathlib import Path

from common.results import provenance

ROOT = Path(__file__).resolve().parents[1]
URDF = str(ROOT / "models/ur5/ur5.urdf")
TASKS = ["task_01", "task_02", "task_03", "task_04", "task_05", "task_06"]


def summarize(trials: list[dict]) -> dict:
    out = {"trials": len(trials), "successes": sum(t["success"] for t in trials)}
    out["success_rate"] = round(out["successes"] / len(trials), 3)
    out["physics_failures"] = sum(t["physics_failure"] is not None for t in trials)
    for k, v in trials[0].items():
        vals = [t[k] for t in trials if isinstance(t.get(k), (int, float)) and not isinstance(t.get(k), bool)]
        if len(vals) == len(trials) and k not in ("trial",):
            out[k] = {"mean": round(statistics.fmean(vals), 6), "std": round(statistics.pstdev(vals), 6),
                      "min": round(min(vals), 6), "max": round(max(vals), 6)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=TASKS)
    ap.add_argument("--simulator", required=True, choices=["mujoco", "pybullet", "gazebo"])
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--out", default=str(ROOT / "experiments/raw_data"))
    a = ap.parse_args()
    mod = importlib.import_module(f"tasks.{a.task}.task")
    ctx = mod.prepare(URDF) if hasattr(mod, "prepare") else None
    trials = []
    for i in range(a.trials):
        m = mod.run_trial(a.simulator, URDF, i, ctx)
        trials.append(m)
        print(f"{a.task} {a.simulator} trial {i}: success={m['success']} failure={m['physics_failure']} "
              f"rtf={m['real_time_factor']}", flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{a.task}_{a.simulator}"
    with open(out / f"{stem}_trials.jsonl", "w") as f:
        for t in trials:
            f.write(json.dumps(t, sort_keys=True) + "\n")
    summary = {**provenance(trials[0]["simulator"], f"tasks/{a.task}/task.py"), "task": mod.NAME,
               "params": mod.PARAMS, "context": getattr(mod, "context_summary", lambda c: None)(ctx),
               "summary": summarize(trials)}
    (out / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    s = summary["summary"]
    print(f"{a.task} {a.simulator}: success {s['successes']}/{s['trials']}, physics failures {s['physics_failures']} "
          f"-> {stem}_summary.json")


if __name__ == "__main__":
    main()
