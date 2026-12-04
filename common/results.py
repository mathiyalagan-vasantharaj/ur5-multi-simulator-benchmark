"""Result records: every run stores simulator version, image ID, code revision and config."""
from __future__ import annotations

import csv
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path


def provenance(sim_version: str, config_path: str) -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "simulator": sim_version,
        "image_id": os.environ.get("ROBOTICS_IMAGE_ID", "unknown"),
        "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
        "config": config_path,
        "python": platform.python_version(),
    }


def write_run(out_dir: Path, stem: str, header: list[str], rows: list[list[float]], summary: dict) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path, json_path = out_dir / f"{stem}.csv", out_dir / f"{stem}.json"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    return csv_path, json_path
