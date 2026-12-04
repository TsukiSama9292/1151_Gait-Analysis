"""Synthetic Health&Gait pose and metadata fixtures."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import pandas as pd


def write_health_gait_json(
    path: Path,
    *,
    seconds: float = 20.0,
    hz: float = 30.0,
    gait_hz: float = 1.0,
    leading_null: int = 15,
    trailing_null: int = 10,
    missing_ankle: int | None = None,
    frame_stride: int = 1,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = int(round(seconds * hz))
    payload: list[dict[str, object]] = []
    for index in range(0, frames, frame_stride):
        if index < leading_null or index >= frames - trailing_null:
            payload.append({"frame": index, "joints": None, "box": None})
            continue
        t = index / hz
        left_y = 200.0 + 10.0 * math.sin(2.0 * math.pi * gait_hz * t)
        right_y = 200.0 + 10.0 * math.sin(2.0 * math.pi * gait_hz * t + math.pi)
        joints: dict[str, object] = {
            "l_ankle": {"x": 100.0, "y": left_y},
            "r_ankle": {"x": 120.0, "y": right_y},
        }
        if missing_ankle == index:
            joints.pop("r_ankle")
        payload.append({"frame": index, "joints": joints, "box": None})
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_health_gait_metadata(
    root: Path,
    participants: dict[str, tuple[float, int]],
    *,
    cadence_steps_min: float = 120.0,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    ids = list(participants)
    gait = pd.DataFrame(
        {
            "ID": ids,
            "Cadence_UGS": [cadence_steps_min] * len(ids),
            "Cadence_FGS": [cadence_steps_min] * len(ids),
        }
    )
    measures = pd.DataFrame(
        {
            "ID": ids,
            "Sex": [participants[participant][1] for participant in ids],
            "Age": [participants[participant][0] for participant in ids],
        }
    )
    estimation = pd.DataFrame(
        {
            "ID": ids,
            "Cadence_UGS": [cadence_steps_min] * len(ids),
            "Cadence_FGS": [cadence_steps_min] * len(ids),
        }
    )
    gait.to_csv(root / "gait_parameters.csv", index=False)
    measures.to_csv(root / "patients_measures.csv", index=False)
    estimation.to_csv(root / "gait_parameters_estimation.csv", index=False)
    return root


def build_health_gait_tree(
    root: Path,
    participants: dict[str, tuple[float, int]],
    *,
    clips_per_speed: int = 2,
) -> Path:
    for participant in participants:
        for speed in ("UGS", "FGS"):
            for index in range(1, clips_per_speed + 1):
                clothing = "WJ" if index % 2 else "WoJ"
                write_health_gait_json(
                    root / participant / speed / f"{clothing}_{index}_AlphaPose.json"
                )
    return root


def clean_git_repo(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "uv.lock").write_text("", encoding="utf-8")
    (root / "README.md").write_text("test repo\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.email=test@example.com",
            "-c",
            "user.name=Test",
            "commit",
            "-qm",
            "init",
        ],
        cwd=root,
        check=True,
    )
    return root
