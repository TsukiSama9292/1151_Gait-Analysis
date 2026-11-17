from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gait_analysis.errors import PoseValidationError, StageError
from gait_analysis.pose import IngestConfig, load_pose_csv


def write_pose_csv(
    path: Path,
    *,
    n: int = 60,
    hz: float = 30.0,
    start: float = 0.0,
    confidence: float = 0.9,
    include_right_confidence: bool = True,
) -> Path:
    t = start + np.arange(n) / hz
    frame = pd.DataFrame(
        {
            "time": t,
            "LAnkle_x": np.linspace(100.0, 110.0, n),
            "LAnkle_y": 200.0 + 10.0 * np.sin(2.0 * math.pi * 1.0 * t),
            "LAnkle_conf": np.full(n, confidence),
            "RAnkle_x": np.linspace(120.0, 130.0, n),
            "RAnkle_y": 200.0 + 10.0 * np.sin(2.0 * math.pi * 1.0 * t + math.pi),
        }
    )
    if include_right_confidence:
        frame["RAnkle_conf"] = np.full(n, confidence)
    frame.to_csv(path, index=False)
    return path


def test_load_parses_filename_metadata(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-3.csv")

    sequence = load_pose_csv(path)

    assert sequence.participant_id == "OAW03"
    assert sequence.model == "Alphapose"
    assert sequence.camera_position == "top"
    assert sequence.walking_direction == "front"
    assert sequence.trial_index == 3
    assert sequence.n_frames == 60
    assert sequence.time_s[0] == pytest.approx(0.0)
    assert sequence.left.y_px.shape == (60,)
    assert sequence.left.confidence is not None


def test_load_accepts_missing_confidence_column(tmp_path: Path) -> None:
    path = write_pose_csv(
        tmp_path / "OAW04-OpenPose-bottom-back-1.csv",
        include_right_confidence=False,
    )

    sequence = load_pose_csv(path)

    assert sequence.right.confidence is None
    assert sequence.left.confidence is not None


def test_load_records_missing_values_without_dropping_frames(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "OAW04-OpenPose-bottom-back-1.csv")
    frame = pd.read_csv(path)
    frame.loc[[5, 6, 7], "LAnkle_y"] = np.nan
    frame.to_csv(path, index=False)

    sequence = load_pose_csv(path)

    assert sequence.n_frames == 60
    assert sequence.missing_frac["LAnkle_y"] == pytest.approx(3 / 60)
    assert np.isnan(sequence.left.y_px).sum() == 3


def test_ingest_config_requires_the_ankle_columns() -> None:
    with pytest.raises(ValueError):
        IngestConfig(required_columns=("time",))
    with pytest.raises(ValueError):
        IngestConfig(confidence_bounds=(1.0, 0.5))
    with pytest.raises(ValueError):
        IngestConfig(confidence_bounds=(-0.1, 1.0))

    config = IngestConfig(
        required_columns=("time", "LAnkle_x", "LAnkle_y", "RAnkle_x", "RAnkle_y", "LAnkle_conf")
    )
    assert "LAnkle_conf" in config.required_columns


def test_load_rejects_missing_required_column(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path).drop(columns=["RAnkle_y"])
    frame.to_csv(path, index=False)

    with pytest.raises(StageError) as excinfo:
        load_pose_csv(path)

    assert excinfo.value.stage == "ingest"
    assert "RAnkle_y" in excinfo.value.reason


def test_load_rejects_non_monotonic_time(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame.loc[10, "time"], frame.loc[11, "time"] = frame.loc[11, "time"], frame.loc[10, "time"]
    frame.to_csv(path, index=False)

    with pytest.raises(StageError) as excinfo:
        load_pose_csv(path)

    assert excinfo.value.stage == "ingest"
    assert "increasing" in excinfo.value.reason


def test_load_rejects_duplicate_timestamps(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame.loc[11, "time"] = frame.loc[10, "time"]
    frame.to_csv(path, index=False)

    with pytest.raises(StageError) as excinfo:
        load_pose_csv(path)

    assert excinfo.value.stage == "ingest"


def test_load_rejects_empty_sequence(tmp_path: Path) -> None:
    path = tmp_path / "OAW03-Alphapose-top-front-1.csv"
    pd.DataFrame(
        columns=[
            "time",
            "LAnkle_x",
            "LAnkle_y",
            "LAnkle_conf",
            "RAnkle_x",
            "RAnkle_y",
            "RAnkle_conf",
        ]
    ).to_csv(path, index=False)

    with pytest.raises(StageError) as excinfo:
        load_pose_csv(path)

    assert excinfo.value.stage == "ingest"
    assert "empty" in excinfo.value.reason


def test_load_accepts_tracker_scores_above_one_by_default(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame.loc[3, "RAnkle_conf"] = 1.4
    frame.to_csv(path, index=False)

    sequence = load_pose_csv(path)

    assert sequence.right.confidence is not None
    assert sequence.right.confidence[3] == pytest.approx(1.4)


def test_load_rejects_negative_confidence_by_default(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame.loc[3, "RAnkle_conf"] = -0.1
    frame.to_csv(path, index=False)

    with pytest.raises(StageError) as excinfo:
        load_pose_csv(path)

    assert excinfo.value.stage == "ingest"
    assert "negative confidence" in excinfo.value.reason


def test_load_rejects_confidence_outside_configured_bounds(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame.loc[3, "RAnkle_conf"] = 1.4
    frame.to_csv(path, index=False)

    with pytest.raises(StageError) as excinfo:
        load_pose_csv(path, IngestConfig(confidence_bounds=(0.0, 1.0)))

    assert excinfo.value.stage == "ingest"
    assert "RAnkle_conf" in excinfo.value.reason


def test_load_rejects_non_numeric_time(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame["time"] = frame["time"].astype(object)
    frame.loc[2, "time"] = "bad"
    frame.to_csv(path, index=False)

    with pytest.raises(PoseValidationError) as excinfo:
        load_pose_csv(path)

    assert excinfo.value.stage == "ingest"
    assert "time" in excinfo.value.reason


def test_load_rejects_non_numeric_confidence(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame["RAnkle_conf"] = frame["RAnkle_conf"].astype(object)
    frame.loc[2, "RAnkle_conf"] = "high"
    frame.to_csv(path, index=False)

    with pytest.raises(PoseValidationError) as excinfo:
        load_pose_csv(path)

    assert excinfo.value.stage == "ingest"
    assert "RAnkle_conf" in excinfo.value.reason


def test_load_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(StageError) as excinfo:
        load_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")

    assert excinfo.value.stage == "ingest"
    assert "not found" in excinfo.value.reason


def test_load_rejects_unrecognised_filename(tmp_path: Path) -> None:
    path = write_pose_csv(tmp_path / "random-name.csv")

    with pytest.raises(StageError) as excinfo:
        load_pose_csv(path)

    assert excinfo.value.stage == "ingest"
    assert "filename" in excinfo.value.reason
