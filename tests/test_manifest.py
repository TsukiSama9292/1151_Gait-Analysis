from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    SCHEMA_VERSION,
    config_hash,
    git_dirty,
    new_run_manifest,
    sha256_file,
    validate_source_artefact,
)
from gait_analysis.preprocess_cli import run_preprocess
from gait_analysis.preprocessing import PreprocessConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


def write_pose_csv(path: Path, *, duration_s: float = 20.0, hz: float = 30.0) -> Path:
    n = int(round(duration_s * hz))
    t = np.arange(n) / hz
    frame = pd.DataFrame(
        {
            "time": t,
            "LAnkle_x": np.full(n, 100.0),
            "LAnkle_y": 200.0 + 10.0 * np.sin(2.0 * math.pi * t),
            "LAnkle_conf": np.full(n, 0.9),
            "RAnkle_x": np.full(n, 120.0),
            "RAnkle_y": 200.0 + 10.0 * np.sin(2.0 * math.pi * t + math.pi),
            "RAnkle_conf": np.full(n, 0.9),
        }
    )
    frame.to_csv(path, index=False)
    return path


def init_git_repo(root: Path, *, with_lock: bool = True) -> None:
    root.mkdir(parents=True, exist_ok=True)
    if with_lock:
        (root / "uv.lock").write_text("", encoding="utf-8")
    (root / "tracked.txt").write_text("one\n", encoding="utf-8")
    _git(["init", "-q"], root)
    _git(["add", "."], root)
    _git(
        ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "init"],
        root,
    )


def _git(arguments: list[str], cwd: Path) -> None:
    subprocess.run(["git", *arguments], cwd=cwd, check=True, capture_output=True)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as payload:
        return {key: payload[key] for key in payload.files}


def test_config_hash_is_order_independent() -> None:
    first = {"band_hz": (0.5, 4.0), "target_hz": 30.0}
    second = {"target_hz": 30.0, "band_hz": [0.5, 4.0]}

    assert config_hash(first) == config_hash(second)


def test_config_hash_accepts_dataclass_and_numpy_values() -> None:
    config = PreprocessConfig()

    assert config_hash(config) == config_hash(asdict(config))
    assert config_hash({"target_hz": np.float64(30.0)}) == config_hash({"target_hz": 30.0})
    assert config_hash({"band": np.array([0.5, 4.0])}) == config_hash({"band": [0.5, 4.0]})


def test_sha256_file_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "input.csv"
    payload = b"time,LAnkle_y\n0.0,1.0\n"
    path.write_bytes(payload)

    assert sha256_file(path) == hashlib.sha256(payload).hexdigest()


def test_manifest_records_commit_dirty_flag_lock_and_inputs(tmp_path: Path) -> None:
    input_path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")

    manifest = new_run_manifest(
        config={"target_hz": 30.0, "band_hz": (0.5, 4.0)},
        input_paths=[input_path],
        seed=7,
        repo_root=REPO_ROOT,
        notes={"purpose": "unit-test"},
    )

    assert manifest.seed == 7
    assert re.fullmatch(r"[0-9a-f]{40}", manifest.git_commit)
    assert manifest.git_commit == _head_commit()
    assert isinstance(manifest.git_dirty, bool)
    assert manifest.uv_lock_sha256 == sha256_file(REPO_ROOT / "uv.lock")
    assert re.match(r"\d+\.\d+", manifest.packages["numpy"])
    assert manifest.packages["numpy"] != "not-installed"
    assert manifest.machine["system"]
    assert manifest.inputs[0].path == "external/OAW03-Alphapose-top-front-1.csv"
    assert manifest.inputs[0].sha256 == sha256_file(input_path)
    assert manifest.inputs[0].bytes == input_path.stat().st_size
    assert manifest.notes["purpose"] == "unit-test"
    assert manifest.config_sha256 == config_hash(manifest.config)
    assert manifest.finished_at_utc is None
    assert manifest.schema_version == SCHEMA_VERSION


def test_manifest_git_dirty_tracks_worktree_state(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    init_git_repo(repo)
    input_path = write_pose_csv(repo / "OAW03-Alphapose-top-front-1.csv")
    _git(["add", "."], repo)
    _git(
        ["-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-qm", "add input"],
        repo,
    )

    clean = new_run_manifest(
        config={"target_hz": 30.0},
        input_paths=[input_path],
        seed=1,
        repo_root=repo,
    )
    (repo / "tracked.txt").write_text("two\n", encoding="utf-8")
    dirty = new_run_manifest(
        config={"target_hz": 30.0},
        input_paths=[input_path],
        seed=1,
        repo_root=repo,
    )

    assert clean.git_dirty is False
    assert dirty.git_dirty is True
    assert clean.inputs[0].path == "OAW03-Alphapose-top-front-1.csv"


def test_git_dirty_ignores_the_run_own_output(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    init_git_repo(repo)
    output = repo / "results" / "parity.json"
    output.parent.mkdir()
    output.write_text("{}\n", encoding="utf-8")

    assert git_dirty(repo) is True
    assert git_dirty(repo, ignore_paths=[output]) is False

    (repo / "unrelated.txt").write_text("x\n", encoding="utf-8")
    assert git_dirty(repo, ignore_paths=[output]) is True


def test_git_dirty_ignores_the_run_own_output_directory(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    init_git_repo(repo)
    out_dir = repo / "results" / "visuals"
    out_dir.mkdir(parents=True)
    (out_dir / "mae.png").write_text("x\n", encoding="utf-8")

    assert git_dirty(repo) is True
    assert git_dirty(repo, ignore_paths=[out_dir]) is False

    (repo / "visuals2").mkdir()
    (repo / "visuals2" / "other.png").write_text("x\n", encoding="utf-8")
    assert git_dirty(repo, ignore_paths=[out_dir]) is True

    (repo / "unrelated.txt").write_text("x\n", encoding="utf-8")
    assert git_dirty(repo, ignore_paths=[out_dir]) is True


def test_manifest_requires_uv_lock(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    init_git_repo(repo, with_lock=False)
    input_path = write_pose_csv(repo / "OAW03-Alphapose-top-front-1.csv")

    with pytest.raises(StageError) as excinfo:
        new_run_manifest(
            config={"target_hz": 30.0},
            input_paths=[input_path],
            seed=1,
            repo_root=repo,
        )

    assert excinfo.value.stage == "manifest"
    assert "uv.lock" in excinfo.value.reason


def test_run_id_is_unique_across_rapid_manifests(tmp_path: Path) -> None:
    input_path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")

    run_ids = {
        new_run_manifest(
            config=PreprocessConfig(),
            input_paths=[input_path],
            seed=1,
            repo_root=REPO_ROOT,
        ).run_id
        for _ in range(5)
    }

    assert len(run_ids) == 5


def test_manifest_fails_closed_outside_git_repository(tmp_path: Path) -> None:
    input_path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")

    with pytest.raises(StageError) as excinfo:
        new_run_manifest(
            config=PreprocessConfig(),
            input_paths=[input_path],
            seed=1,
            repo_root=tmp_path,
        )

    assert excinfo.value.stage == "manifest"


def test_manifest_write_and_output_hash_roundtrip(tmp_path: Path) -> None:
    input_path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    output_path = tmp_path / "signal.npz"
    output_path.write_bytes(b"output")

    manifest = new_run_manifest(
        config={"target_hz": 30.0},
        input_paths=[input_path],
        seed=11,
        repo_root=REPO_ROOT,
    )
    manifest.record_output(output_path, display_path="relative/signal.npz")
    manifest.mark_finished()
    manifest_path = tmp_path / "manifest.json"
    manifest.write(manifest_path)

    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert payload["run_id"] == manifest.run_id
    assert payload["outputs"][0]["path"] == "relative/signal.npz"
    assert payload["outputs"][0]["sha256"] == sha256_file(output_path)
    assert payload["seed"] == 11
    assert payload["config"]["target_hz"] == 30.0
    assert payload["finished_at_utc"] is not None
    assert payload["machine"]["system"]
    assert not list(tmp_path.glob("*.tmp"))


def test_run_preprocess_writes_signal_features_and_manifest(tmp_path: Path) -> None:
    input_path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    out_dir = tmp_path / "run"

    manifest = run_preprocess(
        input_path=input_path,
        out_dir=out_dir,
        repo_root=REPO_ROOT,
        seed=20261118,
    )
    run_dir = out_dir / manifest.run_id
    payload = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    features = json.loads(
        (run_dir / "OAW03-Alphapose-top-front-1.features.json").read_text(encoding="utf-8")
    )
    arrays = load_npz(run_dir / "OAW03-Alphapose-top-front-1.signal.npz")

    assert (run_dir / "OAW03-Alphapose-top-front-1.signal.npz").is_file()
    assert payload["run_id"] == manifest.run_id
    assert payload["notes"]["participant_id"] == "OAW03"
    assert payload["notes"]["dataset_id"] == "TOAGA"
    assert payload["notes"]["stage"] == "ingest+preprocess"
    assert payload["notes"]["coordinate_frame"] == "image_px_y_down"
    assert payload["notes"]["calibration_status"] == "pixels_only"
    assert payload["notes"]["time_origin"] == "first_pose_sample"
    assert payload["finished_at_utc"] is not None
    assert payload["config"]["preprocess"]["target_hz"] == 30.0
    assert payload["config"]["ingest"]["confidence_bounds"] is None
    assert features["run_id"] == manifest.run_id
    assert features["config_sha256"] == manifest.config_sha256
    assert features["input_sha256"] == manifest.inputs[0].sha256
    assert features["left_confidence_available"] is True
    assert features["left_low_conf_source_frac"] == 0.0
    assert features["source_hz_effective"] == pytest.approx(30.0, abs=0.1)
    assert len(payload["outputs"]) == 2
    assert all(not Path(output["path"]).is_absolute() for output in payload["outputs"])
    assert all(output["path"].startswith("external/") for output in payload["outputs"])
    assert {
        "run_id",
        "time_s",
        "left_ankle_y_px",
        "right_ankle_y_px",
        "source_time_s",
        "left_confidence_source",
        "left_observed_mask",
        "left_valid_mask",
        "source_time_offset_s",
    } <= set(arrays)
    assert str(arrays["run_id"]) == manifest.run_id
    assert arrays["left_confidence_source"].shape == arrays["source_time_s"].shape
    assert arrays["time_s"].shape == arrays["left_ankle_y_px"].shape
    assert features["array_alignment"]["left_confidence_source"] == "source_frames"
    assert features["confidence_policy"].startswith("source frames")


def test_run_preprocess_keeps_missing_confidence_aligned_to_source_frames(
    tmp_path: Path,
) -> None:
    input_path = write_pose_csv(
        tmp_path / "OAW04-OpenPose-bottom-back-1.csv",
        duration_s=40.0,
        hz=10.0,
    )
    frame = pd.read_csv(input_path)
    frame = frame.drop(columns=["LAnkle_conf", "RAnkle_conf"])
    frame.to_csv(input_path, index=False)

    manifest = run_preprocess(
        input_path=input_path,
        out_dir=tmp_path / "run",
        repo_root=REPO_ROOT,
    )
    run_dir = tmp_path / "run" / manifest.run_id
    arrays = load_npz(run_dir / "OAW04-OpenPose-bottom-back-1.signal.npz")
    features = json.loads(
        (run_dir / "OAW04-OpenPose-bottom-back-1.features.json").read_text(encoding="utf-8")
    )

    assert arrays["left_confidence_source"].shape == arrays["source_time_s"].shape
    assert arrays["right_confidence_source"].shape == arrays["source_time_s"].shape
    assert arrays["left_confidence_source"].shape != arrays["time_s"].shape
    assert np.isnan(arrays["left_confidence_source"]).all()
    assert np.isnan(arrays["right_confidence_source"]).all()
    assert features["left_confidence_available"] is False
    assert features["array_alignment"]["left_confidence_source"] == "source_frames"


def test_run_preprocess_measurements_are_reproducible(tmp_path: Path) -> None:
    input_path = write_pose_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    out_dir = tmp_path / "run"

    first = run_preprocess(input_path=input_path, out_dir=out_dir, repo_root=REPO_ROOT)
    second = run_preprocess(input_path=input_path, out_dir=out_dir, repo_root=REPO_ROOT)
    first_arrays = load_npz(out_dir / first.run_id / "OAW03-Alphapose-top-front-1.signal.npz")
    second_arrays = load_npz(out_dir / second.run_id / "OAW03-Alphapose-top-front-1.signal.npz")

    assert first.run_id != second.run_id
    assert np.array_equal(first_arrays["time_s"], second_arrays["time_s"])
    assert np.array_equal(first_arrays["left_ankle_y_px"], second_arrays["left_ankle_y_px"])
    assert np.allclose(first_arrays["left_confidence_source"], 0.9)
    assert first_arrays["left_confidence_source"].shape == first_arrays["source_time_s"].shape


def test_validate_source_artefact_reports_each_provenance_problem(tmp_path: Path) -> None:
    output = tmp_path / "transport.json"
    output.write_text("{}\n", encoding="utf-8")
    digest = sha256_file(output)
    payload = {
        "artifact_role": "canonical",
        "git_dirty": False,
        "run_id": "run",
        "git_commit": "abc",
        "config_sha256": "cfg",
        "uv_lock_sha256": "lock",
    }
    manifest = {
        "run_id": "run",
        "git_commit": "abc",
        "config_sha256": "cfg",
        "uv_lock_sha256": "lock",
        "finished_at_utc": "2026-01-01T00:00:00Z",
        "outputs": [{"sha256": digest}],
    }

    assert (
        validate_source_artefact(
            payload,
            manifest,
            output,
            label="transport",
            design_complete=True,
        )
        == []
    )

    problems = validate_source_artefact(
        {**payload, "artifact_role": "failed_debug", "git_dirty": True},
        {**manifest, "outputs": [{"sha256": "wrong"}]},
        output,
        label="transport",
        design_complete=False,
    )

    assert any("not canonical" in problem for problem in problems)
    assert any("dirty tree" in problem for problem in problems)
    assert any("not design-complete" in problem for problem in problems)
    assert any("SHA256" in problem for problem in problems)


def _head_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()
