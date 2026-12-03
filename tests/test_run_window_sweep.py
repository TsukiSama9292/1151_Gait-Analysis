from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from gait_analysis.manifest import config_hash, sha256_file
from gait_analysis.reliability import ReliabilityFeatures, ReliabilityPrediction

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "run_window_sweep",
    REPO_ROOT / "scripts" / "run_window_sweep.py",
)
assert _SPEC is not None and _SPEC.loader is not None
run_window_sweep = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_window_sweep)

MODELS = ("Alphapose", "Detectron", "OpenPose")
REFERENCES = {"OAW01": 100.0, "OAW02": 120.0}


def _write_pose_csv(path: Path, *, cadence_steps_min: float, duration_s: float = 20.0) -> Path:
    rng = np.random.default_rng(11)
    hz = 30.0
    n = int(round(duration_s * hz)) + 1
    t = np.arange(n) / hz
    gait_hz = cadence_steps_min / 120.0
    left = 200.0 + 10.0 * np.sin(2.0 * math.pi * gait_hz * t) + rng.normal(0.0, 0.05, n)
    right = 200.0 + 10.0 * np.sin(2.0 * math.pi * gait_hz * t + math.pi) + rng.normal(0.0, 0.05, n)
    frame = pd.DataFrame(
        {
            "time": t,
            "LAnkle_x": np.full(n, 100.0),
            "LAnkle_y": left,
            "LAnkle_conf": np.full(n, 0.9),
            "RAnkle_x": np.full(n, 120.0),
            "RAnkle_y": right,
            "RAnkle_conf": np.full(n, 0.9),
        }
    )
    frame.to_csv(path, index=False)
    return path


def _prediction(
    participant: str,
    clip_key: str,
    model: str,
    reference: float,
) -> ReliabilityPrediction:
    clip_id = f"{participant}-{model}-top-front-1.csv"
    return ReliabilityPrediction(
        clip_id=clip_id,
        clip_key=clip_key,
        participant_id=participant,
        model=model,
        cadence_steps_min=reference,
        reference_cadence_steps_min=reference,
        abs_error_steps_min=0.0,
        target_log_error=0.0,
        sigma_hat_steps_min=1.0,
        features=ReliabilityFeatures(
            clip_id=clip_id,
            clip_key=clip_key,
            participant_id=participant,
            model=model,
            cadence_steps_min=reference,
            cross_model_deviation_steps_min=0.0,
            ankle_confidence_mean=0.9,
            missing_rate=0.0,
            acf_peak=0.6,
            flags=(),
        ),
        imputed_features=(),
        flags=(),
    )


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    pose_root = tmp_path / "pose"
    pose_root.mkdir()
    predictions: list[ReliabilityPrediction] = []
    for participant, reference in REFERENCES.items():
        clip_key = f"{participant}|top|front|1"
        for model in MODELS:
            name = f"{participant}-{model}-top-front-1.csv"
            _write_pose_csv(pose_root / name, cadence_steps_min=reference)
            predictions.append(_prediction(participant, clip_key, model, reference))
    reliability = {
        "run_id": "20261203T000000000000Z-window",
        "git_commit": "a" * 40,
        "git_dirty": False,
        "artifact_role": "canonical",
        "design_complete": True,
        "config_sha256": "b" * 64,
        "uv_lock_sha256": "c" * 64,
        "n_participants": len(REFERENCES),
        "n_clips": len(REFERENCES),
        "n_predictions": len(predictions),
        "predictions": [asdict(row) for row in predictions],
    }
    reliability_path = tmp_path / "reliability.json"
    reliability_path.write_text(json.dumps(reliability), encoding="utf-8")
    manifest = {
        "run_id": reliability["run_id"],
        "git_commit": reliability["git_commit"],
        "config_sha256": reliability["config_sha256"],
        "uv_lock_sha256": reliability["uv_lock_sha256"],
        "finished_at_utc": "2026-12-03T00:01:00+00:00",
        "outputs": [
            {
                "path": "reliability.json",
                "sha256": sha256_file(reliability_path),
                "bytes": reliability_path.stat().st_size,
            }
        ],
    }
    manifest_path = reliability_path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return reliability_path, manifest_path, pose_root


def _clean_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "uv.lock").write_text("", encoding="utf-8")
    (repo / "README.md").write_text("test repo\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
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
        cwd=repo,
        check=True,
    )
    return repo


def _run(
    repo: Path,
    fixture: tuple[Path, Path, Path],
    extra_args: tuple[str, ...] = (),
) -> int:
    reliability, reliability_manifest, pose_root = fixture
    out = repo / "results" / "window_sweep.json"
    out.parent.mkdir()
    return run_window_sweep.main(
        [
            "--reliability-results",
            str(reliability),
            "--reliability-manifest",
            str(reliability_manifest),
            "--pose-root",
            str(pose_root),
            "--out",
            str(out),
            "--repo-root",
            str(repo),
            "--seed",
            "7",
            *extra_args,
        ]
    )


def test_clean_run_writes_a_canonical_artifact_with_parity_and_provenance(
    tmp_path: Path,
) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)

    assert _run(repo, fixture) == 0

    out = repo / "results" / "window_sweep.json"
    payload = json.loads(out.read_text(encoding="utf-8"))
    manifest = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))

    assert payload["artifact_role"] == "canonical"
    assert payload["git_dirty"] is False
    assert payload["design"]["complete"] is True
    assert payload["design"]["frozen_grid"] is True
    assert payload["design"]["frozen_parity_tolerance"] is True
    assert payload["design"]["full_clip_parity_match"] is True
    assert payload["full_clip_parity"]["n_rows"] == 6
    assert payload["scope"]["analysis_role"] == "secondary_descriptive"
    assert payload["window_config"]["durations_s"] == [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    assert len(payload["conditions"]) == 12
    assert all(condition["n_attempted"] == 6 for condition in payload["conditions"])
    assert len(payload["window_rows"]) == 72
    assert payload["minimum_duration"]["primary"]["all_models"]["centered"]["conclusion"]
    assert payload["minimum_duration"]["primary"]["Alphapose"]["centered"]["conclusion"]
    assert payload["minimum_duration"]["strict"]["all_models"]["centered"]["conclusion"]
    assert payload["minimum_duration"]["wide"]["all_models"]["shifted"]["conclusion"]
    assert payload["config_sha256"] == config_hash(payload["config"])
    assert manifest["config"] == payload["config"]
    assert manifest["outputs"][0]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert manifest["finished_at_utc"] is not None


def test_override_grid_is_never_canonical(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)

    assert _run(repo, fixture, ("--durations-s", "3", "4")) == 1

    canonical = repo / "results" / "window_sweep.json"
    failed = repo / "results" / "window_sweep.failed.json"
    assert not canonical.exists()
    payload = json.loads(failed.read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["design"]["frozen_grid"] is False
    assert payload["window_config"]["durations_s"] == [3.0, 4.0]


def test_loose_parity_tolerance_is_never_canonical(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)

    assert _run(repo, fixture, ("--parity-tolerance-steps-min", "0.1")) == 1

    canonical = repo / "results" / "window_sweep.json"
    failed = repo / "results" / "window_sweep.failed.json"
    assert not canonical.exists()
    payload = json.loads(failed.read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["design"]["frozen_parity_tolerance"] is False


def test_allow_failed_keeps_the_failed_artifact_role(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)

    assert _run(repo, fixture, ("--durations-s", "3", "4", "--allow-failed")) == 0

    canonical = repo / "results" / "window_sweep.json"
    failed = repo / "results" / "window_sweep.failed.json"
    assert not canonical.exists()
    payload = json.loads(failed.read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"


def test_dirty_tree_routes_the_default_output_to_failed(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)
    (repo / "README.md").write_text("dirty\n", encoding="utf-8")

    assert _run(repo, fixture) == 1

    canonical = repo / "results" / "window_sweep.json"
    failed = repo / "results" / "window_sweep.failed.json"
    assert not canonical.exists()
    payload = json.loads(failed.read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["git_dirty"] is True
