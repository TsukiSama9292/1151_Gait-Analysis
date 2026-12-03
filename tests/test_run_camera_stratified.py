from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path

from gait_analysis.evaluation import EvaluationConfig, FusionClipRecord, build_units
from gait_analysis.manifest import config_hash, sha256_file
from gait_analysis.reliability import ReliabilityFeatures, ReliabilityPrediction
from gait_analysis.stratified import stratify_units

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "run_camera_stratified",
    REPO_ROOT / "scripts" / "run_camera_stratified.py",
)
assert _SPEC is not None and _SPEC.loader is not None
run_camera_stratified = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_camera_stratified)

MODELS = ("Alphapose", "Detectron", "OpenPose")
CAMERAS = ("top", "bottom")
DIRECTIONS = ("front", "back")
REFERENCES = {"OAW01": 100.0, "OAW02": 110.0}


def _prediction(
    participant: str,
    clip_key: str,
    model: str,
    cadence: float,
    reference: float,
) -> ReliabilityPrediction:
    error = abs(cadence - reference)
    return ReliabilityPrediction(
        clip_id=f"{clip_key}-{model}.csv",
        clip_key=clip_key,
        participant_id=participant,
        model=model,
        cadence_steps_min=cadence,
        reference_cadence_steps_min=reference,
        abs_error_steps_min=error,
        target_log_error=math.log(error + 1.0),
        sigma_hat_steps_min=1.0,
        features=ReliabilityFeatures(
            clip_id=f"{clip_key}-{model}.csv",
            clip_key=clip_key,
            participant_id=participant,
            model=model,
            cadence_steps_min=cadence,
            cross_model_deviation_steps_min=0.5,
            ankle_confidence_mean=0.6,
            missing_rate=0.0,
            acf_peak=0.5,
            flags=(),
        ),
        imputed_features=(),
        flags=(),
    )


def _fixture() -> tuple[tuple[FusionClipRecord, ...], tuple[ReliabilityPrediction, ...]]:
    clips: list[FusionClipRecord] = []
    predictions: list[ReliabilityPrediction] = []
    for participant, reference in REFERENCES.items():
        for camera in CAMERAS:
            for direction in DIRECTIONS:
                clip_key = f"{participant}|{camera}|{direction}|1"
                cadences = (reference + 1.0, reference + 1.5, reference + 2.0)
                clips.append(
                    FusionClipRecord(
                        clip_key=clip_key,
                        participant_id=participant,
                        models=MODELS,
                        cadence_steps_min=cadences,
                        fused_cadence_steps_min=reference + 1.5,
                        predicted_error_steps_min=1.0,
                        ess=3.0,
                        flags=(),
                    )
                )
                predictions.extend(
                    _prediction(participant, clip_key, model, cadence, reference)
                    for model, cadence in zip(MODELS, cadences, strict=True)
                )
    return tuple(clips), tuple(predictions)


def _coverage_rows(clips: tuple[FusionClipRecord, ...], predictions: tuple) -> list[dict]:
    config = EvaluationConfig()
    units, _ = build_units(clips, predictions, config)
    report = stratify_units(units, config)
    rows = []
    for method in report.overall.methods:
        data = asdict(method)
        data["n_subjects"] = data.pop("n_participants")
        rows.append(data)
    return rows


def _write_artifact(
    directory: Path,
    name: str,
    payload: dict,
) -> tuple[Path, Path, dict]:
    path = directory / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = {
        "run_id": payload["run_id"],
        "git_commit": payload["git_commit"],
        "config_sha256": payload["config_sha256"],
        "uv_lock_sha256": payload["uv_lock_sha256"],
        "finished_at_utc": "2026-12-03T00:01:00+00:00",
        "outputs": [
            {
                "path": name,
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        ],
    }
    manifest_path = path.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return path, manifest_path, manifest


def _provenance(name: str) -> dict:
    return {
        "artifact_role": "canonical",
        "git_dirty": False,
        "run_id": f"20261203T000000000000Z-{name}",
        "git_commit": "a" * 40,
        "config_sha256": "b" * 64,
        "uv_lock_sha256": "c" * 64,
    }


def _fixture_artifacts(tmp_path: Path) -> tuple[Path, Path, Path, Path, Path, Path]:
    clips, predictions = _fixture()
    reliability = {
        **_provenance("reliability"),
        "design_complete": True,
        "predictions": [asdict(row) for row in predictions],
    }
    reliability_path, reliability_manifest, reliability_manifest_payload = _write_artifact(
        tmp_path, "reliability.json", reliability
    )
    fusion = {
        **_provenance("fusion"),
        "design": {"complete": True},
        "source_reliability": {
            "sha256": sha256_file(reliability_path),
            "run_id": reliability["run_id"],
        },
        "clips": [asdict(row) for row in clips],
    }
    fusion_path, fusion_manifest, _ = _write_artifact(tmp_path, "fusion.json", fusion)
    internal = {
        **_provenance("internal"),
        "design": {"complete": True},
        "source_reliability": {
            "sha256": sha256_file(reliability_path),
            "run_id": reliability["run_id"],
        },
        "source_fusion": {
            "sha256": sha256_file(fusion_path),
            "run_id": fusion["run_id"],
        },
        "complete_case_clip_keys": [row.clip_key for row in clips],
        "n_clips_all": len(clips),
        "coverage_100": _coverage_rows(clips, predictions),
    }
    internal_path, internal_manifest, _ = _write_artifact(tmp_path, "internal.json", internal)
    return (
        reliability_path,
        reliability_manifest,
        fusion_path,
        fusion_manifest,
        internal_path,
        internal_manifest,
    )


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


def _run(repo: Path, artifacts: tuple[Path, Path, Path, Path, Path, Path]) -> Path:
    out = repo / "results" / "camera_stratified.json"
    out.parent.mkdir()
    reliability, reliability_manifest, fusion, fusion_manifest, internal, internal_manifest = (
        artifacts
    )
    code = run_camera_stratified.main(
        [
            "--reliability-results",
            str(reliability),
            "--reliability-manifest",
            str(reliability_manifest),
            "--fusion-results",
            str(fusion),
            "--fusion-manifest",
            str(fusion_manifest),
            "--internal-results",
            str(internal),
            "--internal-manifest",
            str(internal_manifest),
            "--out",
            str(out),
            "--repo-root",
            str(repo),
            "--expected-participants",
            "2",
            "--expected-clips",
            "8",
            "--expected-clips-per-camera",
            "4",
            "--seed",
            "7",
        ]
    )
    assert code == 0
    return out


def test_clean_run_writes_a_canonical_artifact_with_parity_and_provenance(
    tmp_path: Path,
) -> None:
    repo = _clean_repo(tmp_path)
    artifacts = _fixture_artifacts(tmp_path)
    out = _run(repo, artifacts)

    payload = json.loads(out.read_text(encoding="utf-8"))
    manifest = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))

    assert payload["artifact_role"] == "canonical"
    assert payload["git_dirty"] is False
    assert payload["design"]["complete"] is True
    assert payload["design"]["cells_estimable"] is True
    assert payload["internal_parity"]["match"] is True
    assert payload["internal_parity"]["max_abs_mae_delta_steps_min"] == 0.0
    assert payload["scope"]["analysis_role"] == "secondary_descriptive"
    assert len(payload["strata"]) == 4
    assert payload["missing_cells"] == []
    assert payload["config_sha256"] == config_hash(payload["config"])
    assert payload["evaluation_config"]["bootstrap_seed"] == 7
    assert manifest["config"] == payload["config"]
    assert manifest["outputs"][0]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert manifest["finished_at_utc"] is not None


def test_dirty_tree_routes_the_default_output_to_failed(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    artifacts = _fixture_artifacts(tmp_path)
    (repo / "README.md").write_text("dirty\n", encoding="utf-8")
    _run(repo, artifacts)

    canonical = repo / "results" / "camera_stratified.json"
    failed = repo / "results" / "camera_stratified.failed.json"
    assert not canonical.exists()
    assert failed.exists()
    payload = json.loads(failed.read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["git_dirty"] is True
