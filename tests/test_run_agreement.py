from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from gait_analysis.manifest import config_hash, sha256_file
from gait_analysis.reliability import ReliabilityFeatures, ReliabilityPrediction

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "run_agreement",
    REPO_ROOT / "scripts" / "run_agreement.py",
)
assert _SPEC is not None and _SPEC.loader is not None
run_agreement = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_agreement)

MODELS = ("Alphapose", "Detectron", "OpenPose")
REFERENCES = {"P01": 100.0, "P02": 120.0}
CLIP_OFFSETS = {
    "P01|top|front|1": (0.0, 2.0, 4.0),
    "P01|top|front|2": (0.0, 5.0, 10.0),
    "P02|bottom|back|1": (0.0, 2.0, 4.0),
    "P02|bottom|back|2": (6.0, 7.0, 8.0),
}


def _prediction(
    participant: str,
    clip_key: str,
    model: str,
    cadence: float,
    reference: float,
) -> ReliabilityPrediction:
    clip_id = f"{clip_key.replace('|', '-')}-{model}.csv"
    error = abs(cadence - reference)
    return ReliabilityPrediction(
        clip_id=clip_id,
        clip_key=clip_key,
        participant_id=participant,
        model=model,
        cadence_steps_min=cadence,
        reference_cadence_steps_min=reference,
        abs_error_steps_min=error,
        target_log_error=math.log1p(error),
        sigma_hat_steps_min=1.0,
        features=ReliabilityFeatures(
            clip_id=clip_id,
            clip_key=clip_key,
            participant_id=participant,
            model=model,
            cadence_steps_min=cadence,
            cross_model_deviation_steps_min=0.0,
            ankle_confidence_mean=0.9,
            missing_rate=0.0,
            acf_peak=0.6,
            flags=(),
        ),
        imputed_features=(),
        flags=(),
    )


def _fusion_clip(
    clip_key: str,
    participant: str,
    cadences: tuple[float, ...],
    *,
    ess: float,
    flags: tuple[str, ...],
) -> dict:
    return {
        "clip_key": clip_key,
        "participant_id": participant,
        "models": list(MODELS[: len(cadences)]),
        "cadence_steps_min": list(cadences),
        "fused_cadence_steps_min": sorted(cadences)[len(cadences) // 2],
        "predicted_error_steps_min": 1.0,
        "ess": ess,
        "flags": list(flags),
    }


def _write_artifacts(
    tmp_path: Path,
    predictions: list[ReliabilityPrediction],
    fusion_clips: list[dict],
) -> tuple[Path, Path, Path, Path]:
    clip_keys = {row.clip_key for row in predictions}
    participants = {row.participant_id for row in predictions}
    reliability = {
        "run_id": "20261203T000000000000Z-agreement",
        "git_commit": "a" * 40,
        "git_dirty": False,
        "artifact_role": "canonical",
        "design_complete": True,
        "config_sha256": "b" * 64,
        "uv_lock_sha256": "c" * 64,
        "n_participants": len(participants),
        "n_clips": len(clip_keys),
        "n_predictions": len(predictions),
        "predictions": [asdict(row) for row in predictions],
    }
    reliability_path = tmp_path / "reliability.json"
    reliability_path.write_text(json.dumps(reliability), encoding="utf-8")
    reliability_manifest = {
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
    reliability_manifest_path = reliability_path.with_suffix(".manifest.json")
    reliability_manifest_path.write_text(json.dumps(reliability_manifest), encoding="utf-8")

    model_counts = sorted({len(clip["models"]) for clip in fusion_clips})
    fusion = {
        "run_id": "20261203T000100000000Z-fusion",
        "git_commit": "d" * 40,
        "git_dirty": False,
        "artifact_role": "canonical",
        "config_sha256": "e" * 64,
        "uv_lock_sha256": "c" * 64,
        "config": {"min_ess": 2.0},
        "design": {"complete": True},
        "source_reliability": {
            "sha256": sha256_file(reliability_path),
            "run_id": reliability["run_id"],
        },
        "n_clips": len(fusion_clips),
        "n_participants": len({clip["participant_id"] for clip in fusion_clips}),
        "n_models_per_clip": {
            str(count): sum(len(clip["models"]) == count for clip in fusion_clips)
            for count in model_counts
        },
        "clip_flag_counts": {
            "common_mode_risk": sum("common_mode_risk" in clip["flags"] for clip in fusion_clips)
        },
        "clips": fusion_clips,
    }
    fusion_path = tmp_path / "fusion.json"
    fusion_path.write_text(json.dumps(fusion), encoding="utf-8")
    fusion_manifest = {
        "run_id": fusion["run_id"],
        "git_commit": fusion["git_commit"],
        "config_sha256": fusion["config_sha256"],
        "uv_lock_sha256": fusion["uv_lock_sha256"],
        "finished_at_utc": "2026-12-03T00:02:00+00:00",
        "outputs": [
            {
                "path": "fusion.json",
                "sha256": sha256_file(fusion_path),
                "bytes": fusion_path.stat().st_size,
            }
        ],
    }
    fusion_manifest_path = fusion_path.with_suffix(".manifest.json")
    fusion_manifest_path.write_text(json.dumps(fusion_manifest), encoding="utf-8")
    return reliability_path, reliability_manifest_path, fusion_path, fusion_manifest_path


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    predictions: list[ReliabilityPrediction] = []
    fusion_clips: list[dict] = []
    for clip_key, offsets in CLIP_OFFSETS.items():
        participant = clip_key.split("|", 1)[0]
        reference = REFERENCES[participant]
        cadences = tuple(reference + offset for offset in offsets)
        flags = ("common_mode_risk",) if clip_key == "P01|top|front|1" else ()
        for model, cadence in zip(MODELS, cadences, strict=True):
            predictions.append(_prediction(participant, clip_key, model, cadence, reference))
        fusion_clips.append(_fusion_clip(clip_key, participant, cadences, ess=2.5, flags=flags))

    incomplete_key = "P01|top|front|3"
    incomplete_cadences = (100.0, 103.0)
    for model, cadence in zip(MODELS[:2], incomplete_cadences, strict=True):
        predictions.append(_prediction("P01", incomplete_key, model, cadence, 100.0))
    fusion_clips.append(
        _fusion_clip(
            incomplete_key,
            "P01",
            incomplete_cadences,
            ess=1.7,
            flags=("common_mode_risk", "single_model"),
        )
    )
    return _write_artifacts(tmp_path, predictions, fusion_clips)


def _degenerate_fixture(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Two participants with constant cadences; neither rank estimate is estimable."""

    predictions: list[ReliabilityPrediction] = []
    fusion_clips: list[dict] = []
    for participant, reference in REFERENCES.items():
        clip_key = f"{participant}|top|front|1"
        cadences = (reference, reference, reference)
        for model, cadence in zip(MODELS, cadences, strict=True):
            predictions.append(_prediction(participant, clip_key, model, cadence, reference))
        fusion_clips.append(_fusion_clip(clip_key, participant, cadences, ess=2.5, flags=()))
    return _write_artifacts(tmp_path, predictions, fusion_clips)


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
    fixture: tuple[Path, Path, Path, Path],
    extra_args: tuple[str, ...] = (),
) -> int:
    reliability, reliability_manifest, fusion, fusion_manifest = fixture
    out = repo / "results" / "agreement.json"
    out.parent.mkdir(exist_ok=True)
    return run_agreement.main(
        [
            "--reliability-results",
            str(reliability),
            "--reliability-manifest",
            str(reliability_manifest),
            "--fusion-results",
            str(fusion),
            "--fusion-manifest",
            str(fusion_manifest),
            "--out",
            str(out),
            "--repo-root",
            str(repo),
            "--expected-participants",
            "2",
            "--expected-clips",
            "4",
            "--seed",
            "7",
            *extra_args,
        ]
    )


def test_clean_run_writes_a_canonical_agreement_artifact(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)

    assert _run(repo, fixture) == 0

    out = repo / "results" / "agreement.json"
    payload = json.loads(out.read_text(encoding="utf-8"))
    manifest = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))

    assert payload["artifact_role"] == "canonical"
    assert payload["git_dirty"] is False
    assert payload["design"]["complete"] is True
    assert payload["design"]["observed_clips"] == 4
    assert payload["design"]["observed_participants"] == 2
    assert len(payload["rows"]) == 4
    assert payload["summary"]["n_clips"] == 4
    assert payload["summary"]["overall"]["estimate"] is not None
    assert payload["summary"]["overall"]["ci_low"] is not None
    assert payload["summary"]["overall"]["n_bootstrap_valid"] > 1
    assert payload["summary"]["within_subject"]["estimate"] is not None
    assert payload["summary"]["within_subject"]["ci_low"] is not None
    assert payload["common_mode"]["definition"]["error_threshold_steps_min"] == 5.0
    assert payload["common_mode"]["n_cases"] == 1
    assert payload["common_mode"]["failure_rate"] is None
    assert "1 observed" in payload["common_mode"]["failure_rate_reason"]
    assert payload["common_mode"]["detection_status"] == "not_validated"
    assert [case["clip_key"] for case in payload["common_mode"]["cases"]] == ["P02|bottom|back|2"]
    assert payload["heuristic_flags"]["n_flagged_total"] == 2
    assert payload["heuristic_flags"]["n_flagged_complete_case"] == 1
    assert payload["heuristic_flags"]["rule_based"] is True
    assert payload["heuristic_flags"]["validated_detector"] is False
    for row in payload["rows"]:
        assert "cadence_range_steps_min" in row
        assert "max_abs_error_steps_min" in row
    assert "warning" in payload["conclusion"]["supported"]
    assert "not proof" in payload["conclusion"]["supported"]
    assert "CI" in payload["conclusion"]["supported"]
    assert "1 observed" in payload["conclusion"]["common_mode_evidence"]
    assert payload["config_sha256"] == config_hash(payload["config"])
    assert manifest["config"] == payload["config"]
    assert manifest["outputs"][0]["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    assert manifest["finished_at_utc"] is not None


def test_dirty_tree_routes_the_default_output_to_failed(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)
    (repo / "README.md").write_text("dirty\n", encoding="utf-8")

    assert _run(repo, fixture) == 1

    canonical = repo / "results" / "agreement.json"
    failed = repo / "results" / "agreement.failed.json"
    assert not canonical.exists()
    payload = json.loads(failed.read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["git_dirty"] is True


def test_incomplete_design_is_never_canonical(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _degenerate_fixture(tmp_path)

    assert _run(repo, fixture, ("--expected-clips", "2")) == 1

    canonical = repo / "results" / "agreement.json"
    failed = repo / "results" / "agreement.failed.json"
    assert not canonical.exists()
    payload = json.loads(failed.read_text(encoding="utf-8"))
    assert payload["artifact_role"] == "failed_debug"
    assert payload["design"]["clips_complete"] is True
    assert payload["design"]["overall_estimable"] is False
    assert payload["design"]["within_subject_estimable"] is False
    assert payload["design"]["complete"] is False


def test_missing_fusion_artifact_is_a_parser_error(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)
    fixture[2].unlink()

    with pytest.raises(SystemExit):
        _run(repo, fixture)


def test_dirty_source_artifact_is_a_parser_error(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)
    reliability_path, reliability_manifest_path = fixture[0], fixture[1]
    payload = json.loads(reliability_path.read_text(encoding="utf-8"))
    payload["git_dirty"] = True
    reliability_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = json.loads(reliability_manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"][0]["sha256"] = sha256_file(reliability_path)
    reliability_manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit):
        _run(repo, fixture)


def test_fusion_source_reliability_mismatch_is_a_parser_error(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)
    fusion_path, fusion_manifest_path = fixture[2], fixture[3]
    payload = json.loads(fusion_path.read_text(encoding="utf-8"))
    payload["source_reliability"]["sha256"] = "0" * 64
    fusion_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = json.loads(fusion_manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"][0]["sha256"] = sha256_file(fusion_path)
    fusion_manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit):
        _run(repo, fixture)


def _mutate_fusion(fixture: tuple[Path, Path, Path, Path], mutate) -> None:
    fusion_path, fusion_manifest_path = fixture[2], fixture[3]
    payload = json.loads(fusion_path.read_text(encoding="utf-8"))
    mutate(payload)
    fusion_path.write_text(json.dumps(payload), encoding="utf-8")
    manifest = json.loads(fusion_manifest_path.read_text(encoding="utf-8"))
    manifest["outputs"][0]["sha256"] = sha256_file(fusion_path)
    fusion_manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def test_missing_fusion_counts_block_is_a_parser_error(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)
    _mutate_fusion(fixture, lambda payload: payload.pop("n_models_per_clip"))

    with pytest.raises(SystemExit):
        _run(repo, fixture)


def test_complete_clip_count_mismatch_is_a_parser_error(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)
    _mutate_fusion(fixture, lambda payload: payload["n_models_per_clip"].update({"3": 3}))

    with pytest.raises(SystemExit):
        _run(repo, fixture)


def test_missing_participant_count_is_a_parser_error(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)
    _mutate_fusion(fixture, lambda payload: payload.pop("n_participants"))

    with pytest.raises(SystemExit):
        _run(repo, fixture)


def test_fusion_min_ess_mismatch_is_a_parser_error(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)
    _mutate_fusion(fixture, lambda payload: payload["config"].update({"min_ess": 3.0}))

    with pytest.raises(SystemExit):
        _run(repo, fixture)


def test_heuristic_flag_count_mismatch_is_a_parser_error(tmp_path: Path) -> None:
    repo = _clean_repo(tmp_path)
    fixture = _fixture(tmp_path)
    _mutate_fusion(
        fixture, lambda payload: payload["clip_flag_counts"].update({"common_mode_risk": 3})
    )

    with pytest.raises(SystemExit):
        _run(repo, fixture)
