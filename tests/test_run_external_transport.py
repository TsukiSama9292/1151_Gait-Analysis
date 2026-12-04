from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

from gait_analysis.manifest import config_hash

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "run_external_transport",
    REPO_ROOT / "scripts" / "run_external_transport.py",
)
assert _SPEC is not None and _SPEC.loader is not None
run_external_transport = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_external_transport)

ADAPTER = "tests/external_fixtures.py:SYNTHETIC_ADAPTER"
ALL_WRONG_ADAPTER = "tests/external_fixtures.py:ALL_WRONG_ADAPTER"
SINGLE_MODEL_ADAPTER = "tests/external_fixtures.py:SINGLE_MODEL_ADAPTER"
SOURCE_VIDEO_ADAPTER = "tests/external_fixtures.py:SOURCE_VIDEO_ADAPTER"
MIXED_MODEL_ADAPTER = "tests/external_fixtures.py:MIXED_MODEL_ADAPTER"
REAL_SHAPED_ADAPTER = "tests/external_fixtures.py:REAL_SHAPED_ADAPTER"
REAL_SINGLE_MODEL_ADAPTER = "tests/external_fixtures.py:REAL_SINGLE_MODEL_ADAPTER"
REAL_ACF_FALLBACK_ADAPTER = "tests/external_fixtures.py:REAL_ACF_FALLBACK_ADAPTER"
FAILING_LOAD_ADAPTER = "tests/external_fixtures.py:FAILING_LOAD_ADAPTER"


def _run(tmp_path: Path, adapter: str) -> tuple[dict, dict]:
    out = tmp_path / "external.json"
    assert (
        run_external_transport.main(
            [
                "--adapter",
                adapter,
                "--out",
                str(out),
                "--seed",
                "7",
            ]
        )
        == 0
    )
    return _read(out)


def _clean_git_repo(tmp_path: Path) -> Path:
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


def _read(path: Path) -> tuple[dict, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    return payload, manifest


def test_synthetic_fixture_writes_a_complete_canonical_shaped_artefact(
    tmp_path: Path,
) -> None:
    payload, manifest = _run(tmp_path, ADAPTER)

    assert payload["artifact_role"] == "synthetic_fixture"
    assert payload["status"] == "tested"
    assert payload["reason"] is None
    assert payload["dataset"]["synthetic"] is True
    assert payload["dataset"]["contract_version"] == "1.0"
    assert payload["design"]["complete"] is True
    assert payload["design"]["observed_participants"] == 10
    assert payload["design"]["observed_clips"] == 20
    assert payload["acf_fallback"] is False
    assert payload["design"]["acf_fallback"] is False
    assert payload["n_models"] == 3
    assert len(payload["folds"]) == 10
    assert len(payload["clips"]) == 20
    assert all(clip["view"] == "sagittal" for clip in payload["clips"])
    assert payload["accuracy"]["participant_mae_steps_min"] == 1.5
    assert payload["accuracy"]["participant_mae_ci_low_steps_min"] == 1.5
    assert payload["accuracy"]["participant_mae_ci_high_steps_min"] == 1.5
    assert payload["accuracy"]["worst_participant_mae_steps_min"] == 1.5
    assert payload["coverage_80"]["n_clips"] == 20
    assert payload["false_confidence"]["denominator_clips"] == 0
    assert payload["calibration"]["n_predictions"] == 60
    assert payload["t1"]["status"] == "supported"
    assert payload["t1"]["spearman_rho"] == 1.0
    assert payload["t2"]["status"] == "reached"
    assert payload["t2"]["target_retained"] == 16
    assert payload["overall_external_status"] == "test_supported"
    assert any("synthetic" in claim for claim in payload["claim_scope"]["supported"])
    assert any("hand-calculated" in claim for claim in payload["claim_scope"]["supported"])
    assert payload["validation_warnings"] == []
    assert payload["dataset"]["missing_data"]["n_excluded_incomplete"] == 0
    assert payload["folds"][0]["common_mode_thresholds"]["n_training_clips"] == 18
    assert all(
        clip["sigma_hat_steps_min"] and sum(clip["weights"]) == pytest.approx(1.0)
        for clip in payload["clips"]
    )
    assert payload["participants"][0]["estimated_cadence_steps_min"] == 101.5
    assert payload["participants"][0]["reference_cadence_steps_min"] == 100.0

    assert manifest["run_id"] == payload["run_id"]
    assert manifest["git_commit"] == payload["git_commit"]
    assert manifest["config_sha256"] == payload["config_sha256"]
    assert manifest["uv_lock_sha256"] == payload["uv_lock_sha256"]
    assert manifest["config"] == payload["config"]
    assert config_hash(payload["config"]) == payload["config_sha256"]
    assert manifest["finished_at_utc"] is not None
    assert manifest["seed"] == 7
    assert manifest["notes"]["stage"] == "external_transport"
    assert manifest["notes"]["dataset"] == "SYNTHETIC_EXTERNAL"
    assert manifest["notes"]["synthetic"] is True
    assert len(manifest["notes"]["fold_participants"]) == 10
    assert manifest["config"]["external_transport"]["bootstrap_seed"] == 7
    assert manifest["config"]["design"]["observed_clips"] == 20
    assert any(row["path"].endswith("tests/external_fixtures.py") for row in manifest["inputs"])
    assert manifest["outputs"]
    assert (
        manifest["outputs"][0]["sha256"]
        == hashlib.sha256((tmp_path / "external.json").read_bytes()).hexdigest()
    )


def test_synthetic_claims_require_a_hand_calculated_fixture(tmp_path: Path) -> None:
    payload, _ = _run(tmp_path, ALL_WRONG_ADAPTER)

    supported = payload["claim_scope"]["supported"]
    assert any("end to end" in claim for claim in supported)
    assert not any("hand-calculated" in claim for claim in supported)


def test_single_model_adapter_writes_a_not_testable_artefact(tmp_path: Path) -> None:
    payload, manifest = _run(tmp_path, SINGLE_MODEL_ADAPTER)

    assert payload["artifact_role"] == "not_testable"
    assert payload["status"] == "not_testable"
    assert payload["reason"] == "insufficient_models"
    assert payload["design"]["complete"] is False
    assert payload["models"] == ["A"]
    assert payload["n_models"] == 1
    assert payload["folds"] == []
    assert payload["clips"] == []
    assert payload["participants"] == []
    assert payload["accuracy"] is None
    assert payload["coverage_80"] is None
    assert payload["false_confidence"] is None
    assert payload["calibration"] is None
    assert payload["t1"] is None
    assert payload["t2"] is None
    assert payload["overall_external_status"] == "not_testable"
    assert any("single-model" in claim for claim in payload["claim_scope"]["unsupported"])

    assert manifest["finished_at_utc"] is not None
    assert manifest["outputs"]
    assert manifest["notes"]["stage"] == "external_transport"


def test_source_video_without_a_runner_is_not_testable(tmp_path: Path) -> None:
    payload, _ = _run(tmp_path, SOURCE_VIDEO_ADAPTER)

    assert payload["status"] == "not_testable"
    assert payload["reason"] == "pose_extraction_unavailable"
    assert payload["accuracy"] is None
    assert payload["t1"] is None


def test_mixed_model_adapter_fails_closed_with_excluded_clips(tmp_path: Path) -> None:
    payload, _ = _run(tmp_path, MIXED_MODEL_ADAPTER)

    assert payload["artifact_role"] == "not_testable"
    assert payload["status"] == "not_testable"
    assert payload["reason"] == "insufficient_models"
    assert payload["n_excluded_incomplete"] == 1
    assert payload["excluded_clip_keys"] == ["P01|hard|2"]
    assert payload["design"]["n_excluded_incomplete"] == 1
    assert payload["design"]["complete"] is False
    assert payload["folds"] == []
    assert payload["accuracy"] is None
    assert payload["t1"] is None


def test_clean_design_complete_real_run_is_canonical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _clean_git_repo(tmp_path)
    default_out = repo / "results" / "external_transport.json"
    monkeypatch.setattr(run_external_transport, "DEFAULT_REAL_OUT", default_out)

    assert (
        run_external_transport.main(
            [
                "--adapter",
                REAL_SHAPED_ADAPTER,
                "--repo-root",
                str(repo),
                "--expected-participants",
                "10",
                "--expected-clips",
                "20",
                "--seed",
                "7",
            ]
        )
        == 0
    )

    payload, manifest = _read(default_out)
    assert payload["git_dirty"] is False
    assert payload["artifact_role"] == "canonical"
    assert payload["design"]["complete"] is True
    assert payload["design"]["participants_complete"] is True
    assert payload["design"]["clips_complete"] is True
    assert payload["status"] == "tested"
    assert manifest["git_dirty"] is False
    assert manifest["notes"]["dataset"] == "REAL_SHAPED_FIXTURE"
    assert not (repo / "results" / "external_transport.failed.json").exists()


def test_clean_real_acf_fallback_run_is_not_canonical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _clean_git_repo(tmp_path)
    default_out = repo / "results" / "external_transport.json"
    monkeypatch.setattr(run_external_transport, "DEFAULT_REAL_OUT", default_out)

    assert (
        run_external_transport.main(
            [
                "--adapter",
                REAL_ACF_FALLBACK_ADAPTER,
                "--repo-root",
                str(repo),
                "--expected-participants",
                "10",
                "--expected-clips",
                "20",
                "--seed",
                "7",
            ]
        )
        == 0
    )

    failed = repo / "results" / "external_transport.failed.json"
    payload, manifest = _read(failed)
    assert not default_out.exists()
    assert payload["git_dirty"] is False
    assert payload["artifact_role"] == "failed_debug"
    assert payload["acf_fallback"] is True
    assert payload["design"]["acf_fallback"] is True
    assert manifest["notes"]["acf_fallback"] is True
    assert all(clip["acf_fallback_models"] for clip in payload["clips"])
    assert any("frozen ACF" in claim for claim in payload["claim_scope"]["unsupported"])


def test_dirty_real_run_routes_the_default_output_to_failed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _clean_git_repo(tmp_path)
    (repo / "notes.txt").write_text("uncommitted\n", encoding="utf-8")
    default_out = repo / "results" / "external_transport.json"
    monkeypatch.setattr(run_external_transport, "DEFAULT_REAL_OUT", default_out)

    assert (
        run_external_transport.main(
            [
                "--adapter",
                REAL_SHAPED_ADAPTER,
                "--repo-root",
                str(repo),
                "--expected-participants",
                "10",
                "--expected-clips",
                "20",
                "--seed",
                "7",
            ]
        )
        == 0
    )

    failed = repo / "results" / "external_transport.failed.json"
    payload, manifest = _read(failed)
    assert not default_out.exists()
    assert payload["git_dirty"] is True
    assert payload["artifact_role"] == "failed_debug"
    assert payload["design"]["complete"] is True
    assert payload["status"] == "tested"
    assert manifest["git_dirty"] is True


def test_real_dataset_needs_explicit_expected_counts_for_canonical_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _clean_git_repo(tmp_path)
    default_out = repo / "results" / "external_transport.json"
    monkeypatch.setattr(run_external_transport, "DEFAULT_REAL_OUT", default_out)

    assert (
        run_external_transport.main(
            [
                "--adapter",
                REAL_SHAPED_ADAPTER,
                "--repo-root",
                str(repo),
                "--seed",
                "7",
            ]
        )
        == 0
    )

    failed = repo / "results" / "external_transport.failed.json"
    payload, _ = _read(failed)
    assert not default_out.exists()
    assert payload["git_dirty"] is False
    assert payload["artifact_role"] == "failed_debug"
    assert payload["design"]["complete"] is False
    assert payload["design"]["participants_complete"] is False
    assert payload["design"]["clips_complete"] is False


def test_real_not_testable_default_output_does_not_overwrite_canonical(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _clean_git_repo(tmp_path)
    default_out = repo / "results" / "external_transport.json"
    monkeypatch.setattr(run_external_transport, "DEFAULT_REAL_OUT", default_out)

    assert (
        run_external_transport.main(
            [
                "--adapter",
                REAL_SINGLE_MODEL_ADAPTER,
                "--repo-root",
                str(repo),
                "--expected-participants",
                "10",
                "--expected-clips",
                "20",
                "--seed",
                "7",
            ]
        )
        == 0
    )

    failed = repo / "results" / "external_transport.failed.json"
    payload, _ = _read(failed)
    assert not default_out.exists()
    assert payload["artifact_role"] == "not_testable"
    assert payload["status"] == "not_testable"
    assert payload["reason"] == "insufficient_models"
    assert payload["design"]["complete"] is False


def test_cli_reports_a_stage_error_without_writing_an_artefact(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        run_external_transport.main(
            [
                "--adapter",
                FAILING_LOAD_ADAPTER,
                "--out",
                str(tmp_path / "external.json"),
                "--seed",
                "7",
            ]
        )

    assert not (tmp_path / "external.json").exists()
