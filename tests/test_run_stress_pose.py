from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gait_analysis.evaluation import SubjectError
from gait_analysis.stress import MethodStressMetrics

REPO_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "run_stress_pose",
    REPO_ROOT / "scripts" / "run_stress_pose.py",
)
assert _SPEC is not None and _SPEC.loader is not None
run_stress_pose = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_stress_pose)

METHOD_MAES = {
    "B1": 2.0,
    "B2": 9.0,
    "B3": 1.0,
    "B4": 4.0,
    "B5": 1.5,
    "B6": 5.0,
    "P2": 1.2,
    "Oracle": 0.9,
}
METHOD_LABELS = {
    "B1": "AlphaPose",
    "B2": "Detectron",
    "B3": "OpenPose",
    "B4": "median of three",
    "B5": "confidence best",
    "B6": "plain mean",
    "P2": "proposed fusion",
    "Oracle": "oracle upper bound",
}
EXPECTED_RANKING = ("B3", "P2", "B5", "B1", "B4", "B6", "B2")
PARTICIPANTS = tuple(f"OAW{index:02d}" for index in range(1, 12))
CLIP_KEYS = tuple(f"{PARTICIPANTS[index // 8]}|top|front|{index % 8 + 1}" for index in range(88))
REFERENCE_CADENCE = {participant: 108.0 + index for index, participant in enumerate(PARTICIPANTS)}
ERROR_WEIGHTS = np.asarray(
    [0.5, 0.7, 0.8, 0.9, 1.0, 1.0, 1.1, 1.2, 1.3, 1.4, 1.1],
    dtype=float,
)


def method_fixture(method: str, mae: float, n_clips: int = 88) -> dict:
    raw = ERROR_WEIGHTS * mae
    errors = raw * (mae / raw.mean())
    references = np.asarray(
        [REFERENCE_CADENCE[participant] for participant in PARTICIPANTS],
        dtype=float,
    )
    estimates = references + errors
    differences = estimates - references
    bias = float(differences.mean())
    sd = float(differences.std(ddof=1))
    pearson = (
        float(np.corrcoef(estimates, references)[0, 1])
        if not np.all(estimates == estimates[0])
        else None
    )
    subject_errors = [
        {
            "participant_id": participant,
            "n_clips": n_clips // len(PARTICIPANTS),
            "estimated_cadence_steps_min": float(estimate),
            "reference_cadence_steps_min": float(reference),
            "abs_error_steps_min": float(error),
        }
        for participant, estimate, reference, error in zip(
            PARTICIPANTS, estimates, references, errors, strict=True
        )
    ]
    return {
        "method": method,
        "label": METHOD_LABELS[method],
        "description": f"{method} fixture",
        "n_subjects": len(PARTICIPANTS),
        "n_clips": n_clips,
        "mae_steps_min": float(np.mean(errors)),
        "pearson_r": pearson,
        "bland_altman_bias_steps_min": bias,
        "bland_altman_loa_low_steps_min": bias - 1.96 * sd,
        "bland_altman_loa_high_steps_min": bias + 1.96 * sd,
        "worst_subject_mae_steps_min": float(errors.max()),
        "subject_errors": subject_errors,
    }


def method_rows(maes: dict[str, float] | None = None, *, n_clips: int = 88) -> dict[str, dict]:
    values = METHOD_MAES if maes is None else maes
    return {method: method_fixture(method, value, n_clips) for method, value in values.items()}


def make_source(tmp_path: Path):
    path = tmp_path / "stress_pose.json"
    path.write_bytes(b'{"run_id": "source"}\n')
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    payload = {
        "artifact_role": "canonical",
        "git_dirty": False,
        "run_id": "20261118T000000000000Z-abcdef12-345678",
        "git_commit": "a" * 40,
        "config_sha256": "b" * 64,
        "uv_lock_sha256": "c" * 64,
    }
    manifest = {
        "run_id": payload["run_id"],
        "git_commit": payload["git_commit"],
        "config_sha256": payload["config_sha256"],
        "uv_lock_sha256": payload["uv_lock_sha256"],
        "finished_at_utc": "2026-11-18T00:01:00+00:00",
        "outputs": [
            {
                "path": "results/stress_pose.json",
                "sha256": digest,
                "bytes": path.stat().st_size,
            }
        ],
    }
    return path, payload, manifest


def validate(path: Path, payload: dict, manifest: dict, *, design_complete: bool = True) -> None:
    run_stress_pose.validate_source_artefact(
        argparse.ArgumentParser(),
        payload,
        manifest,
        path,
        label="stress",
        design_complete=design_complete,
    )


def make_summary(
    maes: dict[str, float] | None = None,
    *,
    n_clips: int = 88,
    ranking: tuple[str, ...] = EXPECTED_RANKING,
) -> SimpleNamespace:
    rows = method_rows(maes, n_clips=n_clips)
    methods = tuple(
        MethodStressMetrics(
            method=row["method"],
            label=row["label"],
            description=row["description"],
            n_subjects=row["n_subjects"],
            n_clips=row["n_clips"],
            mae_steps_min=row["mae_steps_min"],
            pearson_r=row["pearson_r"],
            bland_altman_bias_steps_min=row["bland_altman_bias_steps_min"],
            bland_altman_loa_low_steps_min=row["bland_altman_loa_low_steps_min"],
            bland_altman_loa_high_steps_min=row["bland_altman_loa_high_steps_min"],
            worst_subject_mae_steps_min=row["worst_subject_mae_steps_min"],
            rank=None,
            subject_errors=tuple(
                SubjectError(
                    participant_id=subject["participant_id"],
                    n_clips=subject["n_clips"],
                    estimated_cadence_steps_min=subject["estimated_cadence_steps_min"],
                    reference_cadence_steps_min=subject["reference_cadence_steps_min"],
                    abs_error_steps_min=subject["abs_error_steps_min"],
                )
                for subject in row["subject_errors"]
            ),
        )
        for row in rows.values()
    )
    return SimpleNamespace(
        methods=methods,
        n_complete_case_clips=n_clips,
        n_complete_case_subjects=len(PARTICIPANTS),
        complete_case_clip_keys=CLIP_KEYS,
        complete_case_participants=PARTICIPANTS,
        ranking=ranking,
    )


def make_internal_payload(
    maes: dict[str, float] | None = None,
    *,
    n_clips: int = 88,
) -> dict:
    rows = method_rows(maes, n_clips=n_clips)
    return {
        "coverage_100": list(rows.values()),
        "n_complete_case_clips": n_clips,
        "n_complete_case_subjects": len(PARTICIPANTS),
        "complete_case_clip_keys": list(CLIP_KEYS),
        "complete_case_participants": list(PARTICIPANTS),
    }


def test_validate_source_artefact_accepts_a_recorded_hash(tmp_path: Path) -> None:
    path, payload, manifest = make_source(tmp_path)

    validate(path, payload, manifest)


def test_validate_source_artefact_rejects_an_unrecorded_hash(tmp_path: Path) -> None:
    path, payload, manifest = make_source(tmp_path)
    manifest["outputs"][0]["sha256"] = "0" * 64

    with pytest.raises(SystemExit):
        validate(path, payload, manifest)


def test_validate_source_artefact_requires_a_finished_source_run(tmp_path: Path) -> None:
    path, payload, manifest = make_source(tmp_path)
    manifest["finished_at_utc"] = None

    with pytest.raises(SystemExit):
        validate(path, payload, manifest)


def test_validate_source_artefact_rejects_a_dirty_source_run(tmp_path: Path) -> None:
    path, payload, manifest = make_source(tmp_path)
    payload["git_dirty"] = True

    with pytest.raises(SystemExit):
        validate(path, payload, manifest)


def test_validate_source_artefact_rejects_an_incomplete_design(tmp_path: Path) -> None:
    path, payload, manifest = make_source(tmp_path)

    with pytest.raises(SystemExit):
        validate(path, payload, manifest, design_complete=False)


def test_clean_parity_matches_the_internal_artifact() -> None:
    parity = run_stress_pose.compare_clean_to_internal(
        make_summary(),
        make_internal_payload(),
        tolerance=1e-9,
    )

    assert parity["match"] is True
    assert parity["all_methods_match"] is True
    assert parity["all_method_fields_match"] is True
    assert parity["all_method_subject_errors_match"] is True
    assert parity["complete_case"]["match"] is True
    assert parity["ranking"]["match"] is True
    assert parity["max_abs_mae_delta_steps_min"] == pytest.approx(0.0)


def test_clean_parity_detects_a_mae_change() -> None:
    summary = make_summary()
    changed = replace(summary.methods[0], mae_steps_min=summary.methods[0].mae_steps_min + 1e-6)
    summary.methods = (changed, *summary.methods[1:])
    parity = run_stress_pose.compare_clean_to_internal(
        summary,
        make_internal_payload(),
        tolerance=1e-9,
    )

    assert parity["match"] is False
    assert parity["all_method_fields_match"] is False
    assert parity["max_abs_mae_delta_steps_min"] == pytest.approx(1e-6)


def test_clean_parity_detects_a_pearson_change() -> None:
    summary = make_summary()
    first = summary.methods[0]
    summary.methods = (
        replace(first, pearson_r=float(first.pearson_r) + 1e-3),
        *summary.methods[1:],
    )
    parity = run_stress_pose.compare_clean_to_internal(
        summary,
        make_internal_payload(),
        tolerance=1e-9,
    )

    assert parity["match"] is False
    row = next(row for row in parity["methods"] if row["method"] == first.method)
    assert row["field_matches"]["pearson_r"] is False


def test_clean_parity_detects_a_worst_subject_change() -> None:
    summary = make_summary()
    first = summary.methods[0]
    summary.methods = (
        replace(first, worst_subject_mae_steps_min=first.worst_subject_mae_steps_min + 1e-6),
        *summary.methods[1:],
    )
    parity = run_stress_pose.compare_clean_to_internal(
        summary,
        make_internal_payload(),
        tolerance=1e-9,
    )

    row = next(row for row in parity["methods"] if row["method"] == first.method)
    assert row["field_matches"]["worst_subject_mae_steps_min"] is False


def test_clean_parity_detects_a_bland_altman_change() -> None:
    summary = make_summary()
    first = summary.methods[0]
    summary.methods = (
        replace(
            first,
            bland_altman_loa_high_steps_min=first.bland_altman_loa_high_steps_min + 1e-6,
        ),
        *summary.methods[1:],
    )
    parity = run_stress_pose.compare_clean_to_internal(
        summary,
        make_internal_payload(),
        tolerance=1e-9,
    )

    row = next(row for row in parity["methods"] if row["method"] == first.method)
    assert row["field_matches"]["bland_altman_loa_high_steps_min"] is False


def test_clean_parity_detects_a_subject_identity_change() -> None:
    summary = make_summary()
    first = summary.methods[0]
    summary.methods = (
        replace(first, subject_errors=first.subject_errors[:-1]),
        *summary.methods[1:],
    )
    parity = run_stress_pose.compare_clean_to_internal(
        summary,
        make_internal_payload(),
        tolerance=1e-9,
    )

    row = next(row for row in parity["methods"] if row["method"] == first.method)
    assert row["subject_errors"]["identities_match"] is False
    assert row["subject_errors"]["n_mismatches"] == 1


def test_clean_parity_detects_a_subject_value_change() -> None:
    summary = make_summary()
    first = summary.methods[0]
    subject = first.subject_errors[0]
    changed_subject = replace(
        subject,
        estimated_cadence_steps_min=subject.estimated_cadence_steps_min + 1e-6,
    )
    summary.methods = (
        replace(first, subject_errors=(changed_subject, *first.subject_errors[1:])),
        *summary.methods[1:],
    )
    parity = run_stress_pose.compare_clean_to_internal(
        summary,
        make_internal_payload(),
        tolerance=1e-9,
    )

    row = next(row for row in parity["methods"] if row["method"] == first.method)
    assert row["subject_errors"]["match"] is False
    assert row["subject_errors"]["mismatches"][0]["fields"] == ["estimated_cadence_steps_min"]


def test_clean_parity_detects_a_complete_case_key_change() -> None:
    summary = make_summary()
    summary.complete_case_clip_keys = ("unexpected|top|front|1", *CLIP_KEYS[1:])
    parity = run_stress_pose.compare_clean_to_internal(
        summary,
        make_internal_payload(),
        tolerance=1e-9,
    )

    assert parity["match"] is False
    assert parity["complete_case"]["clip_keys_match"] is False


def test_clean_parity_detects_a_participant_change() -> None:
    summary = make_summary()
    summary.complete_case_participants = ("OAW99", *PARTICIPANTS[1:])
    parity = run_stress_pose.compare_clean_to_internal(
        summary,
        make_internal_payload(),
        tolerance=1e-9,
    )

    assert parity["complete_case"]["participant_ids_match"] is False


def test_clean_parity_detects_a_ranking_change() -> None:
    parity = run_stress_pose.compare_clean_to_internal(
        make_summary(ranking=("P2", "B3", "B5", "B1", "B4", "B6", "B2")),
        make_internal_payload(),
        tolerance=1e-9,
    )

    assert parity["match"] is False
    assert parity["ranking"]["match"] is False
    assert parity["ranking"]["expected"] == list(EXPECTED_RANKING)


def test_resolve_output_target_never_writes_the_canonical_path_on_failure() -> None:
    canonical = Path("results/stress_pose.json")

    assert run_stress_pose.resolve_output_target(canonical, canonical=True) == canonical
    failed = run_stress_pose.resolve_output_target(canonical, canonical=False)
    assert failed == Path("results/stress_pose.failed.json")
    assert failed != canonical


def test_internal_reliability_link_accepts_matching_provenance() -> None:
    internal = make_internal_payload()
    internal["source_reliability"] = {
        "sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "run_id": "run-1",
        "artifact_role": "canonical",
        "git_dirty": False,
    }
    run_stress_pose.validate_internal_reliability_link(
        argparse.ArgumentParser(),
        internal,
        {"run_id": "run-1"},
        reliability_sha256="a" * 64,
        reliability_manifest_sha256="b" * 64,
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sha256", "c" * 64),
        ("manifest_sha256", "c" * 64),
        ("run_id", "run-2"),
        ("artifact_role", "failed_debug"),
        ("git_dirty", True),
    ],
)
def test_internal_reliability_link_rejects_mismatched_provenance(
    field: str,
    value: str | bool,
) -> None:
    internal = make_internal_payload()
    link = {
        "sha256": "a" * 64,
        "manifest_sha256": "b" * 64,
        "run_id": "run-1",
        "artifact_role": "canonical",
        "git_dirty": False,
    }
    link[field] = value
    internal["source_reliability"] = link

    with pytest.raises(SystemExit):
        run_stress_pose.validate_internal_reliability_link(
            argparse.ArgumentParser(),
            internal,
            {"run_id": "run-1"},
            reliability_sha256="a" * 64,
            reliability_manifest_sha256="b" * 64,
        )


def test_method_fixture_has_a_finite_bland_altman_interval() -> None:
    row = method_fixture("P2", 1.2)

    assert math.isfinite(row["bland_altman_bias_steps_min"])
    assert row["bland_altman_loa_low_steps_min"] < row["bland_altman_loa_high_steps_min"]
