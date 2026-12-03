"""Artefact payload and claim-scope assembly for external transport runs.

The typed evaluator lives in :mod:`gait_analysis.external`; this module owns the
serialisable report blocks and the supported/unsupported claim text so the CLI
stays a thin entry point.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .external import ExternalDataset, ExternalTransportReport
from .manifest import RunManifest

SUPPORTED_CLAIMS = (
    "the frozen scheme (reliability ranking, P2 fusion, ESS abstention, and "
    "common-mode flags) was applied to held-out participants without tuning",
    "participant-level accuracy, coverage, false-confidence, calibration, and "
    "T1/T2 are reported with their pre-registered statuses",
    "the adapter contract was met, or the run was rejected with a named reason",
)
UNSUPPORTED_CLAIMS = (
    "clinical validation, diagnosis, fall prediction, or treatment effect",
    "external validity beyond the tested population, reference system, camera "
    "setup, and recording protocol",
    "a claim that the scheme is deployable when T1 or T2 is not supported",
)
SYNTHETIC_CLAIMS = ("the harness executes the full scheme end to end on a synthetic dataset",)
HAND_CALCULATED_SYNTHETIC_CLAIM = (
    "the synthetic fixture reproduces the hand-calculated fused cadence and T1/T2 values"
)


def dataset_block(
    dataset: ExternalDataset,
    report: ExternalTransportReport,
    reference: str,
) -> dict[str, Any]:
    """Describe the dataset, its units, and its missing-data coverage."""

    views = sorted({clip.view for clip in dataset.clips})
    frame_rates = sorted({clip.fps for clip in dataset.clips})
    return {
        "id": dataset.dataset_id,
        "reference_system": dataset.reference_system,
        "adapter": dataset.adapter_name or reference,
        "contract_version": dataset.contract_version,
        "synthetic": dataset.is_synthetic,
        "views": views,
        "frame_rates_hz": frame_rates,
        "reference_cadence": "per-clip reference cadence supplied by the adapter",
        "calibration_status": "not_applicable",
        "calibration_note": (
            "cadence is a temporal measure; the contract does not require "
            "pixel-to-metre calibration and no metric stride length is reported"
        ),
        "missing_data": {
            "n_clips": report.n_clips,
            "n_participants": report.n_participants,
            "n_models": report.n_models,
            "models": list(report.models),
            "n_excluded_incomplete": report.n_excluded_incomplete,
        },
    }


def claim_scope(
    report: ExternalTransportReport,
    dataset: ExternalDataset,
) -> dict[str, list[str]]:
    """Name what a run can and cannot support."""

    if report.status == "not_testable":
        return {
            "supported": [
                "the adapter contract was evaluated and the dataset was rejected "
                "before any fusion or transport number was produced"
            ],
            "unsupported": [
                "accuracy, coverage, false-confidence, calibration, T1, or T2 "
                "for a dataset that does not meet the minimum contract",
                "single-model portability presented as a test of the full scheme",
            ],
        }
    supported = list(SUPPORTED_CLAIMS)
    unsupported = list(UNSUPPORTED_CLAIMS)
    acf_fallback = any(row.acf_fallback_models for row in report.clips)
    if acf_fallback:
        supported = [claim for claim in supported if "frozen scheme" not in claim]
        supported.append(
            "the harness executed the scheme with the documented raw-signal ACF fallback"
        )
        unsupported.insert(
            0,
            "a claim that the frozen ACF reliability feature was used: this run "
            "computed an approximate fallback from raw ankle coordinates",
        )
    views = sorted({clip.view for clip in dataset.clips})
    if len(views) > 1:
        unsupported.append(
            "view-specific accuracy: this run pools "
            + ", ".join(views)
            + " clips into one participant-level result"
        )
    if dataset.is_synthetic:
        supported = [*SYNTHETIC_CLAIMS, *supported]
        if dataset.metadata.get("hand_calculated") is True:
            supported.insert(1, HAND_CALCULATED_SYNTHETIC_CLAIM)
        unsupported = [
            "real-world external validity from a synthetic fixture",
            *unsupported,
        ]
    return {"supported": supported, "unsupported": unsupported}


def external_payload(
    *,
    report: ExternalTransportReport,
    dataset: ExternalDataset,
    adapter_reference: str,
    manifest: RunManifest,
    design_complete: bool,
    design: dict[str, Any],
    validation_warnings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the JSON artefact for one external transport run."""

    return {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": manifest.config,
        "config_sha256": manifest.config_sha256,
        "dataset": dataset_block(dataset, report, adapter_reference),
        "design": {**design, "complete": design_complete},
        "validation_warnings": validation_warnings,
        "status": report.status,
        "reason": report.reason,
        "models": list(report.models),
        "n_models": report.n_models,
        "n_clips": report.n_clips,
        "n_participants": report.n_participants,
        "n_excluded_incomplete": report.n_excluded_incomplete,
        "excluded_clip_keys": list(report.excluded_clip_keys),
        "acf_fallback": any(row.acf_fallback_models for row in report.clips),
        "folds": [asdict(row) for row in report.folds],
        "clips": [asdict(row) for row in report.clips],
        "participants": [asdict(row) for row in report.participants],
        "accuracy": asdict(report.accuracy) if report.accuracy is not None else None,
        "coverage_80": asdict(report.coverage) if report.coverage is not None else None,
        "false_confidence": (
            asdict(report.false_confidence) if report.false_confidence is not None else None
        ),
        "calibration": (asdict(report.calibration) if report.calibration is not None else None),
        "t1": asdict(report.t1) if report.t1 is not None else None,
        "t2": asdict(report.t2) if report.t2 is not None else None,
        "overall_external_status": report.overall_status,
        "claim_scope": claim_scope(report, dataset),
    }


def artifact_role(
    report: ExternalTransportReport,
    dataset: ExternalDataset,
    *,
    canonical: bool,
) -> str:
    """Name the artefact role used for output routing and citation."""

    if report.status == "not_testable":
        return "not_testable"
    if dataset.is_synthetic:
        return "synthetic_fixture"
    return "canonical" if canonical else "failed_debug"
