from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import pytest

from gait_analysis.errors import StageError
from gait_analysis.report import (
    CANONICAL_DECK_LAYOUT,
    CANONICAL_PAGE_PLAN,
    Artifact,
    DeckPagePlan,
    ReadinessSource,
    assign_toc_pages,
    build_report_data,
    format_number,
    report_from_payload,
    report_to_payload,
    resolve_field_path,
)

RUN = "a" * 40
CONFIG = "b" * 64


def _page_counts() -> dict[str, int]:
    return {
        "cover": 1,
        "toc": 1,
        "purpose": 2,
        "motivation": 2,
        "methods": 4,
        "results": 6,
        "limitations": 1,
        "conclusion": 1,
        "references": 1,
        "closing": 1,
    }


def _page_plan() -> DeckPagePlan:
    return DeckPagePlan.from_counts(_page_counts())


def _sha(name: str) -> str:
    return hashlib.sha256(name.encode()).hexdigest()


def _manifest(payload: Mapping[str, Any], sha: str) -> dict[str, Any]:
    return {
        "run_id": payload["run_id"],
        "git_commit": payload["git_commit"],
        "config_sha256": payload["config_sha256"],
        "uv_lock_sha256": payload["uv_lock_sha256"],
        "finished_at_utc": "2026-12-04T00:00:00+00:00",
        "outputs": [{"sha256": sha}],
    }


def _artifact(name: str, payload: dict[str, Any]) -> Artifact:
    sha = _sha(name)
    return Artifact(
        name=name,
        payload=payload,
        manifest=_manifest(payload, sha),
        path=f"results/{name}.json",
        sha256=sha,
        manifest_sha256=_sha(f"{name}-manifest"),
    )


def _with_payload(artifact: Artifact, **updates: Any) -> Artifact:
    payload = {**artifact.payload, **updates}
    return Artifact(
        name=artifact.name,
        payload=payload,
        manifest=_manifest(payload, artifact.sha256),
        path=artifact.path,
        sha256=artifact.sha256,
        manifest_sha256=artifact.manifest_sha256,
    )


def _source(artifact: Artifact) -> dict[str, Any]:
    return {
        "path": artifact.path,
        "sha256": artifact.sha256,
        "manifest_path": f"{artifact.path}.manifest.json",
        "manifest_sha256": artifact.manifest_sha256,
        "run_id": artifact.payload["run_id"],
        "git_commit": artifact.payload["git_commit"],
        "git_dirty": False,
        "artifact_role": "canonical",
    }


def _base(name: str, run_id: str) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "git_commit": RUN,
        "git_dirty": False,
        "config_sha256": CONFIG,
        "uv_lock_sha256": "c" * 64,
        "artifact_role": "canonical",
    }


def _subject_errors() -> list[dict[str, Any]]:
    return [
        {
            "participant_id": "OAW01",
            "n_clips": 8,
            "estimated_cadence_steps_min": 109.0,
            "reference_cadence_steps_min": 108.0,
            "abs_error_steps_min": 1.0,
        },
        {
            "participant_id": "OAW02",
            "n_clips": 7,
            "estimated_cadence_steps_min": 110.0,
            "reference_cadence_steps_min": 107.0,
            "abs_error_steps_min": 3.0,
        },
    ]


def _coverage_method(
    method: str,
    label: str,
    mae: float,
    ci_low: float,
    ci_high: float,
    worst: float,
) -> dict[str, Any]:
    return {
        "method": method,
        "label": label,
        "description": f"{label} description",
        "n_subjects": 11,
        "n_clips": 88,
        "mae_steps_min": mae,
        "pearson_r": 0.98,
        "bland_altman_bias_steps_min": 0.5,
        "bland_altman_loa_low_steps_min": -2.0,
        "bland_altman_loa_high_steps_min": 3.0,
        "worst_subject_mae_steps_min": worst,
        "subject_errors": _subject_errors(),
    }


def _coverage_rows() -> list[dict[str, Any]]:
    return [
        _coverage_method("B1", "AlphaPose", 1.777, 1.0, 2.5, 4.615),
        _coverage_method("B2", "OpenPose", 9.926, 8.0, 12.0, 28.571),
        _coverage_method("B3", "Detectron", 1.235, 0.9, 1.6, 2.956),
        _coverage_method("B4", "Mean3", 4.339, 3.0, 6.0, 11.402),
        _coverage_method("B5", "Median3", 1.324, 0.9, 1.7, 4.001),
        _coverage_method("B6", "Confidence-weighted", 5.210, 4.0, 7.0, 14.307),
        _coverage_method("P2", "Ours", 1.311, 0.8, 1.9, 2.956),
        _coverage_method("Oracle", "Oracle", 1.148, 0.8, 1.5, 2.921),
    ]


def _stress_method(method: str, label: str, mae: float, rank: float) -> dict[str, Any]:
    return {
        "method": method,
        "label": label,
        "description": f"{label} description",
        "n_subjects": 11,
        "n_clips": 88,
        "mae_steps_min": mae,
        "pearson_r": 0.98,
        "bland_altman_bias_steps_min": 0.5,
        "bland_altman_loa_low_steps_min": -2.0,
        "bland_altman_loa_high_steps_min": 3.0,
        "worst_subject_mae_steps_min": mae * 2.0,
        "rank": rank,
        "subject_errors": _subject_errors(),
    }


def _stress_condition(
    condition_id: str,
    family: str,
    p2_mae: float,
    *,
    p2_first: bool = False,
    changed: bool = False,
) -> dict[str, Any]:
    ranking = ["P2", "B3"] if p2_first else ["B3", "P2"]
    p2_rank = 1.0 if p2_first else 2.0
    b3_rank = 2.0 if p2_first else 1.0
    return {
        "condition_id": condition_id,
        "family": family,
        "description": f"{condition_id} description",
        "ranking": ranking,
        "vs_control": {"top_method_changed": changed} if changed else None,
        "n_clips_accepted": 88,
        "n_clips_total": 88,
        "methods": [
            _stress_method("B3", "Detectron", p2_mae - 0.1, b3_rank),
            _stress_method("P2", "Ours", p2_mae, p2_rank),
        ],
    }


def _camera_method(
    method: str,
    label: str,
    mae: float,
    ci_low: float,
    ci_high: float,
    worst: float,
    n_clips: int,
) -> dict[str, Any]:
    return {
        "method": method,
        "label": label,
        "status": "ok",
        "reason": None,
        "n_clips": n_clips,
        "n_participants": 11,
        "mae_steps_min": mae,
        "mae_ci_low_steps_min": ci_low,
        "mae_ci_high_steps_min": ci_high,
        "worst_subject_mae_steps_min": worst,
        "subject_errors": _subject_errors(),
    }


def _camera_cell(cell_id: str, n_clips: int, p2_mae: float) -> dict[str, Any]:
    return {
        "cell_id": cell_id,
        "camera_position": None,
        "walking_direction": None,
        "n_clips": n_clips,
        "n_participants": 11,
        "methods": [
            _camera_method("B3", "Detectron", p2_mae - 0.1, 0.5, 1.5, 2.5, n_clips),
            _camera_method("P2", "Ours", p2_mae, 0.6, 1.8, 2.8, n_clips),
        ],
    }


def _window_check(
    condition_id: str,
    duration: float,
    position: str,
    *,
    coverage: bool,
    satisfies: bool,
    worst_mae: float,
    paired_mae: float,
) -> dict[str, Any]:
    return {
        "condition_id": condition_id,
        "duration_s": duration,
        "position": position,
        "model": None,
        "failure_rate_all": 0.07 if coverage else 0.53,
        "failure_rate_evaluable": 0.07 if coverage else 0.53,
        "worst_model": "OpenPose",
        "worst_model_mae_steps_min": worst_mae,
        "worst_paired_model": "OpenPose",
        "worst_model_paired_mae_steps_min": paired_mae,
        "missing_models": [],
        "n_participants_total": 11,
        "n_participants_missing": 0 if coverage else 2,
        "n_paired_participants": 11 if coverage else 9,
        "coverage_complete": coverage,
        "paired_coverage_complete": coverage,
        "satisfies": satisfies,
    }


def _window_block(position: str) -> dict[str, Any]:
    if position == "centered":
        checks = [
            _window_check(
                "centered_3p0s",
                3.0,
                position,
                coverage=False,
                satisfies=False,
                worst_mae=43.18,
                paired_mae=32.65,
            ),
            _window_check(
                "centered_4p0s",
                4.0,
                position,
                coverage=True,
                satisfies=False,
                worst_mae=33.06,
                paired_mae=22.53,
            ),
        ]
    else:
        checks = [
            _window_check(
                "shifted_p1p0_3p0s",
                3.0,
                position,
                coverage=False,
                satisfies=False,
                worst_mae=41.42,
                paired_mae=32.66,
            ),
            _window_check(
                "shifted_p1p0_4p0s",
                4.0,
                position,
                coverage=True,
                satisfies=False,
                worst_mae=32.03,
                paired_mae=21.50,
            ),
        ]
    return {
        "tolerance": {
            "failure_rate_max": 0.1,
            "mae_max_steps_min": 2.0,
            "paired_mae_max_steps_min": 0.5,
        },
        "position": position,
        "checks": checks,
        "selected_duration_s": None,
        "selected_condition_ids": [],
        "equivalent_stride_cycles_median": None,
        "conclusion": "No safe duration satisfies the descriptive tolerance.",
    }


def _readiness_text() -> str:
    return (
        "# External transport protocol\n"
        "\n"
        "## 7. Dataset readiness matrix\n"
        "\n"
        "| Dataset | Multi-model pose | Source RGB | Reference cadence | "
        "Full scheme testable | What it can answer |\n"
        "|---|---|---|---|---|---|\n"
        "| TOAGA | 3 models (AlphaPose, Detectron, OpenPose) | Yes (`Videos.zip`) | "
        "Xsens | Yes, through the cross-camera transport design | "
        "RQ1–RQ3; RQ4 camera transport; not a new population or protocol |\n"
        "| Health&Gait | 1 model (AlphaPose) | No, silhouettes only | OptoGait | "
        "No: `ESS=1`, cross-model deviation is undefined | "
        "Single-model portability only |\n"
        "| Future external | At least 2 models, or source RGB plus a pose runner | "
        "Required when models are not supplied | Required per clip | "
        "Yes, once an adapter exists | External validation of the frozen scheme; "
        "not yet executed |\n"
        "\n"
        "The matrix is a statement about what the data can support.\n"
    )


def _readiness() -> ReadinessSource:
    text = _readiness_text()
    return ReadinessSource(
        path="docs/external-transport-protocol.md",
        sha256=hashlib.sha256(text.encode()).hexdigest(),
        text=text,
    )


def _artifacts() -> dict[str, Artifact]:
    reliability = _artifact(
        "reliability",
        {
            **_base("reliability", "run-reliability"),
            "design_complete": True,
            "overall_spearman": 0.366,
            "within_subject_spearman": 0.606,
            "meets_g4": True,
            "g4_min_spearman": 0.3,
            "n_predictions": 2,
            "n_participants": 11,
            "predictions": [
                {
                    "clip_key": "c1",
                    "participant_id": "P1",
                    "model": "P2",
                    "sigma_hat_steps_min": 1.0,
                    "abs_error_steps_min": 2.0,
                },
                {
                    "clip_key": "c2",
                    "participant_id": "P2",
                    "model": "P2",
                    "sigma_hat_steps_min": 3.0,
                    "abs_error_steps_min": 4.0,
                },
            ],
        },
    )
    fusion = _artifact(
        "fusion",
        {
            **_base("fusion", "run-fusion"),
            "design": {"complete": True},
        },
    )
    coverage_rows = _coverage_rows()
    internal = _artifact(
        "internal",
        {
            **_base("internal", "run-internal"),
            "config": {"models": ["Alphapose", "Detectron", "OpenPose"]},
            "design": {
                "observed_participants": 11,
                "observed_complete_case_clips": 88,
                "complete": True,
            },
            "n_clips_all": 100,
            "n_complete_case_clips": 88,
            "n_complete_case_subjects": 11,
            "coverage_100": coverage_rows,
            "bootstrap": {
                "coverage_100": {
                    "methods": [
                        {
                            "method": row["method"],
                            "mae_steps_min": {
                                "estimate": row["mae_steps_min"],
                                "ci_low": 0.8,
                                "ci_high": 1.9,
                            },
                        }
                        for row in coverage_rows
                    ]
                }
            },
            "head_to_head": [
                {
                    "method": "P2",
                    "reference_method": "B3",
                    "n_subjects": 11,
                    "mae_difference_steps_min": 0.076,
                    "wins": 0,
                    "ties": 10,
                    "losses": 1,
                    "verdict": "worse",
                },
                {
                    "method": "P2",
                    "reference_method": "B5",
                    "n_subjects": 11,
                    "mae_difference_steps_min": -0.014,
                    "wins": 2,
                    "ties": 8,
                    "losses": 1,
                    "verdict": "better",
                },
            ],
            "gates": [
                {
                    "gate": gate,
                    "description": f"{gate} description",
                    "status": status,
                    "value": value,
                    "threshold": threshold,
                    "comparator": comparator,
                    "unit": unit,
                    "n": n,
                }
                for gate, status, value, threshold, comparator, unit, n in (
                    ("G1", "fail", 1.311, 1.2, "<=", "steps/min", 11),
                    ("G2", "not_estimable", None, 1.0, "<=", "steps/min", 9),
                    ("G3", "fail", 1.0, 0.1, "<=", "rate", 1),
                    ("G4", "pass", 0.366, 0.3, ">=", "rho", 287),
                    ("S1", "not_estimable", None, 0.93, "<=", "steps/min", 9),
                    ("S2", "not_estimable", None, 3.0, "<=", "steps/min", 9),
                )
            ],
            "calibration": {
                "overall_spearman": 0.366,
                "within_subject_spearman": 0.606,
                "subject_clustered_overall": {
                    "estimate": 0.366,
                    "ci_low": 0.256,
                    "ci_high": 0.488,
                },
                "subject_clustered_within": {
                    "estimate": 0.606,
                    "ci_low": 0.402,
                    "ci_high": 0.733,
                },
                "bins": [
                    {
                        "bin_index": index,
                        "n": 58,
                        "sigma_median_steps_min": 1.0 + index,
                        "abs_error_median_steps_min": 2.0 + index,
                        "abs_error_q1_steps_min": 0.5 + index,
                        "abs_error_q3_steps_min": 3.0 + index,
                    }
                    for index in range(5)
                ],
            },
            "coverage_plan": {
                "n_clips": 100,
                "target_retained": 80,
                "actual_coverage": 0.58,
                "primary_coverage": 0.53,
                "coverage_shortfall": True,
                "excluded_subjects": ["OAW13", "OAW14"],
                "subject_exclusion_fraction": 0.18181818181818182,
                "retained_clip_keys": [f"c{index}" for index in range(58)],
                "primary_clip_keys": [f"c{index}" for index in range(53)],
            },
            "coverage_curve": {
                "universe_n_clips": 75,
                "universe_n_subjects": 9,
                "eligible_n_clips": 53,
                "points": [
                    {
                        "kind": "all_clips",
                        "coverage": 1.0,
                        "n_clips": 75,
                        "n_subjects": 9,
                        "p2_mae_steps_min": 1.195,
                        "median3_mae_steps_min": 1.054,
                        "detectron_mae_steps_min": 1.102,
                        "p2_minus_median3_steps_min": 0.141,
                    },
                    {
                        "kind": "gate_primary_set",
                        "coverage": 0.7067,
                        "n_clips": 53,
                        "n_subjects": 9,
                        "p2_mae_steps_min": 0.987,
                        "median3_mae_steps_min": 1.182,
                        "detectron_mae_steps_min": 0.704,
                        "p2_minus_median3_steps_min": -0.194,
                    },
                ],
            },
            "false_confidence": {
                "numerator_clips": 1,
                "denominator_clips": 1,
                "rate": 1.0,
                "threshold_steps_min": 5.0,
                "min_ess": 2.0,
            },
            "source_reliability": _source(reliability),
            "source_fusion": _source(fusion),
        },
    )
    stress = _artifact(
        "stress_pose",
        {
            **_base("stress", "run-stress"),
            "design": {"complete": True},
            "n_conditions": 7,
            "clean_parity": {"match": True},
            "conditions": [
                _stress_condition("clean_full", "reference", 1.311),
                _stress_condition("jitter_4", "jitter", 4.990, p2_first=True, changed=True),
                _stress_condition("missing_20", "missing", 1.6),
                _stress_condition("missing_40", "missing", 2.0),
                _stress_condition("missing_60", "missing", 2.423),
                _stress_condition("window_shift_p0p5", "window", 2.0),
                _stress_condition("window_shift_p1p0", "window", 3.541),
            ],
            "source_reliability": _source(reliability),
            "source_internal": _source(internal),
        },
    )
    participants = [
        {
            "participant_id": f"OAW{index:02d}",
            "n_target_clips": 8,
            "n_directions": 2,
            "cross_camera_mae_steps_min": 2.0,
            "same_camera_mae_steps_min": 1.9,
            "delta_mae_steps_min": 0.1,
        }
        for index in range(1, 12)
    ]
    transport = _artifact(
        "transport",
        {
            **_base("transport", "run-transport"),
            "design": {"complete": True},
            "overall_transport_status": "not_supported",
            "scope": {
                "camera_view": "top/bottom dual-camera; cameras are not hardware-synchronised",
                "frame_rate_hz": 30,
                "calibration_status": "not_applicable",
                "missing_data": {
                    "n_fusion_clips": 100,
                    "n_complete_triples": 88,
                    "n_excluded_incomplete": 12,
                    "complete_fraction": 0.88,
                },
            },
            "t1": {
                "status": "not_supported",
                "spearman_rho": -0.042,
                "within_subject_spearman_rho": 0.053,
                "ci_low": -0.199,
                "ci_high": 0.152,
                "threshold": 0.3,
                "n_clips": 88,
                "n_participants": 11,
            },
            "t2": {
                "status": "not_estimable",
                "target_coverage": 0.8,
                "target_retained": 70,
                "n_retained": 55,
                "actual_coverage": 0.625,
                "n_clips": 88,
                "n_retained_participants": 11,
                "n_primary_participants": 10,
                "n_participants": 11,
                "ess_excluded": 23,
                "common_mode_excluded": 11,
                "both_excluded": 1,
                "rank_excluded": 0,
            },
            "t3": {
                "status": "descriptive",
                "median_delta_mae_steps_min": 0.0,
                "ci_low_steps_min": -0.206,
                "ci_high_steps_min": 0.0,
                "n_participants": 11,
                "n_positive": 2,
                "n_negative": 4,
                "n_zero": 5,
            },
            "participants": participants,
            "source_reliability": _source(reliability),
            "source_fusion": _source(fusion),
        },
    )
    window = _artifact(
        "window_sweep",
        {
            **_base("window", "run-window"),
            "design": {"complete": True},
            "scope": {"analysis_role": "secondary_descriptive"},
            "n_conditions": 2,
            "conditions": [
                {
                    "condition_id": "centered_3p0s",
                    "duration_s": 3.0,
                    "n_attempted": 287,
                    "n_ok": 134,
                    "n_evaluable": 287,
                    "n_too_short": 0,
                    "observed_stride_cycles": {"median": 2.95},
                },
                {
                    "condition_id": "centered_4p0s",
                    "duration_s": 4.0,
                    "n_attempted": 287,
                    "n_ok": 150,
                    "n_evaluable": 287,
                    "n_too_short": 0,
                    "observed_stride_cycles": {"median": 3.01},
                },
            ],
            "event_config": {"min_stride_intervals": 4, "min_events_per_side": 3},
            "minimum_duration": {
                "primary": {
                    "all_models": {
                        "centered": _window_block("centered"),
                        "shifted": _window_block("shifted"),
                    }
                }
            },
            "full_clip_parity": {"match": True},
            "source_reliability": _source(reliability),
        },
    )
    camera = _artifact(
        "camera_stratified",
        {
            **_base("camera", "run-camera"),
            "design": {
                "complete": True,
                "observed_clips": 88,
                "observed_participants": 11,
            },
            "scope": {
                "analysis_role": "secondary_descriptive",
                "camera_view": "top/bottom dual-camera",
                "calibration_status": "not_applicable",
            },
            "camera_marginals": [
                _camera_cell("camera=top", 44, 1.267),
                _camera_cell("camera=bottom", 44, 1.198),
            ],
            "direction_marginals": [
                _camera_cell("direction=front", 50, 1.2),
                _camera_cell("direction=back", 38, 1.3),
            ],
            "strata": [
                _camera_cell("topxfront", 24, 1.1),
                _camera_cell("topxback", 20, 1.2),
                _camera_cell("bottomxfront", 26, 1.3),
                _camera_cell("bottomxback", 18, 1.4),
            ],
            "internal_parity": {"match": True},
            "source_reliability": _source(reliability),
            "source_fusion": _source(fusion),
            "source_internal": _source(internal),
        },
    )
    agreement = _artifact(
        "agreement",
        {
            **_base("agreement", "run-agreement"),
            "design": {"complete": True},
            "scope": {"analysis_role": "secondary_descriptive"},
            "summary": {
                "n_clips": 2,
                "n_participants": 2,
                "median_cadence_range_steps_min": 5.46,
                "median_max_abs_error_steps_min": 4.93,
                "overall": {"estimate": 0.919, "ci_low": 0.802, "ci_high": 0.974},
                "within_subject": {
                    "estimate": 0.934,
                    "ci_low": 0.823,
                    "ci_high": 0.981,
                },
            },
            "common_mode": {
                "definition": {
                    "all_models_above_error_threshold": True,
                    "error_threshold_steps_min": 5.0,
                    "min_ess": 2.0,
                },
                "n_cases": 1,
                "failure_rate": None,
                "detection_status": "not_validated",
            },
            "heuristic_flags": {
                "n_flagged_total": 19,
                "n_flagged_complete_case": 11,
            },
            "rows": [
                {
                    "clip_key": "c-small",
                    "participant_id": "OAW01",
                    "reference_cadence_steps_min": 100.0,
                    "models": ["Alphapose", "Detectron", "OpenPose"],
                    "cadence_steps_min": [98.0, 100.0, 103.0],
                    "cadence_range_steps_min": 5.0,
                    "max_abs_error_steps_min": 5.0,
                    "common_mode_failure": False,
                    "common_mode_risk": True,
                },
                {
                    "clip_key": "c-large",
                    "participant_id": "OAW02",
                    "reference_cadence_steps_min": 100.0,
                    "models": ["Alphapose", "Detectron", "OpenPose"],
                    "cadence_steps_min": [100.0, 108.0, 112.0],
                    "cadence_range_steps_min": 12.0,
                    "max_abs_error_steps_min": 12.0,
                    "common_mode_failure": True,
                    "common_mode_risk": False,
                },
            ],
            "source_reliability": _source(reliability),
            "source_fusion": _source(fusion),
        },
    )
    return {
        "internal": internal,
        "reliability": reliability,
        "fusion": fusion,
        "stress_pose": stress,
        "transport": transport,
        "window_sweep": window,
        "camera_stratified": camera,
        "agreement": agreement,
    }


def _panels(*, enabled: bool = True) -> dict[str, bool]:
    return {
        "windows": enabled,
        "camera_stratified": enabled,
        "agreement": enabled,
    }


def _build(artifacts: Mapping[str, Artifact] | None = None, **overrides: Any):
    values = _artifacts() if artifacts is None else dict(artifacts)
    options: dict[str, Any] = {
        "run_id": "run-report",
        "generated_at_utc": "2026-12-04T00:00:00+00:00",
        "code_commit": "d" * 40,
        "config_sha256": "e" * 64,
        "uv_lock_sha256": "f" * 64,
        "readiness_source": _readiness(),
        "panel_config": _panels(),
        "page_plan": _page_plan(),
        "git_dirty": False,
    }
    options.update(overrides)
    return build_report_data(values, **options)


def test_report_has_ten_sections_numbers_and_toc_pages() -> None:
    report = _build()

    assert [section.name for section in report.sections] == [
        "cover",
        "toc",
        "purpose",
        "motivation",
        "methods",
        "results",
        "limitations",
        "conclusion",
        "references",
        "closing",
    ]
    assert report.toc[0].section == "purpose"
    assert report.toc[0].start_page == 3
    assert report.toc[2].section == "methods"
    assert report.toc[2].start_page == 7
    assert report.toc[3].section == "results"
    assert report.toc[3].start_page == 11
    assert report.number_text("p2_mae") == "1.31 steps/min"
    assert report.number_text("n_participants") == "11 位"
    assert report.numbers["p2_mae"].source.field_path == "coverage_100[method=P2].mae_steps_min"
    assert report.numbers["p2_mae"].source.run_id == "run-internal"
    assert all(record.source.field_path for record in report.numbers.values())
    assert len(report.toc) == 7
    assert report.toc[-1].start_page == 19


def test_report_round_trips_through_deck_payload() -> None:
    report = _build()
    payload = json.loads(json.dumps(report_to_payload(report)))

    restored = report_from_payload(payload)

    assert restored == report
    assert restored.number_text("agreement_overall_rho") == "0.92"
    assert restored.provenance.run_id == "run-report"
    assert restored.provenance.git_dirty is False


def test_summary_source_without_hash_is_rejected() -> None:
    payload = json.loads(json.dumps(report_to_payload(_build())))
    payload["dataset"]["source"]["sha256"] = None

    with pytest.raises(StageError, match="report.dataset.source has no artefact hash"):
        report_from_payload(payload)


def test_summary_source_must_match_report_provenance() -> None:
    payload = json.loads(json.dumps(report_to_payload(_build())))
    payload["coverage"]["source"]["sha256"] = "0" * 64

    with pytest.raises(StageError, match="report.coverage.source.*not in the report provenance"):
        report_from_payload(payload)


def test_cover_uses_title_subtitle_and_thesis() -> None:
    report = _build()

    assert report.section("cover").content == (report.title, report.subtitle, report.thesis)


def test_representative_clip_uses_largest_cross_model_range() -> None:
    report = _build()

    assert report.representative_clip is not None
    assert report.representative_clip.clip_key == "c-large"
    assert report.representative_clip.cadence_range_steps_min == 12.0


def test_measurement_scope_records_camera_and_missing_data() -> None:
    report = _build()

    assert "dual-camera" in report.scope.camera_view
    assert report.scope.frame_rate_hz == 30.0
    assert report.scope.calibration_status == "not_applicable"
    assert report.scope.missing_data.n_fusion_clips == 100
    assert report.scope.missing_data.n_complete_case_clips == 88
    assert report.scope.missing_data.n_incomplete_clips == 12
    assert report.scope.missing_data.complete_fraction == pytest.approx(0.88)
    assert report.number_text("scope_complete_fraction") == "88%"


def test_coverage_summary_uses_derived_target_and_clip_counts() -> None:
    report = _build()

    assert report.coverage.target == pytest.approx(0.8)
    assert report.coverage.retained_clips == 58
    assert report.coverage.primary_clips == 53
    assert report.number_text("coverage_target") == "80%"
    assert report.number_text("coverage_retained") == "58 clips"
    assert report.coverage.false_confidence.numerator_clips == 1
    assert report.coverage.false_confidence.denominator_clips == 1


def test_window_summary_separates_coverage_from_tolerance() -> None:
    report = _build()

    assert report.window is not None
    assert report.window.first_complete_coverage_duration_s == 4.0
    assert report.window.first_complete_coverage_worst_model_mae_steps_min == pytest.approx(33.06)
    assert report.window.first_satisfying_duration_s is None
    assert report.window.selected_duration_s is None
    assert any("沒有選定安全長度" in row for row in report.section("results").content)


def test_agreement_summary_exposes_points_and_common_mode() -> None:
    report = _build()

    assert report.agreement is not None
    assert report.agreement.n_clips == 2
    assert len(report.agreement.points) == 2
    assert report.agreement.n_common_mode_cases == 1
    assert report.agreement.common_mode_failure_rate is None
    assert report.agreement.common_mode_threshold_steps_min == 5.0
    assert report.agreement.common_mode_min_ess == 2.0
    assert report.agreement.median_cadence_range_steps_min == 5.46
    assert "agreement_common_mode_failure_rate" not in report.numbers


def test_transport_summary_exposes_targets_and_participants() -> None:
    report = _build()

    assert report.transport.overall_status == "not_supported"
    assert report.transport.t1_threshold == 0.3
    assert report.transport.t2_target_coverage == 0.8
    assert report.transport.t2_target_retained == 70
    assert report.transport.t2_retained_clips == 55
    assert report.transport.t2_coverage == pytest.approx(0.625)
    assert len(report.transport.participants) == 11
    assert report.transport.t3_n_positive == 2
    assert report.transport.t3_n_negative == 4
    assert report.transport.t3_n_zero == 5


def test_canonical_page_plan_matches_the_generated_sections() -> None:
    from gait_analysis.deck import build_slide_plan

    report = _build(page_plan=CANONICAL_PAGE_PLAN)
    available = tuple(
        dict.fromkeys(
            visual_id
            for layout in CANONICAL_DECK_LAYOUT.values()
            for group in layout["visuals"]
            for visual_id in group
        )
    )

    plan = build_slide_plan(report, CANONICAL_PAGE_PLAN, available_visual_ids=available)

    assert CANONICAL_PAGE_PLAN.total_pages == 22
    assert len(plan) == CANONICAL_PAGE_PLAN.total_pages
    for name, layout in CANONICAL_DECK_LAYOUT.items():
        section = report.section(name)
        groups = layout["content"]
        if groups == "all":
            continue
        assert len(groups) == CANONICAL_PAGE_PLAN.counts()[name]
        flat = tuple(index for group in groups for index in group)
        assert sorted(flat) == list(range(len(section.content)))
    assert len(report.limitations) == 10


def test_canonical_page_plan_rejects_disabled_should_panels() -> None:
    artifacts = _artifacts()
    for name in ("window_sweep", "camera_stratified", "agreement"):
        del artifacts[name]

    with pytest.raises(StageError, match="canonical deck layout requires every Should panel"):
        _build(
            artifacts,
            panel_config=_panels(enabled=False),
            page_plan=CANONICAL_PAGE_PLAN,
        )


def test_disabled_panels_are_recorded_and_do_not_require_artifacts() -> None:
    artifacts = _artifacts()
    for name in ("window_sweep", "camera_stratified", "agreement"):
        del artifacts[name]

    report = _build(artifacts, panel_config=_panels(enabled=False))

    assert report.window is None
    assert report.camera is None
    assert report.agreement is None
    assert {panel.panel: panel.enabled for panel in report.panels} == {
        "windows": False,
        "camera_stratified": False,
        "agreement": False,
    }
    assert all(panel.reason for panel in report.panels)
    assert any("window-length panel 已停用" in row for row in report.limitations)


def test_missing_required_artifact_fails() -> None:
    artifacts = _artifacts()
    del artifacts["fusion"]

    with pytest.raises(StageError, match="missing required artefacts: fusion"):
        _build(artifacts)


def test_dirty_artifact_fails() -> None:
    artifacts = _artifacts()
    internal = artifacts["internal"]
    payload = dict(internal.payload)
    payload["git_dirty"] = True
    artifacts["internal"] = Artifact(
        name=internal.name,
        payload=payload,
        manifest=_manifest(payload, internal.sha256),
        path=internal.path,
        sha256=internal.sha256,
        manifest_sha256=internal.manifest_sha256,
    )

    with pytest.raises(StageError, match="dirty tree"):
        _build(artifacts)


def test_dirty_report_run_always_fails() -> None:
    with pytest.raises(StageError, match="dirty report run cannot be canonical"):
        _build(git_dirty=True)


def test_enabled_panel_without_canonical_artifact_fails() -> None:
    artifacts = _artifacts()
    del artifacts["agreement"]

    with pytest.raises(StageError, match="panel agreement is enabled"):
        _build(artifacts)


def test_missing_gate_status_fails() -> None:
    artifacts = _artifacts()
    internal = artifacts["internal"]
    payload = dict(internal.payload)
    payload["gates"] = [row for row in payload["gates"] if row["gate"] != "S2"]
    artifacts["internal"] = Artifact(
        name=internal.name,
        payload=payload,
        manifest=_manifest(payload, internal.sha256),
        path=internal.path,
        sha256=internal.sha256,
        manifest_sha256=internal.manifest_sha256,
    )

    with pytest.raises(StageError, match="missing gates: S2"):
        _build(artifacts)


def test_inconsistent_source_run_id_fails() -> None:
    artifacts = _artifacts()
    internal = artifacts["internal"]
    payload = dict(internal.payload)
    payload["source_reliability"] = {
        **payload["source_reliability"],
        "run_id": "other-run",
    }
    artifacts["internal"] = Artifact(
        name=internal.name,
        payload=payload,
        manifest=_manifest(payload, internal.sha256),
        path=internal.path,
        sha256=internal.sha256,
        manifest_sha256=internal.manifest_sha256,
    )

    with pytest.raises(StageError, match="run_id does not match"):
        _build(artifacts)


def test_manifest_mismatch_fails() -> None:
    artifacts = _artifacts()
    internal = artifacts["internal"]
    manifest = dict(internal.manifest)
    manifest["run_id"] = "other-run"
    artifacts["internal"] = Artifact(
        name=internal.name,
        payload=internal.payload,
        manifest=manifest,
        path=internal.path,
        sha256=internal.sha256,
        manifest_sha256=internal.manifest_sha256,
    )

    with pytest.raises(StageError, match="manifest run_id"):
        _build(artifacts)


def test_toc_requires_every_section_and_positive_page_count() -> None:
    with pytest.raises(StageError, match="toc is missing section"):
        assign_toc_pages({name: 1 for name in ("cover", "toc")})
    with pytest.raises(StageError, match="has no slides"):
        assign_toc_pages(
            {
                "cover": 1,
                "toc": 1,
                "purpose": 0,
                "motivation": 1,
                "methods": 1,
                "results": 1,
                "limitations": 1,
                "conclusion": 1,
                "references": 1,
                "closing": 1,
            }
        )


def test_format_number_includes_units_for_integers() -> None:
    report = _build()
    record = report.numbers["n_clips"]

    assert format_number(record) == "100 clips"


def test_every_number_field_path_resolves_to_its_source_value() -> None:
    artifacts = _artifacts()
    report = _build(artifacts)

    for key, record in report.numbers.items():
        payload = artifacts[record.source.artifact].payload
        resolved = resolve_field_path(payload, record.source.field_path)
        if record.source.derivation is None:
            if isinstance(record.value, float):
                assert float(resolved) == pytest.approx(record.value, abs=1e-12), key
            else:
                assert resolved == record.value, key
        else:
            assert record.source.derivation.strip(), key


def test_stress_ranking_changes_use_canonical_top_method_flag() -> None:
    report = _build()

    assert report.stress.n_ranking_changes == 1
    assert report.stress.n_conditions == 7
    record = report.numbers["stress_n_ranking_changes"]
    assert record.value == 1
    assert record.source.field_path == "conditions[].vs_control.top_method_changed"
    assert record.source.derivation is not None


def test_t1_not_estimable_does_not_require_a_rho() -> None:
    artifacts = _artifacts()
    transport = artifacts["transport"]
    t1 = {
        key: value
        for key, value in transport.payload["t1"].items()
        if key not in {"spearman_rho", "ci_low", "ci_high"}
    }
    t1["status"] = "not_estimable"
    artifacts["transport"] = _with_payload(transport, t1=t1)

    report = _build(artifacts)

    assert report.transport.t1_spearman is None
    assert "transport_t1_rho" not in report.numbers
    assert any("T1 not_estimable" in row for row in report.section("results").content)


def test_disabled_panels_are_not_advertised_in_visuals_or_methods() -> None:
    artifacts = _artifacts()
    for name in ("window_sweep", "camera_stratified", "agreement"):
        del artifacts[name]

    report = _build(artifacts, panel_config=_panels(enabled=False))

    assert "window_curve" not in report.section("results").visual_ids
    assert "agreement_scatter" not in report.section("methods").visual_ids
    assert "camera_stratified" not in report.section("results").visual_ids
    assert any("Window panel 已停用" in row for row in report.section("results").content)


def test_checklist_rows_are_the_six_d12_conditions() -> None:
    report = _build()

    assert [row.item for row in report.checklist] == [
        "影片長度／步態週期數",
        "缺失率與長 gap",
        "時間窗位置",
        "模型選擇",
        "跨模型一致",
        "相機視角與場域",
    ]
    for row in report.checklist:
        assert row.action in {"report", "caution", "stop"}
        assert row.grade
        assert row.evidence
        assert row.source.artifact in {
            "internal",
            "transport",
            "window_sweep",
            "agreement",
            "stress_pose",
        }


def test_limitations_have_no_unrendered_placeholders() -> None:
    report = _build()

    assert len(report.limitations) == 10
    for row in report.limitations:
        assert "{" not in row
        assert "}" not in row
    assert any("ρ=" in row for row in report.limitations)
    assert any("cross-camera transport" in row for row in report.limitations)


def test_readiness_matrix_parses_protocol_table() -> None:
    report = _build()
    source = _readiness()

    assert [row.dataset for row in report.readiness] == [
        "TOAGA",
        "Health&Gait",
        "Future external",
    ]
    toaga = report.readiness[0]
    assert toaga.source_rgb == "Yes (Videos.zip)"
    assert toaga.reference == "Xsens"
    assert toaga.source_sha256 == source.sha256
    assert toaga.source_anchor == "#7-dataset-readiness-matrix"
    assert "ESS=1" in report.readiness[1].full_scheme_testable


def test_readiness_source_hash_mismatch_fails() -> None:
    source = _readiness()
    tampered = ReadinessSource(path=source.path, sha256="0" * 64, text=source.text)

    with pytest.raises(StageError, match="does not match its sha256"):
        _build(readiness_source=tampered)


def test_provenance_records_report_run_identity() -> None:
    report = _build()

    assert report.provenance.run_id == "run-report"
    assert report.provenance.artifact_role == "canonical"
    assert report.provenance.git_dirty is False
    assert report.provenance.config_sha256 == "e" * 64
    assert {ref.artifact for ref in report.provenance.artifacts} == {
        "internal",
        "reliability",
        "fusion",
        "stress_pose",
        "transport",
        "window_sweep",
        "camera_stratified",
        "agreement",
    }


def test_resolve_field_path_supports_selectors() -> None:
    payload = {
        "rows": [
            {"id": "a", "values": [1, 2]},
            {"id": "b", "values": [3]},
        ]
    }

    assert resolve_field_path(payload, "rows[id=b].values[0]") == 3
    assert resolve_field_path(payload, "rows[].values") == [[1, 2], [3]]
    with pytest.raises(StageError, match="matched nothing"):
        resolve_field_path(payload, "rows[id=c].values")
