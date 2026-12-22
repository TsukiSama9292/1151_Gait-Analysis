from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from collections.abc import Mapping
from typing import Any

import pytest

from gait_analysis.errors import StageError
from gait_analysis.report import (
    AGREEMENT_DETECTION_LABELS,
    CANONICAL_DECK_LAYOUT,
    CANONICAL_PAGE_PLAN,
    METHOD_DISPLAY_NAMES,
    SECTION_ORDER,
    TOC_GROUPS,
    TRANSPORT_STATUS_LABELS,
    Artifact,
    DeckPagePlan,
    ReadinessSource,
    assign_toc_pages,
    build_report_data,
    display_label,
    display_unit,
    format_number,
    report_from_payload,
    report_to_payload,
    resolve_field_path,
)

RUN = "a" * 40
CONFIG = "b" * 64


def _page_counts() -> dict[str, int]:
    return {name: 1 for name in SECTION_ORDER}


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


def _calibration_interval(
    participant_id: str,
    estimated: float,
    reference: float,
    half_width: float,
    *,
    covered: bool,
) -> dict[str, Any]:
    return {
        "participant_id": participant_id,
        "n_clips": 8,
        "estimated_cadence_steps_min": estimated,
        "reference_cadence_steps_min": reference,
        "abs_error_steps_min": abs(estimated - reference),
        "half_width_steps_min": half_width,
        "width_steps_min": 2 * half_width,
        "low_steps_min": estimated - half_width,
        "high_steps_min": estimated + half_width,
        "covered": covered,
        "estimable": True,
    }


CALIBRATION_MIN_HITS = {0.8: 9, 0.9: 10}
CALIBRATION_MAX_WIDTH = {0.8: 5.0, 0.9: 8.0}


def _calibration_target(
    coverage_target: float,
    intervals: list[dict[str, Any]],
) -> dict[str, Any]:
    hits = sum(1 for row in intervals if row["covered"])
    widths = [float(row["width_steps_min"]) for row in intervals]
    n = len(intervals)
    mean_width = sum(widths) / n
    min_hits = CALIBRATION_MIN_HITS[coverage_target]
    max_width = CALIBRATION_MAX_WIDTH[coverage_target]
    if hits < min_hits:
        status = "coverage_below_target"
    elif mean_width > max_width:
        status = "supported_too_wide"
    else:
        status = "supported"
    quantile_rank = min(n, math.ceil((n + 1) * coverage_target))
    deployment_half_width = round(mean_width / 2, 6)
    return {
        "coverage_target": coverage_target,
        "alpha": 1.0 - coverage_target,
        "n_participants": n,
        "hits": hits,
        "coverage": hits / n,
        "coverage_interval": {"ci_low": 0.1, "ci_high": 0.9},
        "mean_width_steps_min": mean_width,
        "median_width_steps_min": sorted(widths)[n // 2],
        "min_width_steps_min": min(widths),
        "max_width_steps_min": max(widths),
        "width_bootstrap_interval": {"ci_low": 1.0, "ci_high": 3.0, "n_valid": 1000},
        "width_bootstrap_degenerate": False,
        "decision": {
            "coverage_target": coverage_target,
            "status": status,
            "hits": hits,
            "n": n,
            "coverage": hits / n,
            "mean_width_steps_min": mean_width,
            "min_hits": min_hits,
            "max_mean_width_steps_min": max_width,
            "message": f"{status} fixture decision",
        },
        "deployment": {
            "coverage_target": coverage_target,
            "n_calibration": n,
            "quantile_rank": quantile_rank,
            "half_width_steps_min": deployment_half_width,
            "width_steps_min": 2 * deployment_half_width,
            "estimable": True,
        },
        "intervals": intervals,
    }


def _calibration_rows(
    coverage_target: float,
    half_width: float,
    n_participants: int = 11,
) -> list[dict[str, Any]]:
    hits = CALIBRATION_MIN_HITS[coverage_target]
    return [
        _calibration_interval(
            f"OAW{index:02d}",
            100.0 + index,
            100.0,
            half_width,
            covered=index <= hits,
        )
        for index in range(1, n_participants + 1)
    ]


def _calibration_split(
    label: str,
    n_clips: int,
    intervals_80: list[dict[str, Any]],
    intervals_90: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "label": label,
        "n_clips": n_clips,
        "n_participants": len(intervals_80),
        "targets": [
            _calibration_target(0.8, intervals_80),
            _calibration_target(0.9, intervals_90),
        ],
    }


def _risk_target(
    coverage_target: float,
    *,
    estimable: bool,
    hits: int | None,
    n_calibration: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "estimable": estimable,
        "n_participants": 1,
        "hits": hits,
        "coverage": None if hits is None else float(hits),
        "coverage_interval": None if hits is None else {"ci_low": 0.2, "ci_high": 1.0},
        "mean_width_steps_min": None if hits is None else 4.0,
        "median_width_steps_min": None if hits is None else 4.0,
        "min_width_steps_min": None if hits is None else 3.0,
        "max_width_steps_min": None if hits is None else 5.0,
    }
    return {
        "coverage_target": coverage_target,
        "alpha": 1.0 - coverage_target,
        "n_calibration": n_calibration,
        "quantile_rank": 4,
        "not_estimable_reason": None if estimable else "n_calibration is too small",
        "summary": summary,
        "intervals": [],
    }


def _risk_group(label: str, participant: str) -> dict[str, Any]:
    return {
        "label": label,
        "n_participants": 1,
        "participants": [participant],
        "size_sufficient": False,
        "targets": [
            _risk_target(0.8, estimable=True, hits=1, n_calibration=1),
            _risk_target(0.9, estimable=False, hits=None, n_calibration=1),
        ],
    }


def _weight_fold(participant_id: str, *, detectron: float) -> dict[str, Any]:
    return {
        "held_out_participant": participant_id,
        "weights": {
            "Alphapose": 1.0 - detectron,
            "Detectron": detectron,
            "OpenPose": 0.0,
        },
        "train_mean_abs_error_steps_min": 1.2,
        "test_abs_error_steps_min": 1.3,
    }


def _weight_oof_map() -> dict[str, dict[str, float]]:
    participants = [f"P{index:02d}" for index in range(1, 12)]
    return {
        "Detectron": {
            participant_id: 1.4 + 0.01 * index for index, participant_id in enumerate(participants)
        },
        "grid": {
            participant_id: 1.2 + 0.01 * index for index, participant_id in enumerate(participants)
        },
        "ga": {
            participant_id: 1.3 + 0.01 * index for index, participant_id in enumerate(participants)
        },
        "budget_aligned": {
            participant_id: 1.25 + 0.01 * index for index, participant_id in enumerate(participants)
        },
    }


def _weight_surface() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    surface: list[dict[str, Any]] = []
    for alpha_steps in range(21):
        for detectron_steps in range(21 - alpha_steps):
            openpose_steps = 20 - alpha_steps - detectron_steps
            weights = {
                "Alphapose": alpha_steps / 20,
                "Detectron": detectron_steps / 20,
                "OpenPose": openpose_steps / 20,
            }
            error = 1.0 + (alpha_steps / 20) ** 2 + (openpose_steps / 20) ** 2
            surface.append({"weights": weights, "mean_abs_error_steps_min": error})
    selection = next(
        point
        for point in surface
        if point["weights"] == {"Alphapose": 0.2, "Detectron": 0.8, "OpenPose": 0.0}
    )
    return surface, {
        "weights": selection["weights"],
        "train_mean_abs_error_steps_min": selection["mean_abs_error_steps_min"],
        "note": "full-sample selection is descriptive only",
    }


def _weight_method(method: str, mae: float) -> dict[str, Any]:
    folds = [_weight_fold(f"P{index:02d}", detectron=0.8) for index in range(1, 12)]
    result = {
        "method": method,
        "n_folds": 11,
        "folds": folds,
        "out_of_sample": {
            "mean_abs_error_steps_min": mae,
            "median_abs_error_steps_min": mae,
            "worst_abs_error_steps_min": mae + 0.5,
        },
        "fold_weights": {
            "mean": {"Alphapose": 0.2, "Detectron": 0.8, "OpenPose": 0.0},
            "median": {"Alphapose": 0.2, "Detectron": 0.8, "OpenPose": 0.0},
            "detectron_dominant_folds": 10,
        },
    }
    if method == "grid":
        surface, selection = _weight_surface()
        result["step_percent"] = 5
        result["n_candidates"] = len(surface)
        result["full_sample_surface"] = surface
        result["full_sample_selection"] = selection
    return result


def _weight_comparison(mean: float, low: float, high: float) -> dict[str, Any]:
    return {
        "mean_difference_steps_min": mean,
        "ci_low_steps_min": low,
        "ci_high_steps_min": high,
        "n_participants": 11,
        "threshold_steps_min": 0.1,
        "decision": "no_clear_difference",
        "observed_direction": "grid_better",
    }


def _weighted_target(
    coverage_target: float,
    intervals: list[dict[str, Any]],
) -> dict[str, Any]:
    hits = sum(1 for row in intervals if row["covered"])
    widths = [float(row["width_steps_min"]) for row in intervals]
    n = len(intervals)
    return {
        "coverage_target": coverage_target,
        "n_participants": n,
        "hits": hits,
        "coverage": hits / n,
        "coverage_interval": {"ci_low": 0.1, "ci_high": 0.9},
        "mean_width_steps_min": sum(widths) / n,
        "median_width_steps_min": sorted(widths)[n // 2],
        "min_width_steps_min": min(widths),
        "max_width_steps_min": max(widths),
        "width_bootstrap_interval": {"ci_low": 1.0, "ci_high": 3.0, "n_valid": 1000},
        "width_bootstrap_degenerate": False,
        "width_bootstrap_note": None,
        "intervals": intervals,
    }


def _weighted_interval(
    participant_id: str,
    estimated: float,
    reference: float,
    width: float,
    *,
    covered: bool,
) -> dict[str, Any]:
    return {
        "participant_id": participant_id,
        "n_clips": 8,
        "estimated_cadence_steps_min": estimated,
        "reference_cadence_steps_min": reference,
        "abs_error_steps_min": abs(estimated - reference),
        "width_steps_min": width,
        "low_steps_min": estimated - width / 2,
        "high_steps_min": estimated + width / 2,
        "covered": covered,
    }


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
    primary_80 = _calibration_rows(0.8, 2.75)
    primary_90 = _calibration_rows(0.9, 3.0)
    sensitivity_80 = _calibration_rows(0.8, 2.0)
    sensitivity_90 = _calibration_rows(0.9, 2.5)
    calibration = _artifact(
        "calibration",
        {
            **_base("calibration", "run-calibration"),
            "design": {
                "complete": True,
                "observed_primary_clips": 88,
                "observed_sensitivity_clips": 97,
                "observed_participants": 11,
            },
            "parity": {"match": True},
            "primary": _calibration_split("primary", 88, primary_80, primary_90),
            "sensitivity": _calibration_split("sensitivity", 97, sensitivity_80, sensitivity_90),
            "risk_conditional": {
                "role": "secondary_descriptive",
                "model": "P2",
                "score_clip_set": "all 97 Detectron OOF clips",
                "n_score_clips": 97,
                "n_participants": 2,
                "median_risk_score_steps_min": 1.5,
                "boundary_tie": False,
                "tied_participants": [],
                "size_gate_passed": False,
                "low": _risk_group("low", "P1"),
                "high": _risk_group("high", "P2"),
                "caveat": "descriptive only; not a validated decision rule",
            },
            "risk_conditional_error": None,
            "source_reliability": _source(reliability),
            "source_fusion": _source(fusion),
            "source_internal": _source(internal),
        },
    )
    weighted_80 = [
        _weighted_interval("P1", 100.0, 101.0, 4.0, covered=True),
        _weighted_interval("P2", 102.0, 100.0, 4.0, covered=True),
    ]
    weighted_90 = [
        _weighted_interval("P1", 100.0, 101.0, 5.0, covered=True),
        _weighted_interval("P2", 102.0, 100.0, 5.0, covered=True),
    ]
    weights = _artifact(
        "weights",
        {
            **_base("weights", "run-weights"),
            "claim_role": "exploratory_secondary",
            "citable": True,
            "design": {
                "complete": True,
                "protocol_complete": True,
                "problems": [],
                "observed_participants": 11,
                "observed_clips": 88,
                "observed_unique_clips": 100,
            },
            "parity": {"match": True},
            "reproduction": {"match": True, "checked_fold_evaluations": 44},
            "grid": _weight_method("grid", 1.2893),
            "genetic": _weight_method("genetic", 1.3907),
            "budget_aligned": _weight_method("budget_aligned", 1.2785),
            "comparison": {
                "selected_method": "grid",
                "selection_note": "no method cleared the pre-registered advantage threshold",
                "grid_vs_genetic": {
                    **_weight_comparison(-0.1014, -0.1880, -0.0224),
                    "algorithm_claim": "no_clear_difference",
                },
                "grid_vs_budget_aligned": _weight_comparison(-0.0108, -0.0900, 0.0700),
                "weighted_vs_detectron": _weight_comparison(-0.0547, -0.3334, 0.1727),
                "per_participant_oof_abs_errors_steps_min": _weight_oof_map(),
                "selected": {
                    "method": "grid",
                    "errors_by_participant": _weight_oof_map()["grid"],
                    "mean_abs_error_steps_min": 1.5,
                    "note": "selected method out-of-sample errors",
                },
            },
            "calibration": {
                "selected_method": "grid",
                "algorithm_claim": "no_clear_difference",
                "budget_confounded": True,
                "note": "grid and genetic search budgets differ; treat as descriptive",
                "selected": {
                    "method": "grid",
                    "targets": [
                        _weighted_target(0.8, weighted_80),
                        _weighted_target(0.9, weighted_90),
                    ],
                },
                "by_method": {
                    "grid": {
                        "targets": [
                            _weighted_target(0.8, weighted_80),
                            _weighted_target(0.9, weighted_90),
                        ]
                    },
                    "ga": {
                        "targets": [
                            _weighted_target(0.8, weighted_80),
                            _weighted_target(0.9, weighted_90),
                        ]
                    },
                },
            },
            "source_reliability": _source(reliability),
            "source_fusion": _source(fusion),
            "source_internal": _source(internal),
        },
    )
    return {
        "internal": internal,
        "reliability": reliability,
        "fusion": fusion,
        "stress_pose": stress,
        "transport": transport,
        "calibration": calibration,
        "weights": weights,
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


def test_report_has_twenty_two_sections_numbers_and_toc_pages() -> None:
    report = _build()

    assert [section.name for section in report.sections] == list(SECTION_ORDER)
    assert len(report.sections) == 22
    assert [section.name for section in report.sections[:20]] == list(SECTION_ORDER[:20])
    assert [section.name for section in report.sections[20:]] == [
        "backup_thresholds",
        "backup_glossary",
    ]
    assert report.toc[0].section == "older_adults"
    assert report.toc[0].start_page == 3
    assert report.toc[1].section == "before_after"
    assert report.toc[1].start_page == 5
    assert report.toc[2].section == "questions"
    assert report.toc[2].start_page == 7
    assert report.toc[3].section == "accuracy"
    assert report.toc[3].start_page == 10
    assert report.toc[4].section == "positioning"
    assert report.toc[4].start_page == 15
    assert report.toc[5].section == "conclusion"
    assert report.toc[5].start_page == 18
    assert report.toc[6].section == "references"
    assert report.toc[6].start_page == 19
    assert report.number_text("p2_mae") == "1.31 步／分鐘"
    assert report.number_text("n_participants") == "11 位"
    assert report.numbers["p2_mae"].source.field_path == "coverage_100[method=P2].mae_steps_min"
    assert report.numbers["p2_mae"].source.run_id == "run-internal"
    assert all(record.source.field_path for record in report.numbers.values())
    assert len(report.toc) == len(TOC_GROUPS) == 7
    assert "backup_thresholds" not in {entry.section for entry in report.toc}
    assert "backup_glossary" not in {entry.section for entry in report.toc}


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


def test_why_trust_copy_discloses_how_the_clip_was_chosen() -> None:
    lead = _build().section("why_trust").content[0]

    assert "模型分歧最大的片段差距達 12.00 步／分鐘" in lead
    assert "代表片段" not in lead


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
    assert report.number_text("coverage_retained") == "58 個片段"
    assert report.coverage.false_confidence.numerator_clips == 1
    assert report.coverage.false_confidence.denominator_clips == 1


def test_window_summary_separates_coverage_from_tolerance() -> None:
    report = _build()

    assert report.window is not None
    assert report.window.first_complete_coverage_duration_s == 4.0
    assert report.window.first_complete_coverage_worst_model_mae_steps_min == pytest.approx(33.06)
    assert report.window.first_satisfying_duration_s is None
    assert report.window.selected_duration_s is None
    assert any("視窗長度掃描沒有安全長度" in row for row in report.limitations)


def test_robustness_copy_does_not_call_a_failing_window_usable() -> None:
    text = "\n".join(_build().section("robustness").content)

    assert "具完整覆蓋的最短視窗是 4.00 秒" in text
    assert "皆未達門檻，沒有安全短視窗" in text
    assert "最短可用視窗" not in text


def test_robustness_copy_names_the_shortest_window_within_tolerance() -> None:
    artifacts = _artifacts()
    window = artifacts["window_sweep"]
    minimum_duration = copy.deepcopy(window.payload["minimum_duration"])
    minimum_duration["primary"]["all_models"]["centered"]["checks"][1]["satisfies"] = True
    report = _build(
        {**artifacts, "window_sweep": _with_payload(window, minimum_duration=minimum_duration)}
    )
    text = "\n".join(report.section("robustness").content)

    assert "最短達標視窗是 4.00 秒" in text
    assert "皆未達門檻" not in text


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


def test_calibration_panel_separates_primary_and_sensitivity() -> None:
    report = _build()

    calibration = report.calibration
    assert calibration.primary.n_clips == 88
    assert calibration.sensitivity.n_clips == 97
    assert calibration.primary.n_participants == 11
    assert calibration.sensitivity.n_participants == 11
    assert calibration.primary.target(0.8).hits == 9
    assert calibration.primary.target(0.9).hits == 10
    assert calibration.sensitivity.target(0.8).hits == 9
    assert calibration.sensitivity.target(0.9).hits == 10

    assert report.number_text("calibration_primary_n_clips") == "88 個片段"
    assert report.number_text("calibration_sensitivity_n_clips") == "97 個片段"
    assert report.number_text("calibration_primary_n_participants") == "11 位"
    assert report.numbers["calibration_primary_80_hits"].source.field_path == (
        "primary.targets[coverage_target=0.8].hits"
    )
    assert report.numbers["calibration_sensitivity_80_hits"].source.field_path == (
        "sensitivity.targets[coverage_target=0.8].hits"
    )


def test_calibration_target_carries_decision_and_deployment() -> None:
    report = _build()

    target_80 = report.calibration.primary.target(0.8)
    assert target_80.decision.status == "supported_too_wide"
    assert target_80.decision.min_hits == 9
    assert target_80.decision.max_mean_width_steps_min == 5.0
    assert target_80.decision.coverage == pytest.approx(9 / 11)
    assert target_80.deployment.n_calibration == 11
    assert target_80.deployment.quantile_rank == 10
    assert target_80.deployment.estimable is True
    assert target_80.deployment.width_steps_min == pytest.approx(
        2 * target_80.deployment.half_width_steps_min
    )
    assert report.numbers["calibration_primary_80_deployment_width"].source.field_path == (
        "primary.targets[coverage_target=0.8].deployment.width_steps_min"
    )

    target_90 = report.calibration.primary.target(0.9)
    assert target_90.decision.status == "supported"
    assert target_90.decision.min_hits == 10
    assert target_90.decision.max_mean_width_steps_min == 8.0

    sensitivity_80 = report.calibration.sensitivity.target(0.8)
    assert sensitivity_80.mean_width_steps_min == pytest.approx(4.0)
    assert sensitivity_80.decision.status == "supported"


def test_weights_panel_is_exploratory_secondary() -> None:
    report = _build()

    weights = report.weights
    assert weights.claim_role == "exploratory_secondary"
    assert weights.selected_method == "grid"
    assert weights.grid.mean_abs_error_steps_min == pytest.approx(1.2893)
    assert weights.genetic.mean_abs_error_steps_min == pytest.approx(1.3907)
    assert weights.budget_aligned.mean_abs_error_steps_min == pytest.approx(1.2785)
    assert weights.reproduction_match is True
    assert weights.calibration.selected_method == "grid"
    assert weights.calibration.target(0.8).hits == 2
    assert weights.calibration.target(0.9).hits == 2
    assert report.numbers["weights_grid_oof_mae"].source.field_path == (
        "grid.out_of_sample.mean_abs_error_steps_min"
    )


def test_calibration_design_incomplete_or_mismatched_fails() -> None:
    artifacts = _artifacts()
    calibration = artifacts["calibration"]

    incomplete = {
        **calibration.payload,
        "design": {**calibration.payload["design"], "complete": False},
    }
    with pytest.raises(StageError, match="calibration artefact is not design-complete"):
        _build(
            {
                **artifacts,
                "calibration": _with_payload(calibration, design=incomplete["design"]),
            }
        )

    mismatched = {
        **calibration.payload,
        "design": {**calibration.payload["design"], "observed_sensitivity_clips": 88},
    }
    with pytest.raises(StageError, match="observed_sensitivity_clips"):
        _build(
            {
                **artifacts,
                "calibration": _with_payload(calibration, design=mismatched["design"]),
            }
        )


def test_calibration_parity_failure_fails_closed() -> None:
    artifacts = _artifacts()
    calibration = artifacts["calibration"]

    with pytest.raises(StageError, match="calibration artefact parity did not match"):
        _build({**artifacts, "calibration": _with_payload(calibration, parity={"match": False})})


def test_missing_calibration_decision_fails_closed() -> None:
    artifacts = _artifacts()
    calibration = artifacts["calibration"]
    primary = calibration.payload["primary"]
    targets = [
        {key: value for key, value in target.items() if key != "decision"}
        for target in primary["targets"]
    ]

    with pytest.raises(StageError, match="calibration primary target has no decision block"):
        _build(
            {
                **artifacts,
                "calibration": _with_payload(calibration, primary={**primary, "targets": targets}),
            }
        )


def test_weights_must_not_be_a_primary_claim() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]

    with pytest.raises(StageError, match="exploratory_secondary"):
        _build({**artifacts, "weights": _with_payload(weights, claim_role="primary")})

    design = {**weights.payload["design"], "complete": False}
    with pytest.raises(StageError, match="weight artefact is not design-complete"):
        _build({**artifacts, "weights": _with_payload(weights, design=design)})


def test_weights_require_the_frozen_protocol_and_no_design_problems() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]

    design = {**weights.payload["design"], "protocol_complete": False}
    with pytest.raises(StageError, match="frozen search protocol"):
        _build({**artifacts, "weights": _with_payload(weights, design=design)})

    design = {**weights.payload["design"], "problems": ["fold mismatch"]}
    with pytest.raises(StageError, match="design has problems"):
        _build({**artifacts, "weights": _with_payload(weights, design=design)})


def test_weights_selected_method_must_match_the_calibration_panel() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]
    oof = weights.payload["comparison"]["per_participant_oof_abs_errors_steps_min"]
    comparison = {
        **weights.payload["comparison"],
        "selected_method": "ga",
        "selected": {
            **weights.payload["comparison"]["selected"],
            "method": "ga",
            "errors_by_participant": oof["ga"],
        },
    }

    with pytest.raises(StageError, match="calibration selected_method must match"):
        _build({**artifacts, "weights": _with_payload(weights, comparison=comparison)})


def test_weights_accept_ga_as_the_selected_method() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]
    oof = weights.payload["comparison"]["per_participant_oof_abs_errors_steps_min"]
    comparison = {
        **weights.payload["comparison"],
        "selected_method": "ga",
        "selected": {
            **weights.payload["comparison"]["selected"],
            "method": "ga",
            "errors_by_participant": oof["ga"],
        },
    }
    calibration = {
        **weights.payload["calibration"],
        "selected_method": "ga",
        "selected": {**weights.payload["calibration"]["selected"], "method": "ga"},
    }

    report = _build(
        {
            **artifacts,
            "weights": _with_payload(weights, comparison=comparison, calibration=calibration),
        }
    )

    assert report.weights.selected_method == "ga"
    assert report.weights.calibration.selected_method == "ga"
    assert report.weights.calibration.target(0.8).hits == 2
    assert report.weights.grid_step_percent == 5
    assert len(report.weights.surface) == 231
    assert len(report.weights.oof) == 11
    full = report.weights.full_sample_weights
    assert full.alphapose + full.detectron + full.openpose == pytest.approx(1.0)

    numbers = report.numbers
    assert numbers["weights_grid_surface_points"].value == 231
    assert numbers["weights_oof_n_participants"].value == 11


def test_weights_surface_must_declare_the_frozen_grid_step() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]
    grid = {**weights.payload["grid"], "step_percent": 4}

    with pytest.raises(StageError, match="step_percent=4"):
        _build({**artifacts, "weights": _with_payload(weights, grid=grid)})


def test_weights_surface_must_declare_candidate_count() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]
    grid = {**weights.payload["grid"], "n_candidates": 230}

    with pytest.raises(StageError, match="n_candidates=230"):
        _build({**artifacts, "weights": _with_payload(weights, grid=grid)})


def test_weights_oof_rejects_boolean_errors() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]
    comparison = copy.deepcopy(weights.payload["comparison"])
    comparison["per_participant_oof_abs_errors_steps_min"]["grid"]["P01"] = True

    with pytest.raises(StageError, match="OOF row is malformed"):
        _build({**artifacts, "weights": _with_payload(weights, comparison=comparison)})


def test_weights_surface_must_stay_on_the_declared_lattice() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]
    grid = copy.deepcopy(weights.payload["grid"])
    grid["full_sample_surface"][0]["weights"] = {
        "Alphapose": 0.21,
        "Detectron": 0.79,
        "OpenPose": 0.0,
    }

    with pytest.raises(StageError, match="5% lattice"):
        _build({**artifacts, "weights": _with_payload(weights, grid=grid)})


def test_weights_surface_must_not_repeat_a_weight_triple() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]
    grid = copy.deepcopy(weights.payload["grid"])
    grid["full_sample_surface"][1]["weights"] = grid["full_sample_surface"][0]["weights"]

    with pytest.raises(StageError, match="duplicates a weight triple"):
        _build({**artifacts, "weights": _with_payload(weights, grid=grid)})


def test_weights_full_sample_selection_must_match_its_surface_point() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]
    grid = copy.deepcopy(weights.payload["grid"])
    grid["full_sample_selection"]["train_mean_abs_error_steps_min"] += 0.5

    with pytest.raises(StageError, match="selection does not match its surface point"):
        _build({**artifacts, "weights": _with_payload(weights, grid=grid)})


def test_weights_oof_maps_must_cover_the_same_participants() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]
    comparison = copy.deepcopy(weights.payload["comparison"])
    oof = comparison["per_participant_oof_abs_errors_steps_min"]
    oof["ga"]["P99"] = oof["ga"].pop("P11")

    with pytest.raises(StageError, match="OOF participants disagree: P11, P99"):
        _build({**artifacts, "weights": _with_payload(weights, comparison=comparison)})


def test_weights_selected_errors_must_match_the_oof_map() -> None:
    artifacts = _artifacts()
    weights = artifacts["weights"]
    comparison = copy.deepcopy(weights.payload["comparison"])
    comparison["selected"]["errors_by_participant"]["P01"] += 0.25

    with pytest.raises(StageError, match="selected errors disagree with the OOF map"):
        _build({**artifacts, "weights": _with_payload(weights, comparison=comparison)})


def test_calibration_primary_and_sensitivity_cannot_be_swapped() -> None:
    artifacts = _artifacts()
    calibration = artifacts["calibration"]

    with pytest.raises(StageError, match="calibration primary split has 97 clips"):
        _build(
            {
                **artifacts,
                "calibration": _with_payload(
                    calibration,
                    primary=calibration.payload["sensitivity"],
                    sensitivity=calibration.payload["primary"],
                ),
            }
        )


def test_calibration_not_estimable_fails_closed_at_the_report_boundary() -> None:
    artifacts = _artifacts()
    calibration = artifacts["calibration"]
    primary = calibration.payload["primary"]
    targets = [
        {**target, "decision": {**target["decision"], "status": "not_estimable"}}
        for target in primary["targets"]
    ]

    with pytest.raises(StageError, match="must be estimable at 80% and 90%"):
        _build(
            {
                **artifacts,
                "calibration": _with_payload(calibration, primary={**primary, "targets": targets}),
            }
        )


def test_calibration_malformed_target_intervals_fail_closed() -> None:
    artifacts = _artifacts()
    calibration = artifacts["calibration"]
    primary = calibration.payload["primary"]
    targets = [{**target, "intervals": None} for target in primary["targets"]]

    with pytest.raises(StageError, match="interval count does not match"):
        _build(
            {
                **artifacts,
                "calibration": _with_payload(calibration, primary={**primary, "targets": targets}),
            }
        )


def test_80_percent_copy_follows_the_decision_status() -> None:
    report = _build()
    assert any("不是把門檻放寬" in line for line in report.section("calibration").content)

    artifacts = _artifacts()
    calibration = artifacts["calibration"]
    supported_primary = _calibration_split(
        "primary",
        88,
        _calibration_rows(0.8, 2.0),
        _calibration_rows(0.9, 3.0),
    )
    supported = _build(
        {
            **artifacts,
            "calibration": _with_payload(calibration, primary=supported_primary),
        }
    )

    assert supported.calibration.primary.target(0.8).decision.status == "supported"
    assert not any("不是把門檻放寬" in line for line in supported.section("calibration").content)
    assert any("未超過實用門檻" in line for line in supported.section("calibration").content)


def test_calibration_copy_names_the_estimate_behind_the_intervals() -> None:
    lead = _build().section("calibration").content[0]

    assert "Detectron" in lead


def test_weights_copy_states_which_method_has_the_larger_error() -> None:
    report = _build()
    text = "\n".join(report.section("weights").content)

    assert report.weights.weighted_vs_detectron.mean_difference_steps_min < 0
    assert "Detectron 的誤差減去加權方法是 -0.05 步／分鐘（負值代表加權方法誤差較大）" in text
    assert "加權方法與 Detectron 的差異" not in text


def test_serialized_report_rejects_swapped_calibration_splits() -> None:
    payload = json.loads(json.dumps(report_to_payload(_build())))
    calibration = payload["calibration"]
    calibration["primary"], calibration["sensitivity"] = (
        calibration["sensitivity"],
        calibration["primary"],
    )

    with pytest.raises(StageError, match="calibration splits must be labelled"):
        report_from_payload(payload)


def test_serialized_report_rejects_a_primary_weight_claim() -> None:
    payload = json.loads(json.dumps(report_to_payload(_build())))
    payload["weights"]["claim_role"] = "primary"

    with pytest.raises(StageError, match="exploratory_secondary"):
        report_from_payload(payload)


def test_serialized_report_rejects_a_weight_method_mismatch() -> None:
    payload = json.loads(json.dumps(report_to_payload(_build())))
    payload["weights"]["calibration"]["selected_method"] = "ga"

    with pytest.raises(StageError, match="does not match the selected comparison method"):
        report_from_payload(payload)


def test_canonical_page_plan_uses_twenty_two_pages_with_two_backups() -> None:
    report = _build(page_plan=CANONICAL_PAGE_PLAN)

    assert CANONICAL_PAGE_PLAN.total_pages == 22
    assert len(CANONICAL_PAGE_PLAN.counts()) == 22
    assert all(count == 1 for count in CANONICAL_PAGE_PLAN.counts().values())
    assert [entry.section for entry in report.toc] == [section for section, _ in TOC_GROUPS]
    assert [(entry.section, entry.start_page) for entry in report.toc] == [
        ("older_adults", 3),
        ("before_after", 5),
        ("questions", 7),
        ("accuracy", 10),
        ("positioning", 15),
        ("conclusion", 18),
        ("references", 19),
    ]
    assert [section.name for section in report.sections[-2:]] == [
        "backup_thresholds",
        "backup_glossary",
    ]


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
    assert sum(1 for slide in plan if slide.backup) == 2
    assert sum(1 for slide in plan if not slide.backup) == 20
    for name, layout in CANONICAL_DECK_LAYOUT.items():
        section = report.section(name)
        groups = layout["content"]
        if groups == "all":
            continue
        assert len(groups) == CANONICAL_PAGE_PLAN.counts()[name]
        flat = tuple(index for group in groups for index in group)
        assert sorted(flat) == list(range(len(section.content)))
    assert len(report.limitations) == 10


_INTERNAL_CODE_RE = re.compile(r"(?<![A-Za-z0-9])(?:RQ[1-4]|[PLBTG]\d|B[1-6])(?![A-Za-z0-9])")


def test_human_readable_report_copy_has_no_internal_codes() -> None:
    report = _build(page_plan=CANONICAL_PAGE_PLAN)
    texts = [report.title, report.subtitle, report.thesis]
    for section in report.sections:
        if section.name == "references":
            continue
        texts.append(section.title)
        texts.extend(section.content)
    offenders = sorted(
        {match.group(0) for text in texts for match in _INTERNAL_CODE_RE.finditer(text)}
    )
    assert not offenders
    joined = "\n".join(texts)
    for phrase in (
        "受試者",
        "MAE",
        "coverage",
        "common-mode",
        "bootstrap",
        "pipeline",
        "pose estimation",
        "manifest",
        "fail-closed",
        "95% CI",
        "gap",
    ):
        assert phrase not in joined, phrase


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
        assign_toc_pages({**_page_counts(), "why_trust": 0})


def test_format_number_includes_units_for_integers() -> None:
    report = _build()
    record = report.numbers["n_clips"]

    assert format_number(record) == "100 個片段"


def test_weight_numbers_are_dimensionless_and_render_without_none() -> None:
    report = _build()
    keys = (
        "weights_grid_weight_alphapose",
        "weights_grid_weight_detectron",
        "weights_grid_weight_openpose",
        "weights_full_sample_weight_alphapose",
        "weights_full_sample_weight_detectron",
        "weights_full_sample_weight_openpose",
    )
    for key in keys:
        record = report.numbers[key]
        assert record.unit is None, key
        rendered = format_number(record)
        assert "None" not in rendered, (key, rendered)
        assert rendered.strip(), key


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

    assert report.transport.t1_status == "not_estimable"
    assert report.transport.t1_spearman is None
    assert "transport_t1_rho" not in report.numbers
    robustness = " ".join(report.section("robustness").content)
    assert "{" not in robustness


def test_checklist_rows_are_the_six_d12_conditions() -> None:
    report = _build()

    assert [row.item for row in report.checklist] == [
        "影片長度／步態週期數",
        "缺失率與長段缺漏",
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
    assert any("排序相關係數" in row for row in report.limitations)
    assert any("跨相機外推" in row and "不是外部驗證" in row for row in report.limitations)
    joined = "\n".join(report.limitations)
    for banned in (
        "受試者",
        "MAE",
        "coverage",
        "common-mode",
        "bootstrap",
        "pipeline",
        "manifest",
        "fail-closed",
        "ρ=",
        "95% CI",
    ):
        assert banned not in joined, banned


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
        "calibration",
        "weights",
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


BANNED_OVERCLAIMS = ("首創", "第一個", "據我們所知", "率先", "前所未有")


def test_positioning_section_is_honest_about_existing_literature() -> None:
    from gait_analysis.bibliography import deck_reference_list

    report = _build(page_plan=CANONICAL_PAGE_PLAN)
    section = report.section("positioning")
    text = section.title + "\n" + "\n".join(section.content)

    assert section.title == "信心分數不是新概念，我們不同在哪"
    for phrase in BANNED_OVERCLAIMS:
        assert phrase not in text
    assert "已被使用" in text or "早已使用" in text
    assert "不宣稱" in text
    assert "跨模型比較" in text and "不確定性量化" in text
    assert "缺值率" in text and "步態週期性" in text
    assert "共形預測" in text and "停止報告" in text
    assert "共同失效" in text and "可靠度加權" in text
    assert "選擇性輸出" in text and "共形區間" in text
    assert len(deck_reference_list()) >= 12


def test_references_section_uses_the_shared_ieee_core_list() -> None:
    from gait_analysis.bibliography import deck_reference_list, full_reference_list

    report = _build(page_plan=CANONICAL_PAGE_PLAN)
    section = report.section("references")
    deck = deck_reference_list()

    assert report.references == deck
    assert section.content == deck
    assert 12 <= len(deck) <= 15
    assert full_reference_list()[: len(deck)] == deck
    for number, entry in enumerate(section.content, start=1):
        assert entry.startswith(f"[{number}] ")
        assert "doi:" in entry or "arXiv:" in entry or "Available:" in entry
    for phrase in BANNED_OVERCLAIMS:
        assert phrase not in "\n".join(section.content)


def test_display_unit_translates_canonical_units_for_humans() -> None:
    assert display_unit("steps/min") == "步／分鐘"
    assert display_unit("steps/min、%") == "步／分鐘、%"
    assert display_unit("predictions") == "次預測"
    assert display_unit("residuals") == "個殘差"
    assert display_unit("folds") == "個驗證折"
    assert display_unit("rate") == "比率"
    assert display_unit("rho") == "相關係數"
    assert display_unit("s") == "s"


@pytest.mark.parametrize(
    ("labels", "kind"),
    (
        (METHOD_DISPLAY_NAMES, "method"),
        (TRANSPORT_STATUS_LABELS, "transport status"),
        (AGREEMENT_DETECTION_LABELS, "agreement detection status"),
    ),
)
def test_display_label_fails_closed_for_unknown_machine_values(
    labels: dict[str, str], kind: str
) -> None:
    with pytest.raises(StageError, match=f"unknown {kind}"):
        display_label(labels, "unmapped_value", kind=kind)
    assert display_label(METHOD_DISPLAY_NAMES, "Oracle", kind="method") == "上限參考（不可部署）"
    assert (
        display_label(TRANSPORT_STATUS_LABELS, "inconclusive", kind="transport status")
        == "尚無定論"
    )
    assert (
        display_label(
            AGREEMENT_DETECTION_LABELS,
            "inconclusive",
            kind="agreement detection status",
        )
        == "尚無定論"
    )


def test_limitations_copy_states_smaller_effective_sample_plainly() -> None:
    report = _build(page_plan=CANONICAL_PAGE_PLAN)
    text = "\n".join(
        line for section in report.sections for line in (*section.title, *section.content)
    )

    assert "參與者層級分析讓有效樣本數更小" in text
    assert "看起來更小" not in text


def test_timeline_copy_matches_locked_dates_and_final_stage() -> None:
    report = _build(page_plan=CANONICAL_PAGE_PLAN)
    timeline = next(section for section in report.sections if section.name == "timeline")
    text = "\n".join((*timeline.title, *timeline.content))

    assert "十一月十八日：公開提案" in text
    assert "十二月二日：文獻回顧與負面結果迫使我們轉向可信度研究" in text
    assert "十二月五日進入校準與最終報告" in text
    assert "十二月九日訂定期末報告目標檔名" in text
    assert "十二月十日完成校準工作與參考文獻查核。" in text
    assert "結案" not in text
    assert "交付封存" not in text
    assert "校準與最終規格定案" not in text


def test_public_report_copy_uses_final_stage_terminology() -> None:
    report = _build(page_plan=CANONICAL_PAGE_PLAN)
    joined = "\n".join(
        line for section in report.sections for line in (section.title, *section.content)
    )
    assert "從提案到期末階段：前後對照" in joined
    assert "結案" not in joined


def test_public_report_copy_has_no_overclaiming_wording() -> None:
    report = _build(page_plan=CANONICAL_PAGE_PLAN)
    texts = [report.title, report.subtitle, report.thesis]
    for section in report.sections:
        texts.append(section.title)
        texts.extend(section.content)
    joined = "\n".join(texts)
    for phrase in BANNED_OVERCLAIMS:
        assert phrase not in joined
