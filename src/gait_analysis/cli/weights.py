"""Run the fixed-weight exploration for cadence estimates.

Inputs are the same canonical internal, fusion, and reliability artefacts that
feed the primary calibration. The internal artefact pins the 88 complete-case
clips and provides the Detectron and P2 parity checks; fusion and reliability
supply the three model cadences and their frozen references.

The output is a canonical, re-runnable artefact with an exploratory claim role.
It never replaces the primary participant-level calibration result.

Usage:
    uv run gait weights
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from gait_analysis.calibration import (
    DETECTRON_METHOD_ID,
    P2_METHOD_ID,
    compare_subject_estimates,
    internal_method_subjects,
)
from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    source_artefact_record,
    write_json_atomic,
)
from gait_analysis.source_chain import require_canonical_sources
from gait_analysis.weights import (
    COMPLETE_MODELS,
    FoldResult,
    ModelWeights,
    NestedResult,
    SearchBudget,
    WeightCalibration,
    WeightExplorationConfig,
    advantage_decision,
    bootstrap_mean_difference,
    genetic_restarts,
    jackknife_plus_calibration,
    load_triplet_clips,
    mean_absolute_error_steps_min,
    nested_loo_ga,
    nested_loo_grid,
    out_of_fold_predictions,
    out_of_fold_subjects,
    protocol_is_complete,
    select_best_candidate,
    select_weight_method,
    signal_decision,
    simplex_grid,
    verify_fold_reproduction,
    weight_design_is_complete,
    weighted_subject_errors,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INTERNAL = REPO_ROOT / "results" / "internal.json"
DEFAULT_FUSION = REPO_ROOT / "results" / "fusion.json"
DEFAULT_RELIABILITY = REPO_ROOT / "results" / "reliability.json"
DEFAULT_OUT = REPO_ROOT / "results" / "weight_exploration.json"
DATASET = {
    "id": "TOAGA",
    "doi": "10.1038/s41597-022-01495-z",
    "reference_doi": "10.5281/zenodo.14039922",
}
CONFIG = WeightExplorationConfig()
FROZEN_PROTOCOL = WeightExplorationConfig()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _vector_record(values: Any) -> dict[str, float]:
    alphapose, detectron, openpose = (float(value) for value in values)
    return {
        "Alphapose": alphapose,
        "Detectron": detectron,
        "OpenPose": openpose,
    }


def _weight_record(weights: ModelWeights) -> dict[str, float]:
    return _vector_record(weights.as_tuple())


def _weight_summary(folds: list[FoldResult]) -> dict[str, Any]:
    matrix = np.asarray([fold.weights.as_tuple() for fold in folds], dtype=float)
    mean = matrix.mean(axis=0)
    median = np.median(matrix, axis=0)
    # MODEL_ORDER is AlphaPose, Detectron, OpenPose; a tie still counts as
    # Detectron-dominant because the frozen tie-break prefers Detectron.
    dominant = sum(1 for row in matrix if row[1] >= float(np.max(row)) - 1e-12)
    return {
        "mean": _vector_record(mean),
        "median": _vector_record(median),
        "detectron_dominant_folds": int(dominant),
        "dominance_rule": "Detectron 權重為該 fold 最大值；並列也計入。",
        "n_folds": len(folds),
        "note": "mean 是逐座標平均；median 是逐座標中位數，未必正好落在單純形上。",
    }


def _fold_record(fold: FoldResult) -> dict[str, Any]:
    return {
        "held_out_participant": fold.held_out_participant,
        "train_participants": list(fold.train_participants),
        "weights": _weight_record(fold.weights),
        "train_mean_abs_error_steps_min": fold.train_mean_abs_error_steps_min,
        "test_abs_error_steps_min": fold.test_abs_error_steps_min,
        "selected_seed": fold.seed,
    }


def _budget_record(budget: SearchBudget | None) -> dict[str, Any] | None:
    if budget is None:
        return None
    record = asdict(budget)
    record["kind"] = "genetic"
    record["seeds"] = list(budget.seeds)
    record["restarts"] = len(budget.seeds)
    record["evaluations_per_restart"] = budget.evaluations_per_restart
    record["evaluations_per_fold"] = budget.evaluations_per_fold
    return record


def _grid_budget_record(n_candidates: int) -> dict[str, Any]:
    return {
        "kind": "exhaustive_grid",
        "population": None,
        "generations": None,
        "seeds": [],
        "restarts": 1,
        "evaluations_per_restart": n_candidates,
        "evaluations_per_fold": n_candidates,
    }


def _nested_record(result: NestedResult) -> dict[str, Any]:
    return {
        "method": result.method,
        "n_folds": len(result.folds),
        "folds": [_fold_record(fold) for fold in result.folds],
        "fold_weights": _weight_summary(list(result.folds)),
        "search_budget": _budget_record(result.budget),
        "out_of_sample": {
            "mean_abs_error_steps_min": result.mean_test_abs_error_steps_min,
            "median_abs_error_steps_min": result.median_test_abs_error_steps_min,
            "worst_abs_error_steps_min": result.worst_test_abs_error_steps_min,
        },
    }


def _calibration_record(calibration: WeightCalibration) -> dict[str, Any]:
    return asdict(calibration)


def _errors_by_participant(subjects: Any) -> dict[str, float]:
    return {row.participant_id: row.abs_error_steps_min for row in subjects}


def _aligned_errors(
    parser: argparse.ArgumentParser,
    left: Any,
    right: Any,
    *,
    left_label: str,
    right_label: str,
    design_problems: list[str] | None = None,
) -> tuple[list[float], list[float]]:
    left_map = _errors_by_participant(left)
    right_map = _errors_by_participant(right)
    if set(left_map) != set(right_map):
        message = (
            f"{left_label} and {right_label} cover different participants: "
            f"{sorted(set(left_map) ^ set(right_map))}"
        )
        if design_problems is None:
            parser.error(message)
        design_problems.append(f"{message}；以共同受試者計算描述性比較。")
        common = sorted(set(left_map) & set(right_map))
        return (
            [left_map[participant] for participant in common],
            [right_map[participant] for participant in common],
        )
    participants = sorted(left_map)
    return (
        [left_map[participant] for participant in participants],
        [right_map[participant] for participant in participants],
    )


def _comparison_record(difference: Any, *, threshold: float | None = None) -> dict[str, Any]:
    record = {
        "mean_difference_steps_min": difference.mean_difference_steps_min,
        "ci_low_steps_min": difference.ci_low_steps_min,
        "ci_high_steps_min": difference.ci_high_steps_min,
        "n_participants": difference.n,
        "bootstrap_replicates": difference.replicates,
        "confidence": difference.confidence,
    }
    if threshold is not None:
        record["threshold_steps_min"] = threshold
    return record


def _excluded_clip_details(
    fusion_payload: dict,
    excluded_keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    rows = fusion_payload.get("clips")
    if not isinstance(rows, (list, tuple)):
        raise StageError("weights", "fusion artefact has no clips list")
    details: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            raise StageError("weights", "malformed fusion clip row")
        clip_key = row.get("clip_key")
        models = row.get("models")
        if not isinstance(clip_key, str) or not isinstance(models, (list, tuple)):
            raise StageError("weights", "fusion clip row has an invalid clip key or model list")
        missing = [model for model in COMPLETE_MODELS if model not in models]
        if missing:
            details.append({"clip_key": clip_key, "missing_models": missing})
    details.sort(key=lambda row: row["clip_key"])
    if tuple(row["clip_key"] for row in details) != excluded_keys:
        raise StageError(
            "weights",
            "excluded clip details do not match the complete-case exclusion set",
        )
    return details


def _load_inputs(parser: argparse.ArgumentParser, args: argparse.Namespace) -> dict[str, Any]:
    internal_manifest_path = args.internal_manifest or args.internal_results.with_suffix(
        ".manifest.json"
    )
    fusion_manifest_path = args.fusion_manifest or args.fusion_results.with_suffix(".manifest.json")
    reliability_manifest_path = args.reliability_manifest or args.reliability_results.with_suffix(
        ".manifest.json"
    )
    for path, label in (
        (args.internal_results, "internal artefact"),
        (internal_manifest_path, "internal manifest"),
        (args.fusion_results, "fusion artefact"),
        (fusion_manifest_path, "fusion manifest"),
        (args.reliability_results, "reliability artefact"),
        (reliability_manifest_path, "reliability manifest"),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")

    internal_payload = _load(args.internal_results)
    internal_manifest = _load(internal_manifest_path)
    fusion_payload = _load(args.fusion_results)
    fusion_manifest = _load(fusion_manifest_path)
    reliability_payload = _load(args.reliability_results)
    reliability_manifest = _load(reliability_manifest_path)
    require_canonical_sources(
        parser,
        internal_path=args.internal_results,
        internal_payload=internal_payload,
        internal_manifest=internal_manifest,
        fusion_path=args.fusion_results,
        fusion_payload=fusion_payload,
        fusion_manifest=fusion_manifest,
        reliability_path=args.reliability_results,
        reliability_payload=reliability_payload,
        reliability_manifest=reliability_manifest,
        require_design_complete=False,
        require_clean=not args.allow_dirty,
    )
    return {
        "internal_path": args.internal_results,
        "internal_payload": internal_payload,
        "internal_manifest_path": internal_manifest_path,
        "fusion_path": args.fusion_results,
        "fusion_payload": fusion_payload,
        "fusion_manifest_path": fusion_manifest_path,
        "reliability_path": args.reliability_results,
        "reliability_payload": reliability_payload,
        "reliability_manifest_path": reliability_manifest_path,
    }


def _validate_clip_universe(
    parser: argparse.ArgumentParser,
    inputs: dict[str, Any],
    triplets: Any,
    config: WeightExplorationConfig,
) -> list[str]:
    """Collect design problems instead of aborting a canonical run.

    A usable clip set can still be analysed when the design counts disagree
    with the frozen protocol; the runner records the disagreement and routes
    the payload to the failed artefact. Malformed source fields still stop the
    run because there is nothing safe to analyse.
    """

    internal_payload = inputs["internal_payload"]
    fusion_payload = inputs["fusion_payload"]
    reliability_payload = inputs["reliability_payload"]
    problems: list[str] = []
    for label, complete in (
        (
            "internal",
            isinstance(internal_payload.get("design"), dict)
            and internal_payload["design"].get("complete") is True,
        ),
        (
            "fusion",
            isinstance(fusion_payload.get("design"), dict)
            and fusion_payload["design"].get("complete") is True,
        ),
        (
            "reliability",
            reliability_payload.get("design_complete") is True,
        ),
    ):
        if not complete:
            problems.append(f"{label} artefact is not design-complete")
    raw_keys = internal_payload.get("complete_case_clip_keys")
    if not isinstance(raw_keys, (list, tuple)):
        parser.error("internal artefact has no complete_case_clip_keys list")
    observed_keys = tuple(sorted(clip.clip_key for clip in triplets.clips))
    expected_keys = tuple(sorted(str(key) for key in raw_keys))
    if observed_keys != expected_keys:
        mismatched = sorted(set(observed_keys) ^ set(expected_keys))
        problems.append(
            "complete-case triplet clip set does not match the internal artefact "
            f"({len(observed_keys)} vs {len(expected_keys)} clips); "
            f"mismatched keys: {mismatched[:5]}"
        )

    raw_participants = internal_payload.get("complete_case_participants")
    if not isinstance(raw_participants, (list, tuple)):
        parser.error("internal artefact has no complete_case_participants list")
    expected_participants = tuple(sorted(str(participant) for participant in raw_participants))
    if triplets.participants != expected_participants:
        problems.append(
            "complete-case participants do not match the internal artefact "
            f"({len(triplets.participants)} vs {len(expected_participants)} participants)"
        )

    for label, value in (
        ("internal n_clips_all", internal_payload.get("n_clips_all")),
        ("fusion n_clips", fusion_payload.get("n_clips")),
    ):
        if value != triplets.n_unique_clips:
            problems.append(
                f"{label} ({value}) does not match the fusion clip universe "
                f"({triplets.n_unique_clips})"
            )

    if not weight_design_is_complete(triplets, config):
        problems.append(
            "the complete-case triplet design does not match the frozen counts "
            f"(observed {triplets.n_clips} clips / {len(triplets.participants)} participants / "
            f"{triplets.n_unique_clips} unique clips; expected {config.expected_clips} / "
            f"{config.expected_participants} / {config.expected_unique_clips})"
        )
    return problems


def _run_analysis(
    parser: argparse.ArgumentParser,
    inputs: dict[str, Any],
    triplets: Any,
    config: WeightExplorationConfig,
    design_problems: list[str],
) -> dict[str, Any]:
    internal_payload = inputs["internal_payload"]
    coarse_candidates = simplex_grid(config.grid_step_percent)
    fine_candidates = simplex_grid(config.reference_grid_step_percent)
    grid = nested_loo_grid(triplets.clips, coarse_candidates)
    fine = nested_loo_grid(triplets.clips, fine_candidates)
    genetic = nested_loo_ga(
        triplets.clips,
        config,
        population=config.ga_population,
        generations=config.ga_generations,
        seeds=config.ga_seeds,
    )
    budget = nested_loo_ga(
        triplets.clips,
        config,
        population=config.budget_population,
        generations=config.budget_generations,
        seeds=config.budget_seeds,
    )

    grid_subjects = out_of_fold_subjects(triplets.clips, grid.folds)
    fine_subjects = out_of_fold_subjects(triplets.clips, fine.folds)
    genetic_subjects = out_of_fold_subjects(triplets.clips, genetic.folds)
    budget_subjects = out_of_fold_subjects(triplets.clips, budget.folds)

    grid_errors, genetic_errors = _aligned_errors(
        parser, grid_subjects, genetic_subjects, left_label="grid", right_label="genetic"
    )
    grid_vs_genetic = bootstrap_mean_difference(grid_errors, genetic_errors, config)

    _, budget_errors = _aligned_errors(
        parser, grid_subjects, budget_subjects, left_label="grid", right_label="budget"
    )
    grid_vs_budget = bootstrap_mean_difference(grid_errors, budget_errors, config)

    selection = select_weight_method(grid_vs_genetic, grid_vs_budget, config)
    selected_method = selection.selected_method
    selected_subjects = genetic_subjects if selected_method == "ga" else grid_subjects
    selected_errors = genetic_errors if selected_method == "ga" else grid_errors

    detectron_subjects = weighted_subject_errors(triplets.clips, ModelWeights(0.0, 1.0, 0.0))
    try:
        internal_detectron = internal_method_subjects(internal_payload, DETECTRON_METHOD_ID)
        internal_p2 = internal_method_subjects(internal_payload, P2_METHOD_ID)
    except StageError as exc:
        parser.error(str(exc))
    parity = compare_subject_estimates(
        detectron_subjects,
        internal_detectron,
        reference=f"internal.json coverage_100 {DETECTRON_METHOD_ID} subject_errors",
    )
    if not parity.match:
        message = "Detectron subject estimates disagree with internal.json: " + "; ".join(
            parity.mismatches
        )
        if design_problems:
            design_problems.append(f"{message}（設計不完整，記為 failed artefact）")
        else:
            parser.error(message)

    detectron_errors, weighted_errors = _aligned_errors(
        parser,
        detectron_subjects,
        selected_subjects,
        left_label="Detectron",
        right_label="weighted",
    )
    weighted_vs_detectron = bootstrap_mean_difference(detectron_errors, weighted_errors, config)
    weighted_vs_detectron_decision = signal_decision(weighted_vs_detectron)

    p2_errors, _ = _aligned_errors(
        parser,
        internal_p2,
        selected_subjects,
        left_label="P2",
        right_label="weighted",
        design_problems=design_problems,
    )
    p2_differences = np.asarray(p2_errors, dtype=float) - np.asarray(selected_errors, dtype=float)

    coarse_errors, reference_errors = _aligned_errors(
        parser, grid_subjects, fine_subjects, left_label="grid", right_label="reference"
    )
    grid_vs_reference = bootstrap_mean_difference(coarse_errors, reference_errors, config)
    if grid_vs_reference.ci_low_steps_min > 0.0:
        reference_verdict = "1% 參考格子樣本外誤差較低（描述性）"
    elif grid_vs_reference.ci_high_steps_min < 0.0:
        reference_verdict = "5% 主要格子樣本外誤差較低（描述性）"
    else:
        reference_verdict = "兩個格子沒有明顯差異（描述性）"

    calibration_grid = jackknife_plus_calibration(
        out_of_fold_predictions(triplets.clips, grid.folds),
        config,
        method="grid",
    )
    calibration_genetic = jackknife_plus_calibration(
        out_of_fold_predictions(triplets.clips, genetic.folds),
        config,
        method="ga",
    )
    selected_calibration = calibration_genetic if selected_method == "ga" else calibration_grid

    reproduction_checks = {
        "grid": verify_fold_reproduction(
            triplets.clips, grid.folds, participants=triplets.participants
        ),
        "reference_grid": verify_fold_reproduction(
            triplets.clips, fine.folds, participants=triplets.participants
        ),
        "genetic": verify_fold_reproduction(
            triplets.clips, genetic.folds, participants=triplets.participants
        ),
        "budget_aligned": verify_fold_reproduction(
            triplets.clips, budget.folds, participants=triplets.participants
        ),
    }

    coarse_full_errors = [
        mean_absolute_error_steps_min(weighted_subject_errors(triplets.clips, candidate))
        for candidate in coarse_candidates
    ]
    full_grid = select_best_candidate(coarse_full_errors, coarse_candidates)
    full_genetic = genetic_restarts(
        triplets.clips,
        config,
        seeds=config.ga_seeds,
        population=config.ga_population,
        generations=config.ga_generations,
    )

    return {
        "coarse_candidates": coarse_candidates,
        "fine_candidates": fine_candidates,
        "grid": grid,
        "fine": fine,
        "genetic": genetic,
        "budget": budget,
        "grid_subjects": grid_subjects,
        "fine_subjects": fine_subjects,
        "genetic_subjects": genetic_subjects,
        "budget_subjects": budget_subjects,
        "grid_vs_genetic": grid_vs_genetic,
        "grid_vs_budget": grid_vs_budget,
        "selection": selection,
        "selected_method": selected_method,
        "selected_subjects": selected_subjects,
        "detectron_subjects": detectron_subjects,
        "parity": parity,
        "weighted_vs_detectron": weighted_vs_detectron,
        "weighted_vs_detectron_decision": weighted_vs_detectron_decision,
        "p2_differences": p2_differences,
        "grid_vs_reference": grid_vs_reference,
        "reference_verdict": reference_verdict,
        "calibration_grid": calibration_grid,
        "calibration_genetic": calibration_genetic,
        "selected_calibration": selected_calibration,
        "reproduction_checks": reproduction_checks,
        "full_grid": full_grid,
        "coarse_full_errors": coarse_full_errors,
        "full_genetic": full_genetic,
    }


def _build_payload(
    inputs: dict[str, Any],
    triplets: Any,
    config: WeightExplorationConfig,
    analysis: dict[str, Any],
    *,
    manifest: Any,
    repo_root: Path,
    design_complete: bool,
    design_problems: list[str],
    protocol_complete: bool,
    allow_dirty: bool = False,
) -> dict[str, Any]:
    grid = analysis["grid"]
    fine = analysis["fine"]
    genetic = analysis["genetic"]
    budget = analysis["budget"]
    selection = analysis["selection"]
    selected_method = analysis["selected_method"]
    selected_folds = genetic.folds if selected_method == "ga" else grid.folds
    selected_fold_weights = _weight_summary(list(selected_folds))

    reproduction_checks = analysis["reproduction_checks"]
    reproduction_match = all(check.match for check in reproduction_checks.values())
    reproduction_max = max(
        check.max_abs_difference_steps_min for check in reproduction_checks.values()
    )
    reproduction_mismatches = [
        f"{name}: {row}" for name, check in reproduction_checks.items() for row in check.mismatches
    ]
    excluded_details = _excluded_clip_details(inputs["fusion_payload"], triplets.excluded_clip_keys)
    artifact_role = (
        "canonical"
        if (
            design_complete
            and protocol_complete
            and (not manifest.git_dirty or allow_dirty)
            and reproduction_match
        )
        else "failed_debug"
    )
    claim_role = "exploratory_secondary" if artifact_role == "canonical" else "none"

    if selection.algorithm_claim == "exploratory_advantage":
        weight_conclusion = (
            "基因演算法在主要比較與預算對齊檢查都達到事先設定的改善門檻；"
            "仍只作次要探索，不改變主要結論。"
        )
    elif selection.algorithm_claim == "budget_confounded":
        weight_conclusion = (
            "基因演算法在主要比較達到門檻，但預算對齊後優勢未達門檻；"
            "優勢可能來自搜尋預算，不是演算法本身。"
        )
    else:
        difference = analysis["grid_vs_genetic"]
        if difference.ci_high_steps_min < 0.0:
            weight_conclusion = (
                "基因演算法沒有達到事先設定的優勢門檻；此樣本格子搜尋誤差較低"
                f"（平均差 {difference.mean_difference_steps_min:.2f} 步/分鐘，"
                f"95% CI {difference.ci_low_steps_min:.2f} 到 "
                f"{difference.ci_high_steps_min:.2f}），依規則選格子搜尋。"
            )
        elif difference.ci_low_steps_min > 0.0:
            weight_conclusion = (
                "基因演算法方向較好，但平均改善未達 0.10 步/分鐘的門檻；"
                "依規則選比較簡單的格子搜尋。"
            )
        else:
            weight_conclusion = (
                "基因演算法沒有達到事先設定的優勢門檻，且 95% 信賴區間含 0；"
                "依規則選比較簡單的格子搜尋。"
            )

    weighted_conclusion = (
        "加權估計在此樣本有探索性訊號，但未經外部驗證。"
        if analysis["weighted_vs_detectron_decision"] == "exploratory_signal"
        else (
            "加權估計在此樣本沒有比 Detectron 好。"
            if analysis["weighted_vs_detectron_decision"] == "negative_signal"
            else "沒有證據說加權估計比 Detectron 更好。"
        )
    )

    return {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": asdict(config),
        "config_sha256": manifest.config_sha256,
        "dataset": {
            **DATASET,
            "analysis_unit": "participant median of accepted clip cadences",
            "reference": "Xsens subject cadence in subject_xsens.csv",
        },
        "source_internal": source_artefact_record(
            inputs["internal_path"],
            inputs["internal_manifest_path"],
            inputs["internal_payload"],
            repo_root,
        ),
        "source_fusion": source_artefact_record(
            inputs["fusion_path"],
            inputs["fusion_manifest_path"],
            inputs["fusion_payload"],
            repo_root,
        ),
        "source_reliability": source_artefact_record(
            inputs["reliability_path"],
            inputs["reliability_manifest_path"],
            inputs["reliability_payload"],
            repo_root,
        ),
        "clip_set": {
            "n_unique_clips": triplets.n_unique_clips,
            "n_complete_triplets": triplets.n_clips,
            "n_participants": len(triplets.participants),
            "participants": list(triplets.participants),
            "excluded_clip_keys": list(triplets.excluded_clip_keys),
            "excluded_clips": excluded_details,
            "excluded_reason": "缺少至少一個模型的步頻；逐 clip 記錄缺少的模型。",
        },
        "design": {
            "expected_participants": config.expected_participants,
            "expected_clips": config.expected_clips,
            "expected_unique_clips": config.expected_unique_clips,
            "observed_participants": len(triplets.participants),
            "observed_clips": triplets.n_clips,
            "observed_unique_clips": triplets.n_unique_clips,
            "complete": design_complete,
            "problems": list(design_problems),
            "protocol_complete": protocol_complete,
            "protocol_note": "protocol_complete 表示使用凍結的搜尋協定，不只是 clip 計數吻合。",
        },
        "parity": asdict(analysis["parity"]),
        "grid": {
            **_nested_record(grid),
            "step_percent": config.grid_step_percent,
            "n_candidates": len(analysis["coarse_candidates"]),
            "search_budget": _grid_budget_record(len(analysis["coarse_candidates"])),
            "calibration": _calibration_record(analysis["calibration_grid"]),
            "full_sample_selection": {
                "weights": _weight_record(analysis["full_grid"].weights),
                "train_mean_abs_error_steps_min": (
                    analysis["full_grid"].train_mean_abs_error_steps_min
                ),
                "note": "全樣本選出的權重只用於描述，不用於樣本外評估。",
            },
            "full_sample_surface": [
                {
                    "weights": _weight_record(candidate),
                    "mean_abs_error_steps_min": float(error),
                }
                for candidate, error in zip(
                    analysis["coarse_candidates"],
                    analysis["coarse_full_errors"],
                    strict=True,
                )
            ],
            "full_sample_surface_note": (
                f"全樣本 {len(analysis['coarse_candidates'])} 點的誤差曲面只作視覺與描述，"
                "不是樣本外估計。"
            ),
        },
        "reference_grid": {
            **_nested_record(fine),
            "step_percent": config.reference_grid_step_percent,
            "n_candidates": len(analysis["fine_candidates"]),
            "search_budget": _grid_budget_record(len(analysis["fine_candidates"])),
            "comparison_to_primary": {
                **_comparison_record(analysis["grid_vs_reference"]),
                "verdict": analysis["reference_verdict"],
                "note": "1% 格子只作敏感度參考，不用來取代主要比較。",
            },
        },
        "genetic": {
            **_nested_record(genetic),
            "parameters": {
                "population": config.ga_population,
                "generations": config.ga_generations,
                "tournament_size": config.ga_tournament_size,
                "crossover_rate": config.ga_crossover_rate,
                "mutation_rate": config.ga_mutation_rate,
                "mutation_scale": config.ga_mutation_scale,
                "elitism": config.ga_elitism,
                "seeds": list(config.ga_seeds),
                "initialisation": "Dirichlet(1, 1, 1)",
                "mutation_operator": (
                    "以 0.1 的尺度把子代往新的 Dirichlet(1, 1, 1) 方向移動，再重新歸一化到單純形。"
                ),
                "seed_aggregation": "5 個種子各自搜尋，取訓練誤差最低者；同分依凍結 tie-break。",
            },
            "calibration": _calibration_record(analysis["calibration_genetic"]),
            "full_sample_selection": {
                "weights": _weight_record(analysis["full_genetic"].selected.weights),
                "train_mean_abs_error_steps_min": (
                    analysis["full_genetic"].selected.train_mean_abs_error_steps_min
                ),
                "selected_seed": analysis["full_genetic"].selected.seed,
                "note": "全樣本選出的權重只用於描述，不用於樣本外評估。",
            },
        },
        "budget_aligned": {
            **_nested_record(budget),
            "parameters": {
                "population": config.budget_population,
                "generations": config.budget_generations,
                "seeds": list(config.budget_seeds),
                "elitism": config.ga_elitism,
            },
            "note": (
                f"每次 fold {budget.budget.evaluations_per_fold} 次評估"
                f"（約 5% 格子的 {len(analysis['coarse_candidates'])} 點）；"
                "只用來檢查優勢是否只來自搜尋預算。"
            ),
        },
        "comparison": {
            "metric": (
                "每位受試者絕對誤差的平均差；格子搜尋誤差減基因演算法誤差，正值代表基因演算法較好。"
            ),
            "grid_vs_genetic": {
                **_comparison_record(
                    analysis["grid_vs_genetic"],
                    threshold=config.advantage_threshold_steps_min,
                ),
                "decision": advantage_decision(
                    analysis["grid_vs_genetic"],
                    config.advantage_threshold_steps_min,
                ),
                "algorithm_claim": selection.algorithm_claim,
                "observed_direction": (
                    "genetic_better"
                    if analysis["grid_vs_genetic"].ci_low_steps_min > 0.0
                    else (
                        "grid_better"
                        if analysis["grid_vs_genetic"].ci_high_steps_min < 0.0
                        else "no_direction"
                    )
                ),
            },
            "grid_vs_budget_aligned": {
                **_comparison_record(
                    analysis["grid_vs_budget"],
                    threshold=config.advantage_threshold_steps_min,
                ),
                "decision": advantage_decision(
                    analysis["grid_vs_budget"],
                    config.advantage_threshold_steps_min,
                ),
            },
            "selected_method": selected_method,
            "selection_note": selection.note,
            "per_participant_oof_abs_errors_steps_min": {
                "Detectron": _errors_by_participant(analysis["detectron_subjects"]),
                "grid": _errors_by_participant(analysis["grid_subjects"]),
                "ga": _errors_by_participant(analysis["genetic_subjects"]),
                "budget_aligned": _errors_by_participant(analysis["budget_subjects"]),
            },
            "selected": {
                "method": selected_method,
                "errors_by_participant": _errors_by_participant(analysis["selected_subjects"]),
                "mean_abs_error_steps_min": float(
                    np.mean([row.abs_error_steps_min for row in analysis["selected_subjects"]])
                ),
                "note": "所選方法的逐人樣本外絕對誤差；視覺與報告由此欄位重建。",
            },
            "oof_baseline_note": (
                "Detectron 是固定模型，誤差來自全部 88 段，沒有配適；"
                "grid、GA 與預算對齊是嵌套留一的樣本外預測。"
            ),
            "weighted_vs_detectron": {
                **_comparison_record(analysis["weighted_vs_detectron"]),
                "direction": "Detectron 誤差減加權估計誤差；正值代表加權較好。",
                "decision": analysis["weighted_vs_detectron_decision"],
                "note": (
                    "Detectron 沒有配適權重，使用全部 88 段的誤差；"
                    "加權估計是嵌套留一的樣本外預測，這個比較對加權估計偏保守。"
                ),
            },
            "weighted_vs_p2": {
                "mean_difference_steps_min": float(np.mean(analysis["p2_differences"])),
                "median_difference_steps_min": float(np.median(analysis["p2_differences"])),
                "n_participants": int(analysis["p2_differences"].size),
                "direction": "P2 誤差減加權估計誤差；正值代表加權較好。",
                "note": "描述性差異，不做推論，也不改變主要結論。",
            },
        },
        "calibration": {
            "selected_method": selected_method,
            "algorithm_claim": selection.algorithm_claim,
            "budget_confounded": selection.algorithm_claim == "budget_confounded",
            "note": (
                "jackknife+ 在可交換性假設下保證至少 1 − 2α，不是 1 − α；"
                "所選方法的校準是事後選擇的描述，覆蓋率只作探索性描述。"
                + (
                    "此 run 的演算法優勢受搜尋預算混淆（budget_confounded）；"
                    "校準結果不得被解讀成 GA 演算法本身較好。"
                    if selection.algorithm_claim == "budget_confounded"
                    else ""
                )
            ),
            "by_method": {
                "grid": _calibration_record(analysis["calibration_grid"]),
                "ga": _calibration_record(analysis["calibration_genetic"]),
            },
            "selected": _calibration_record(analysis["selected_calibration"]),
        },
        "reproduction": {
            "kind": "fold_error_recomputation_from_stored_weights",
            "match": reproduction_match,
            "max_abs_difference_steps_min": reproduction_max,
            "checked_fold_evaluations": sum(
                check.checked_folds for check in reproduction_checks.values()
            ),
            "checked_folds_per_method": {
                name: check.checked_folds for name, check in reproduction_checks.items()
            },
            "mismatches": reproduction_mismatches,
            "note": (
                "只重算已存權重的 fold 誤差與 fold 定義；"
                "搜尋本身的可重現性由固定種子測試與重跑 runner 驗證。"
            ),
            "checks": {
                name: {
                    "match": check.match,
                    "max_abs_difference_steps_min": check.max_abs_difference_steps_min,
                }
                for name, check in reproduction_checks.items()
            },
        },
        "conclusion": {
            "weight_exploration": weight_conclusion,
            "weighted_vs_detectron": weighted_conclusion,
            "weight_pattern": {
                "method": selected_method,
                "fold_weights": selected_fold_weights,
                "summary": (
                    f"{'基因演算法' if selected_method == 'ga' else '格子搜尋'}在 "
                    f"{selected_fold_weights['detectron_dominant_folds']}/"
                    f"{len(selected_folds)} 個 fold 以 Detectron 權重最大；"
                    f"平均權重為 AlphaPose "
                    f"{selected_fold_weights['mean']['Alphapose']:.2f}、"
                    f"Detectron {selected_fold_weights['mean']['Detectron']:.2f}、"
                    f"OpenPose {selected_fold_weights['mean']['OpenPose']:.2f}。"
                ),
            },
            "note": (
                "權重探索是次要探索，不改變主要校準結論。"
                if artifact_role == "canonical"
                else "failed_debug：結論只供除錯，不可引用。"
            ),
        },
        "artifact_role": artifact_role,
        "claim_role": claim_role,
        "citable": artifact_role == "canonical",
        "failed_note": (
            None
            if artifact_role == "canonical"
            else "failed_debug：此檔只供除錯與審計，不得引用、不得進報告或簡報。"
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--internal-results", type=Path, default=DEFAULT_INTERNAL)
    parser.add_argument("--internal-manifest", type=Path, default=None)
    parser.add_argument("--fusion-results", type=Path, default=DEFAULT_FUSION)
    parser.add_argument("--fusion-manifest", type=Path, default=None)
    parser.add_argument("--reliability-results", type=Path, default=DEFAULT_RELIABILITY)
    parser.add_argument("--reliability-manifest", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="allow dirty-tree source artefacts for local reproduction; "
        "manifests still record git_dirty",
    )
    add_ignore_dirty_path_argument(parser)
    args = parser.parse_args(argv)
    ignored_paths = parse_ignore_dirty_paths(
        parser,
        args.ignore_dirty_path,
        repo_root=args.repo_root,
        results_dir=Path(args.out).resolve().parent,
    )

    inputs = _load_inputs(parser, args)
    config = CONFIG
    triplets = load_triplet_clips(inputs["fusion_payload"], inputs["reliability_payload"])
    design_problems = _validate_clip_universe(parser, inputs, triplets, config)
    analysis = _run_analysis(parser, inputs, triplets, config, design_problems)

    design_complete = weight_design_is_complete(triplets, config) and not design_problems
    protocol_complete = protocol_is_complete(config, frozen=FROZEN_PROTOCOL)

    canonical_out = Path(args.out)
    failed_out = canonical_out.with_name(f"{canonical_out.stem}.failed{canonical_out.suffix}")
    ignored_outputs = [
        canonical_out,
        failed_out,
        canonical_out.with_suffix(".manifest.json"),
        failed_out.with_suffix(".manifest.json"),
    ]
    manifest = new_run_manifest(
        config=asdict(config),
        input_paths=[
            inputs["internal_path"],
            inputs["internal_manifest_path"],
            inputs["fusion_path"],
            inputs["fusion_manifest_path"],
            inputs["reliability_path"],
            inputs["reliability_manifest_path"],
        ],
        seed=config.bootstrap_seed,
        repo_root=args.repo_root,
        ignore_paths=[*ignored_outputs, *ignored_paths],
        notes={
            "dataset": DATASET["id"],
            "dataset_doi": DATASET["doi"],
            "stage": "weights",
            "analysis_unit": "participant median of accepted clip cadences",
            "intended_claim_role": "exploratory_secondary",
            "source_internal": display_path(inputs["internal_path"], args.repo_root),
            "source_fusion": display_path(inputs["fusion_path"], args.repo_root),
            "source_reliability": display_path(inputs["reliability_path"], args.repo_root),
        },
    )

    payload = _build_payload(
        inputs,
        triplets,
        config,
        analysis,
        manifest=manifest,
        repo_root=args.repo_root,
        design_complete=design_complete,
        design_problems=design_problems,
        protocol_complete=protocol_complete,
        allow_dirty=args.allow_dirty,
    )
    target = canonical_out if payload["artifact_role"] == "canonical" else failed_out
    write_json_atomic(target, payload)
    manifest.record_output(target, display_path=display_path(target, args.repo_root))
    manifest.mark_finished()
    manifest.write(target.with_suffix(".manifest.json"))

    summary = {
        "run_id": manifest.run_id,
        "git_dirty": manifest.git_dirty,
        "artifact_role": payload["artifact_role"],
        "claim_role": payload["claim_role"],
        "design_complete": design_complete,
        "protocol_complete": protocol_complete,
        "selected_method": analysis["selected_method"],
        "algorithm_claim": analysis["selection"].algorithm_claim,
        "grid_out_of_sample_mae_steps_min": analysis["grid"].mean_test_abs_error_steps_min,
        "genetic_out_of_sample_mae_steps_min": analysis["genetic"].mean_test_abs_error_steps_min,
        "budget_aligned_out_of_sample_mae_steps_min": analysis[
            "budget"
        ].mean_test_abs_error_steps_min,
        "weighted_vs_detectron_decision": analysis["weighted_vs_detectron_decision"],
        "calibration": [
            {
                "coverage_target": target_row.coverage_target,
                "hits": target_row.hits,
                "n": target_row.n_participants,
                "mean_width_steps_min": target_row.mean_width_steps_min,
            }
            for target_row in analysis["selected_calibration"].targets
        ],
        "reproduction_match": payload["reproduction"]["match"],
        "out": str(target),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
