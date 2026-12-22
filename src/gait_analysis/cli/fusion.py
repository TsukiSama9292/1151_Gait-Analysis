"""Fuse TOAGA cadence predictions and produce the coverage selections.

Inputs are the frozen reliability artefact and the released pose CSVs. The
reliability artefact supplies out-of-fold ``sigma_hat`` values and cadences for
287 model-clip rows; the pose CSVs supply hip, knee, and ankle trajectories for
the three pose-derived common-mode signals. TOAGA has no released video in this
workspace, so the sharpness signal is unavailable and the run is recorded as a
three-signal implementation.

The library owns weights, the weighted median, ESS, common-mode thresholds,
and coverage selection. This script only resolves paths, validates provenance,
and writes the artefact.

Usage:
    uv run gait fusion \\
        --pose-root "/path/to/toaga/pose/Pose Tracking"
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.errors import StageError
from gait_analysis.events import clip_key
from gait_analysis.fusion import (
    COMMON_MODE_SIGNAL_UNAVAILABLE_FLAG,
    COMMON_MODE_SIGNALS,
    POSE_COMMON_MODE_SIGNALS,
    FusionConfig,
    evaluate_fusion,
    pose_common_mode_observation,
)
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.pose import PoseSequence, load_pose_csv
from gait_analysis.reliability import ReliabilityPrediction, load_reliability_predictions

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELIABILITY = REPO_ROOT / "results" / "reliability.json"
DEFAULT_OUT = REPO_ROOT / "results" / "fusion.json"
DATASET = {
    "id": "TOAGA",
    "doi": "10.1038/s41597-022-01495-z",
    "reference_doi": "10.5281/zenodo.14039922",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reliability-results", type=Path, default=DEFAULT_RELIABILITY)
    parser.add_argument("--reliability-manifest", type=Path, default=None)
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--expected-participants", type=int, default=11)
    parser.add_argument("--expected-clips", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument(
        "--allow-failed",
        action="store_true",
        help=(
            "write a failed run to --out instead of the .failed artefact; "
            "the artifact_role stays failed_debug"
        ),
    )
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

    if not args.reliability_results.is_file():
        parser.error(f"reliability artefact not found: {args.reliability_results}")
    if not args.pose_root.is_dir():
        parser.error(f"pose root not found: {args.pose_root}")
    reliability_manifest_path = args.reliability_manifest or args.reliability_results.with_suffix(
        ".manifest.json"
    )
    if not reliability_manifest_path.is_file():
        parser.error(f"reliability manifest not found: {reliability_manifest_path}")

    config = FusionConfig()
    reliability_payload = json.loads(args.reliability_results.read_text(encoding="utf-8"))
    reliability_manifest = json.loads(reliability_manifest_path.read_text(encoding="utf-8"))
    validate_source_artefact(
        parser,
        reliability_payload,
        reliability_manifest,
        args.reliability_results,
        require_clean=not args.allow_dirty,
    )
    predictions = load_reliability_predictions(reliability_payload)
    clip_ids = sorted({row.clip_id for row in predictions})
    if len(clip_ids) != len(predictions):
        raise StageError("fusion", "reliability predictions contain duplicate clip_id rows")

    pose_index = index_pose_files(args.pose_root)
    missing = [clip_id for clip_id in clip_ids if clip_id not in pose_index]
    if missing:
        raise StageError(
            "fusion",
            f"pose files missing for {len(missing)} clips, first: {missing[:3]}",
        )
    pose_paths = [pose_index[clip_id] for clip_id in clip_ids]

    canonical_out = Path(args.out)
    failed_out = canonical_out.with_name(f"{canonical_out.stem}.failed{canonical_out.suffix}")
    ignored_outputs = [
        canonical_out,
        failed_out,
        canonical_out.with_suffix(".manifest.json"),
        failed_out.with_suffix(".manifest.json"),
    ]
    manifest = new_run_manifest(
        config={
            "fusion": asdict(config),
            "design": {
                "expected_participants": args.expected_participants,
                "expected_clips": args.expected_clips,
            },
        },
        input_paths=[
            args.reliability_results,
            reliability_manifest_path,
            *pose_paths,
        ],
        seed=args.seed,
        repo_root=args.repo_root,
        ignore_paths=[*ignored_outputs, *ignored_paths],
        notes={
            "dataset": DATASET["id"],
            "dataset_doi": DATASET["doi"],
            "source_reliability": display_path(args.reliability_results, args.repo_root),
            "pose_root": display_path(args.pose_root, args.repo_root),
            "stage": "fusion",
        },
    )

    predictions_by_clip_id = {row.clip_id: row for row in predictions}
    observations = []
    for clip_id in clip_ids:
        sequence = load_pose_csv(pose_index[clip_id])
        prediction = predictions_by_clip_id[clip_id]
        validate_pose_identity(sequence, prediction)
        observations.append(pose_common_mode_observation(sequence, config))

    result = evaluate_fusion(predictions, observations, config)
    participants_complete = result.n_participants == args.expected_participants
    clips_complete = result.n_clips == args.expected_clips
    design_complete = participants_complete and clips_complete
    canonical = design_complete and (not manifest.git_dirty or args.allow_dirty)

    sharpness_folds = [row.thresholds.sharpness is not None for row in result.thresholds]
    sharpness_observed = any(
        row.signals.sharpness_laplacian_variance is not None for row in observations
    )
    if all(sharpness_folds):
        common_mode_mode = "four_signal"
        common_mode_signals = list(COMMON_MODE_SIGNALS)
    elif not any(sharpness_folds):
        common_mode_mode = "pose_only_three_signal"
        common_mode_signals = list(POSE_COMMON_MODE_SIGNALS)
    else:
        common_mode_mode = "mixed_sharpness_across_folds"
        common_mode_signals = list(COMMON_MODE_SIGNALS)
    sharpness_all_folds = all(sharpness_folds)
    sharpness_partial = any(sharpness_folds) and not sharpness_all_folds
    if not sharpness_observed:
        sharpness_reason = "TOAGA video unavailable in this workspace; pose CSV only"
    elif not sharpness_all_folds:
        sharpness_reason = "sharpness present but unusable in at least one training fold"
    else:
        sharpness_reason = None
    fold_signal_availability = {
        signal: sum(signal in row.thresholds.available_signals for row in result.thresholds)
        for signal in COMMON_MODE_SIGNALS
    }
    available_signals = [
        signal
        for signal in COMMON_MODE_SIGNALS
        if fold_signal_availability[signal] == len(result.thresholds)
    ]

    clip_flags = Counter(flag for clip in result.clips for flag in clip.flags)
    models_per_clip = Counter(len(clip.models) for clip in result.clips)
    coverage = result.coverage
    payload = {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": asdict(config),
        "config_sha256": manifest.config_sha256,
        "dataset": {
            **DATASET,
            "analysis_unit": "unique clip",
            "reference": "Xsens subject cadence in subject_xsens.csv",
        },
        "source_reliability": {
            "path": display_path(args.reliability_results, args.repo_root),
            "sha256": sha256_file(args.reliability_results),
            "manifest_path": display_path(reliability_manifest_path, args.repo_root),
            "manifest_sha256": sha256_file(reliability_manifest_path),
            "run_id": reliability_payload["run_id"],
            "git_commit": reliability_payload["git_commit"],
            "git_dirty": reliability_payload["git_dirty"],
            "artifact_role": reliability_payload["artifact_role"],
        },
        "pose_corpus": {
            "root": display_path(args.pose_root, args.repo_root),
            "n_files_available": len(pose_index),
            "n_files_used": len(pose_paths),
        },
        "common_mode": {
            "mode": common_mode_mode,
            "signals": common_mode_signals,
            "available_signals": available_signals,
            "sharpness_available": sharpness_all_folds,
            "sharpness_partial": sharpness_partial,
            "sharpness_observed": sharpness_observed,
            "sharpness_reason": sharpness_reason,
            "aggregation": "median across models within a clip",
            "threshold_source": "leave-one-subject-out training fold",
            "low_confidence_threshold": config.low_confidence_threshold,
            "worst_quartile": {
                "sharpness": "lowest quartile",
                "occlusion": "highest quartile",
                "jitter": "highest quartile",
                "bone_length_cv": "highest quartile",
            },
            "n_observations": len(observations),
            "n_clips_with_unavailable_pose_signal": sum(
                COMMON_MODE_SIGNAL_UNAVAILABLE_FLAG in clip.flags for clip in result.clips
            ),
            "signal_availability_folds": fold_signal_availability,
            "signal_availability_clips": {
                signal: sum(signal in clip.common_mode_available_signals for clip in result.clips)
                for signal in COMMON_MODE_SIGNALS
            },
        },
        "design": {
            "expected_participants": args.expected_participants,
            "expected_clips": args.expected_clips,
            "observed_participants": result.n_participants,
            "observed_clips": result.n_clips,
            "participants_complete": participants_complete,
            "clips_complete": clips_complete,
            "complete": design_complete,
        },
        "n_predictions": len(predictions),
        "n_clips": result.n_clips,
        "n_participants": result.n_participants,
        "n_models_per_clip": {str(key): models_per_clip[key] for key in sorted(models_per_clip)},
        "clip_flag_counts": {key: clip_flags[key] for key in sorted(clip_flags)},
        "coverage_100": {
            "n_clips": result.n_clips,
            "n_output": result.n_clips,
            "n_ess_below_minimum": sum(clip.ess_below_minimum for clip in result.clips),
            "n_common_mode_risk": sum(clip.common_mode_risk for clip in result.clips),
            "n_single_model": sum("single_model" in clip.flags for clip in result.clips),
            "n_sharpness_unavailable": sum(
                "sharpness_unavailable" in clip.flags for clip in result.clips
            ),
        },
        "coverage_80": asdict(coverage),
        "thresholds": [
            {
                "participant_id": row.participant_id,
                **asdict(row.thresholds),
            }
            for row in result.thresholds
        ],
        "clips": [asdict(clip) for clip in result.clips],
        "common_mode_observations": [asdict(row) for row in observations],
    }

    target = canonical_out if (canonical or args.allow_failed) else failed_out
    payload["artifact_role"] = "canonical" if canonical else "failed_debug"
    write_json_atomic(target, payload)
    manifest.record_output(target, display_path=display_path(target, args.repo_root))
    manifest.mark_finished()
    manifest_path = target.with_suffix(".manifest.json")
    manifest.write(manifest_path)

    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "git_dirty": manifest.git_dirty,
                "artifact_role": payload["artifact_role"],
                "design_complete": design_complete,
                "n_clips": result.n_clips,
                "n_participants": result.n_participants,
                "common_mode_mode": common_mode_mode,
                "n_retained_80": len(coverage.retained_clip_keys),
                "n_primary": len(coverage.primary_clip_keys),
                "actual_coverage": coverage.actual_coverage,
                "primary_coverage": coverage.primary_coverage,
                "coverage_shortfall": coverage.coverage_shortfall,
                "n_ess_excluded": len(coverage.ess_excluded_clip_keys),
                "n_common_mode_excluded": len(coverage.common_mode_excluded_clip_keys),
                "excluded_subjects": list(coverage.excluded_subjects),
                "unstable": coverage.unstable,
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0


def validate_source_artefact(
    parser: argparse.ArgumentParser,
    payload: dict,
    manifest: dict,
    path: Path,
    *,
    require_clean: bool = True,
) -> None:
    """Reject a source artefact that is not the frozen canonical reliability run."""

    if payload.get("artifact_role") != "canonical":
        parser.error(f"reliability artefact is not canonical: {path}")
    if payload.get("design_complete") is not True:
        parser.error(f"reliability artefact is not design-complete: {path}")
    if require_clean and payload.get("git_dirty") is not False:
        parser.error(f"reliability artefact was produced from a dirty tree: {path}")
    if payload.get("run_id") != manifest.get("run_id"):
        parser.error("reliability artefact run_id does not match its manifest")
    if payload.get("git_commit") != manifest.get("git_commit"):
        parser.error("reliability artefact git_commit does not match its manifest")
    if payload.get("config_sha256") != manifest.get("config_sha256"):
        parser.error("reliability artefact config hash does not match its manifest")
    if payload.get("uv_lock_sha256") != manifest.get("uv_lock_sha256"):
        parser.error("reliability artefact uv.lock hash does not match its manifest")
    if not payload.get("run_id"):
        parser.error("reliability artefact has no run_id")
    if not manifest.get("finished_at_utc"):
        parser.error("reliability manifest has no finished_at_utc")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        parser.error("reliability manifest has no outputs list")
    actual_sha256 = sha256_file(path)
    recorded = any(isinstance(row, dict) and row.get("sha256") == actual_sha256 for row in outputs)
    if not recorded:
        parser.error(f"reliability artefact SHA256 is not recorded in its manifest: {path}")


def index_pose_files(pose_root: Path) -> dict[str, Path]:
    """Map released pose file name to its path, rejecting duplicate names."""

    index: dict[str, Path] = {}
    duplicates: list[str] = []
    for path in sorted(pose_root.rglob("*.csv")):
        if path.name in index:
            duplicates.append(path.name)
            continue
        index[path.name] = path
    if duplicates:
        raise StageError(
            "fusion",
            f"duplicate pose file names under {pose_root}: {sorted(set(duplicates))[:3]}",
        )
    if not index:
        raise StageError("fusion", f"no pose CSV files under {pose_root}")
    return index


def validate_pose_identity(sequence: PoseSequence, prediction: ReliabilityPrediction) -> None:
    """Check that the pose file is the model-clip row the prediction names."""

    expected_key = clip_key(
        sequence.participant_id,
        sequence.camera_position,
        sequence.walking_direction,
        sequence.trial_index,
    )
    if sequence.participant_id != prediction.participant_id:
        raise StageError(
            "fusion",
            f"{sequence.source_path.name} participant does not match prediction "
            f"{prediction.participant_id}",
        )
    if sequence.model != prediction.model:
        raise StageError(
            "fusion",
            f"{sequence.source_path.name} model does not match prediction {prediction.model}",
        )
    if expected_key != prediction.clip_key:
        raise StageError(
            "fusion",
            f"{sequence.source_path.name} clip key {expected_key} does not match "
            f"prediction {prediction.clip_key}",
        )


if __name__ == "__main__":
    sys.exit(main())
