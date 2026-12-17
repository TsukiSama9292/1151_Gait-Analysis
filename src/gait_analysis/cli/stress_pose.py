"""Run the pose-level stress test on the TOAGA reliability clip set.

Every condition re-runs ingestion, preprocessing, event detection, the LOSO
reliability model, fusion, and the internal evaluation on the same 287
model-clip rows, so a clean condition reproduces the canonical internal run and
each perturbation is compared against an explicit paired control. The run is
descriptive: it reports sensitivity and ranking stability without a success
gate.

The library owns every perturbation and metric. This script resolves paths,
validates provenance, checks clean parity against the canonical internal
artefact, and writes the result JSON plus manifest.

Usage:
    uv run gait stress \\
        --pose-root "/path/to/toaga/pose/Pose Tracking"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.errors import StageError
from gait_analysis.evaluation import EvaluationConfig
from gait_analysis.events import clip_key
from gait_analysis.fusion import FusionConfig
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.pose import PoseSequence, load_pose_csv
from gait_analysis.reliability import (
    ReliabilityConfig,
    ReliabilityPrediction,
    load_reliability_predictions,
)
from gait_analysis.stress import (
    RANKING_POLICY,
    ConditionSummary,
    StressConfig,
    compare_clean_to_internal,
    default_conditions,
    evaluate_stress,
    top_ranked_methods,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELIABILITY = REPO_ROOT / "results" / "reliability.json"
DEFAULT_INTERNAL = REPO_ROOT / "results" / "internal.json"
DEFAULT_OUT = REPO_ROOT / "results" / "stress_pose.json"
DATASET = {
    "id": "TOAGA",
    "doi": "10.1038/s41597-022-01495-z",
    "reference_doi": "10.5281/zenodo.14039922",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reliability-results", type=Path, default=DEFAULT_RELIABILITY)
    parser.add_argument("--reliability-manifest", type=Path, default=None)
    parser.add_argument("--internal-results", type=Path, default=DEFAULT_INTERNAL)
    parser.add_argument("--internal-manifest", type=Path, default=None)
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--expected-participants", type=int, default=11)
    parser.add_argument("--expected-clips", type=int, default=100)
    parser.add_argument("--expected-model-clip-rows", type=int, default=287)
    parser.add_argument("--expected-complete-case-clips", type=int, default=88)
    parser.add_argument("--expected-conditions", type=int, default=35)
    parser.add_argument("--parity-tolerance-steps-min", type=float, default=1e-9)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument(
        "--allow-failed",
        action="store_true",
        help=(
            "exit 0 when the run is not canonical; a failed run is always "
            "written to the .failed artefact and never to the canonical path"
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

    for path, label in (
        (args.reliability_results, "reliability artefact"),
        (args.internal_results, "internal artefact"),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")
    if not args.pose_root.is_dir():
        parser.error(f"pose root not found: {args.pose_root}")
    reliability_manifest_path = args.reliability_manifest or args.reliability_results.with_suffix(
        ".manifest.json"
    )
    internal_manifest_path = args.internal_manifest or args.internal_results.with_suffix(
        ".manifest.json"
    )
    for path, label in (
        (reliability_manifest_path, "reliability manifest"),
        (internal_manifest_path, "internal manifest"),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")

    config = StressConfig(seed=args.seed)
    reliability_payload = json.loads(args.reliability_results.read_text(encoding="utf-8"))
    reliability_manifest = json.loads(reliability_manifest_path.read_text(encoding="utf-8"))
    internal_payload = json.loads(args.internal_results.read_text(encoding="utf-8"))
    internal_manifest = json.loads(internal_manifest_path.read_text(encoding="utf-8"))
    validate_source_artefact(
        parser,
        reliability_payload,
        reliability_manifest,
        args.reliability_results,
        label="reliability",
        design_complete=reliability_payload.get("design_complete") is True,
        require_clean=not args.allow_dirty,
    )
    internal_design = internal_payload.get("design")
    validate_source_artefact(
        parser,
        internal_payload,
        internal_manifest,
        args.internal_results,
        label="internal",
        design_complete=(
            isinstance(internal_design, dict) and internal_design.get("complete") is True
        ),
        require_clean=not args.allow_dirty,
    )
    validate_internal_reliability_link(
        parser,
        internal_payload,
        reliability_payload,
        reliability_sha256=sha256_file(args.reliability_results),
        reliability_manifest_sha256=sha256_file(reliability_manifest_path),
        allow_dirty=args.allow_dirty,
    )
    predictions = load_reliability_predictions(reliability_payload)
    clip_ids = sorted({row.clip_id for row in predictions})
    if len(clip_ids) != len(predictions):
        raise StageError("stress", "reliability predictions contain duplicate clip_id rows")
    reference_cadence = {row.participant_id: row.reference_cadence_steps_min for row in predictions}

    pose_index = index_pose_files(args.pose_root)
    missing = [clip_id for clip_id in clip_ids if clip_id not in pose_index]
    if missing:
        raise StageError(
            "stress",
            f"pose files missing for {len(missing)} clips, first: {missing[:3]}",
        )
    pose_paths = [pose_index[clip_id] for clip_id in clip_ids]
    predictions_by_clip_id = {row.clip_id: row for row in predictions}

    sequences: dict[str, PoseSequence] = {}
    for clip_id in clip_ids:
        sequence = load_pose_csv(pose_index[clip_id])
        validate_pose_identity(sequence, predictions_by_clip_id[clip_id])
        sequences[clip_id] = sequence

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
            "stress": asdict(config),
            "reliability": asdict(ReliabilityConfig()),
            "fusion": asdict(FusionConfig()),
            "evaluation": asdict(EvaluationConfig()),
            "ranking": RANKING_POLICY,
            "design": {
                "expected_participants": args.expected_participants,
                "expected_clips": args.expected_clips,
                "expected_model_clip_rows": args.expected_model_clip_rows,
                "expected_complete_case_clips": args.expected_complete_case_clips,
                "expected_conditions": args.expected_conditions,
                "parity_tolerance_steps_min": args.parity_tolerance_steps_min,
            },
        },
        input_paths=[
            args.reliability_results,
            reliability_manifest_path,
            args.internal_results,
            internal_manifest_path,
            *pose_paths,
        ],
        seed=args.seed,
        repo_root=args.repo_root,
        ignore_paths=[*ignored_outputs, *ignored_paths],
        notes={
            "dataset": DATASET["id"],
            "dataset_doi": DATASET["doi"],
            "source_reliability": display_path(args.reliability_results, args.repo_root),
            "source_internal": display_path(args.internal_results, args.repo_root),
            "pose_root": display_path(args.pose_root, args.repo_root),
            "stage": "stress",
        },
    )

    conditions = default_conditions(config)
    report = evaluate_stress(
        sequences,
        reference_cadence,
        conditions=conditions,
        config=config,
    )
    by_id = {condition.condition_id: condition for condition in report.conditions}
    clean = by_id["clean_full"]
    clean_parity = compare_clean_to_internal(
        clean,
        internal_payload,
        tolerance=args.parity_tolerance_steps_min,
        source=display_path(args.internal_results, args.repo_root),
    )

    participants_complete = report.n_participants == args.expected_participants
    clips_complete = report.n_unique_clips == args.expected_clips
    model_rows_complete = report.n_clips_total == args.expected_model_clip_rows
    conditions_complete = len(report.conditions) == args.expected_conditions
    condition_rows_complete = all(
        condition.n_clips_total == args.expected_model_clip_rows for condition in report.conditions
    )
    clean_accepted_complete = clean.n_clips_accepted == args.expected_model_clip_rows
    clean_complete_case = clean.n_complete_case_clips == args.expected_complete_case_clips
    clean_subjects_complete = clean.n_complete_case_subjects == args.expected_participants
    clean_fusion_complete = clean.n_fusion_clips == args.expected_clips
    clean_is_reference = clean.control_id is None and clean.vs_control is None
    design_complete = all(
        [
            participants_complete,
            clips_complete,
            model_rows_complete,
            conditions_complete,
            condition_rows_complete,
            clean_accepted_complete,
            clean_complete_case,
            clean_subjects_complete,
            clean_fusion_complete,
            clean_is_reference,
        ]
    )
    canonical = (
        design_complete and clean_parity["match"] and (not manifest.git_dirty or args.allow_dirty)
    )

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
            "analysis_unit": "model-clip row for cadence, unique clip for fusion",
            "subject_aggregation": "median of clip cadences within subject",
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
        "source_internal": {
            "path": display_path(args.internal_results, args.repo_root),
            "sha256": sha256_file(args.internal_results),
            "manifest_path": display_path(internal_manifest_path, args.repo_root),
            "manifest_sha256": sha256_file(internal_manifest_path),
            "run_id": internal_payload["run_id"],
            "git_commit": internal_payload["git_commit"],
            "git_dirty": internal_payload["git_dirty"],
            "artifact_role": internal_payload["artifact_role"],
        },
        "pose_corpus": {
            "root": display_path(args.pose_root, args.repo_root),
            "n_files": len(pose_paths),
            "name_sha256": _name_digest(pose_paths),
            "content_sha256": _content_digest(pose_paths),
        },
        "ranking_policy": RANKING_POLICY,
        "design": {
            "expected_participants": args.expected_participants,
            "expected_clips": args.expected_clips,
            "expected_model_clip_rows": args.expected_model_clip_rows,
            "expected_complete_case_clips": args.expected_complete_case_clips,
            "expected_conditions": args.expected_conditions,
            "observed_participants": report.n_participants,
            "observed_clips": report.n_unique_clips,
            "observed_model_clip_rows": report.n_clips_total,
            "observed_conditions": len(report.conditions),
            "clean_accepted_model_clip_rows": clean.n_clips_accepted,
            "clean_fusion_clips": clean.n_fusion_clips,
            "clean_complete_case_clips": clean.n_complete_case_clips,
            "clean_complete_case_subjects": clean.n_complete_case_subjects,
            "participants_complete": participants_complete,
            "clips_complete": clips_complete,
            "model_clip_rows_complete": model_rows_complete,
            "conditions_complete": conditions_complete,
            "condition_clip_totals_complete": condition_rows_complete,
            "clean_accepted_complete": clean_accepted_complete,
            "clean_complete_case": clean_complete_case,
            "clean_subjects_complete": clean_subjects_complete,
            "clean_fusion_complete": clean_fusion_complete,
            "clean_is_reference": clean_is_reference,
            "complete": design_complete,
        },
        "clean_parity": clean_parity,
        "n_conditions": len(report.conditions),
        "reference_cadence_steps_min": dict(report.reference_cadence_steps_min),
        "conditions": [asdict(condition) for condition in report.conditions],
    }

    target = resolve_output_target(canonical_out, canonical=canonical)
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
                "clean_parity_match": clean_parity["match"],
                "max_abs_clean_parity_mae_delta": clean_parity["max_abs_mae_delta_steps_min"],
                "n_conditions": len(report.conditions),
                "clean_p2_mae": _method_mae(clean, "P2"),
                "clean_ranking": list(clean.ranking),
                "conditions": [
                    {
                        "condition_id": condition.condition_id,
                        "p2_mae": _method_mae(condition, "P2"),
                        "p2_mae_delta_unpaired": _method_change(condition, "P2"),
                        "p2_paired_mae_delta": _method_paired_change(condition, "P2"),
                        "top_methods": (
                            list(condition.vs_control.condition_top_methods)
                            if condition.vs_control is not None
                            else list(top_ranked_methods(condition))
                        ),
                        "top_method_changed": (
                            condition.vs_control.top_method_changed
                            if condition.vs_control is not None
                            else None
                        ),
                    }
                    for condition in report.conditions
                ],
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0 if (canonical or args.allow_failed) else 1


def resolve_output_target(canonical_out: Path, *, canonical: bool) -> Path:
    """Choose the write target; a non-canonical run never writes the canonical path."""

    if canonical:
        return canonical_out
    return canonical_out.with_name(f"{canonical_out.stem}.failed{canonical_out.suffix}")


def validate_internal_reliability_link(
    parser: argparse.ArgumentParser,
    internal_payload: dict,
    reliability_payload: dict,
    *,
    reliability_sha256: str,
    reliability_manifest_sha256: str,
    allow_dirty: bool = False,
) -> None:
    """Require the internal run to name the supplied reliability artefact.

    The internal artefact is not an independent source: it must have been built
    from exactly the reliability file this stress run consumes. Matching only
    the internal file hash would let a stale reliability artefact feed a fresh
    internal run unnoticed.
    """

    link = internal_payload.get("source_reliability")
    if not isinstance(link, dict):
        parser.error("internal artefact has no source_reliability block")
    if link.get("sha256") != reliability_sha256:
        parser.error(
            "internal source_reliability SHA256 does not match the supplied reliability file"
        )
    if link.get("manifest_sha256") != reliability_manifest_sha256:
        parser.error(
            "internal source_reliability manifest SHA256 does not match "
            "the supplied reliability manifest"
        )
    if link.get("run_id") != reliability_payload.get("run_id"):
        parser.error(
            "internal source_reliability run_id does not match the supplied reliability run"
        )
    if link.get("artifact_role") != "canonical" or (
        link.get("git_dirty") is not False and not allow_dirty
    ):
        parser.error("internal source_reliability is not a clean canonical run")


def _method_mae(condition: ConditionSummary, method: str) -> float | None:
    for row in condition.methods:
        if row.method == method:
            return row.mae_steps_min
    return None


def _method_change(condition: ConditionSummary, method: str) -> float | None:
    if condition.vs_control is None:
        return None
    for row in condition.vs_control.method_changes:
        if row.method == method:
            return row.mae_delta_unpaired_steps_min
    return None


def _method_paired_change(condition: ConditionSummary, method: str) -> float | None:
    if condition.vs_control is None:
        return None
    for row in condition.vs_control.method_changes:
        if row.method == method:
            return row.paired_subject_mae_delta_steps_min
    return None


def _name_digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _content_digest(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def validate_source_artefact(
    parser: argparse.ArgumentParser,
    payload: dict,
    manifest: dict,
    path: Path,
    *,
    label: str,
    design_complete: bool,
    require_clean: bool = True,
) -> None:
    """Reject a source artefact that is not a finished canonical run."""

    if payload.get("artifact_role") != "canonical":
        parser.error(f"{label} artefact is not canonical: {path}")
    if not design_complete:
        parser.error(f"{label} artefact is not design-complete: {path}")
    if require_clean and payload.get("git_dirty") is not False:
        parser.error(f"{label} artefact was produced from a dirty tree: {path}")
    if payload.get("run_id") != manifest.get("run_id"):
        parser.error(f"{label} artefact run_id does not match its manifest")
    if payload.get("git_commit") != manifest.get("git_commit"):
        parser.error(f"{label} artefact git_commit does not match its manifest")
    if payload.get("config_sha256") != manifest.get("config_sha256"):
        parser.error(f"{label} artefact config hash does not match its manifest")
    if payload.get("uv_lock_sha256") != manifest.get("uv_lock_sha256"):
        parser.error(f"{label} artefact uv.lock hash does not match its manifest")
    if not payload.get("run_id"):
        parser.error(f"{label} artefact has no run_id")
    if not manifest.get("finished_at_utc"):
        parser.error(f"{label} manifest has no finished_at_utc")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        parser.error(f"{label} manifest has no outputs list")
    actual_sha256 = sha256_file(path)
    recorded = any(isinstance(row, dict) and row.get("sha256") == actual_sha256 for row in outputs)
    if not recorded:
        parser.error(f"{label} artefact SHA256 is not recorded in its manifest: {path}")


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
            "stress",
            f"duplicate pose file names under {pose_root}: {sorted(set(duplicates))[:3]}",
        )
    if not index:
        raise StageError("stress", f"no pose CSV files under {pose_root}")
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
            "stress",
            f"{sequence.source_path.name} participant does not match prediction "
            f"{prediction.participant_id}",
        )
    if sequence.model != prediction.model:
        raise StageError(
            "stress",
            f"{sequence.source_path.name} model does not match prediction {prediction.model}",
        )
    if expected_key != prediction.clip_key:
        raise StageError(
            "stress",
            f"{sequence.source_path.name} clip key {expected_key} does not match "
            f"prediction {prediction.clip_key}",
        )


if __name__ == "__main__":
    sys.exit(main())
