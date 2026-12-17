"""Run the camera- and direction-stratified accuracy analysis.

The script rebuilds the complete-case evaluation units from the canonical
reliability and fusion artefacts, joins the internal artefact as a provenance
check, and reports every camera x direction cell plus both marginals. All
intervals are participant-clustered; a cell with one participant stays
descriptive and a cell with no clips stays ``not_estimable``.

Usage:
    uv run gait camera-stratified
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.evaluation import (
    METHOD_CODES,
    METHOD_DEFINITIONS,
    EvaluationConfig,
    build_units,
    load_fusion_clips,
)
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    source_artefact_record,
    validate_source_artefact,
    write_json_atomic,
)
from gait_analysis.reliability import load_reliability_predictions
from gait_analysis.stratified import (
    CAMERA_POSITIONS,
    WALKING_DIRECTIONS,
    compare_overall_to_internal,
    stratify_units,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELIABILITY = REPO_ROOT / "results" / "reliability.json"
DEFAULT_FUSION = REPO_ROOT / "results" / "fusion.json"
DEFAULT_INTERNAL = REPO_ROOT / "results" / "internal.json"
DEFAULT_OUT = REPO_ROOT / "results" / "camera_stratified.json"
DATASET = {
    "id": "TOAGA",
    "doi": "10.1038/s41597-022-01495-z",
    "reference_doi": "10.5281/zenodo.14039922",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reliability-results", type=Path, default=DEFAULT_RELIABILITY)
    parser.add_argument("--reliability-manifest", type=Path, default=None)
    parser.add_argument("--fusion-results", type=Path, default=DEFAULT_FUSION)
    parser.add_argument("--fusion-manifest", type=Path, default=None)
    parser.add_argument("--internal-results", type=Path, default=DEFAULT_INTERNAL)
    parser.add_argument("--internal-manifest", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--expected-participants", type=int, default=11)
    parser.add_argument("--expected-clips", type=int, default=88)
    parser.add_argument("--expected-clips-per-camera", type=int, default=44)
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

    for path, label in (
        (args.reliability_results, "reliability artefact"),
        (args.fusion_results, "fusion artefact"),
        (args.internal_results, "internal artefact"),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")
    reliability_manifest_path = args.reliability_manifest or args.reliability_results.with_suffix(
        ".manifest.json"
    )
    fusion_manifest_path = args.fusion_manifest or args.fusion_results.with_suffix(".manifest.json")
    internal_manifest_path = args.internal_manifest or args.internal_results.with_suffix(
        ".manifest.json"
    )
    for path, label in (
        (reliability_manifest_path, "reliability manifest"),
        (fusion_manifest_path, "fusion manifest"),
        (internal_manifest_path, "internal manifest"),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")

    reliability_payload = json.loads(args.reliability_results.read_text(encoding="utf-8"))
    reliability_manifest = json.loads(reliability_manifest_path.read_text(encoding="utf-8"))
    fusion_payload = json.loads(args.fusion_results.read_text(encoding="utf-8"))
    fusion_manifest = json.loads(fusion_manifest_path.read_text(encoding="utf-8"))
    internal_payload = json.loads(args.internal_results.read_text(encoding="utf-8"))
    internal_manifest = json.loads(internal_manifest_path.read_text(encoding="utf-8"))

    problems = validate_source_artefact(
        reliability_payload,
        reliability_manifest,
        args.reliability_results,
        label="reliability",
        design_complete=reliability_payload.get("design_complete") is True,
        require_clean=not args.allow_dirty,
    )
    fusion_design = fusion_payload.get("design")
    problems += validate_source_artefact(
        fusion_payload,
        fusion_manifest,
        args.fusion_results,
        label="fusion",
        design_complete=(isinstance(fusion_design, dict) and fusion_design.get("complete") is True),
        require_clean=not args.allow_dirty,
    )
    internal_design = internal_payload.get("design")
    problems += validate_source_artefact(
        internal_payload,
        internal_manifest,
        args.internal_results,
        label="internal",
        design_complete=(
            isinstance(internal_design, dict) and internal_design.get("complete") is True
        ),
        require_clean=not args.allow_dirty,
    )
    if problems:
        parser.error("; ".join(problems))

    fusion_reliability = fusion_payload.get("source_reliability")
    if not isinstance(fusion_reliability, dict):
        parser.error("fusion artefact has no source_reliability block")
    if fusion_reliability.get("sha256") != sha256_file(args.reliability_results):
        parser.error("fusion artefact was not built from the supplied reliability artefact")
    if fusion_reliability.get("run_id") != reliability_payload.get("run_id"):
        parser.error("fusion artefact reliability run_id does not match the supplied artefact")

    link = internal_payload.get("source_reliability")
    if not isinstance(link, dict):
        parser.error("internal artefact has no source_reliability block")
    if link.get("sha256") != sha256_file(args.reliability_results):
        parser.error("internal artefact was not built from the supplied reliability artefact")
    if link.get("run_id") != reliability_payload.get("run_id"):
        parser.error("internal reliability run_id does not match the supplied artefact")
    fusion_link = internal_payload.get("source_fusion")
    if not isinstance(fusion_link, dict):
        parser.error("internal artefact has no source_fusion block")
    if fusion_link.get("sha256") != sha256_file(args.fusion_results):
        parser.error("internal artefact was not built from the supplied fusion artefact")
    if fusion_link.get("run_id") != fusion_payload.get("run_id"):
        parser.error("internal fusion run_id does not match the supplied artefact")

    config = EvaluationConfig(bootstrap_seed=args.seed)
    predictions = load_reliability_predictions(reliability_payload)
    clips = load_fusion_clips(fusion_payload)
    units, confidence = build_units(clips, predictions, config)
    expected_keys = set(internal_payload.get("complete_case_clip_keys") or [])
    if expected_keys != {unit.clip_key for unit in units}:
        parser.error("internal complete-case clip set does not match the rebuilt units")

    report = stratify_units(units, config)
    participants = sorted({unit.participant_id for unit in units})
    n_clips_all = internal_payload.get("n_clips_all")
    if isinstance(n_clips_all, bool) or not isinstance(n_clips_all, int):
        parser.error("internal artefact has no integer n_clips_all")
    if n_clips_all != len(clips):
        parser.error(f"internal n_clips_all={n_clips_all} does not match {len(clips)} fusion clips")
    if len(units) > n_clips_all:
        parser.error("complete-case units exceed the total clip count")
    parity = compare_overall_to_internal(report.overall, internal_payload)
    if not parity.match:
        parser.error("; ".join(parity.errors))
    per_camera = {
        cell.camera_position: cell.n_clips
        for cell in report.camera_marginals
        if cell.camera_position is not None
    }
    per_direction = {
        cell.walking_direction: cell.n_clips
        for cell in report.direction_marginals
        if cell.walking_direction is not None
    }
    per_cell = {cell.cell_id: cell.n_clips for cell in report.cells}
    participants_complete = len(participants) == args.expected_participants
    clips_complete = len(units) == args.expected_clips
    per_camera_complete = all(
        per_camera[camera] == args.expected_clips_per_camera for camera in CAMERA_POSITIONS
    )
    cells_complete = not report.missing_cells
    cells_estimable = report.estimable
    design_complete = (
        participants_complete
        and clips_complete
        and per_camera_complete
        and cells_complete
        and cells_estimable
    )

    canonical_out = Path(args.out)
    failed_out = canonical_out.with_name(f"{canonical_out.stem}.failed{canonical_out.suffix}")
    ignored_outputs = [
        canonical_out,
        failed_out,
        canonical_out.with_suffix(".manifest.json"),
        failed_out.with_suffix(".manifest.json"),
    ]
    run_config = {
        "evaluation": asdict(config),
        "design": {
            "expected_participants": args.expected_participants,
            "expected_clips": args.expected_clips,
            "expected_clips_per_camera": args.expected_clips_per_camera,
        },
    }
    manifest = new_run_manifest(
        config=run_config,
        input_paths=[
            args.reliability_results,
            reliability_manifest_path,
            args.fusion_results,
            fusion_manifest_path,
            args.internal_results,
            internal_manifest_path,
        ],
        seed=args.seed,
        repo_root=args.repo_root,
        ignore_paths=[*ignored_outputs, *ignored_paths],
        notes={
            "dataset": DATASET["id"],
            "dataset_doi": DATASET["doi"],
            "source_reliability": display_path(args.reliability_results, args.repo_root),
            "source_fusion": display_path(args.fusion_results, args.repo_root),
            "source_internal": display_path(args.internal_results, args.repo_root),
            "stage": "camera_stratified",
        },
    )
    canonical = design_complete and (not manifest.git_dirty or args.allow_dirty)

    payload = {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": run_config,
        "evaluation_config": asdict(config),
        "config_sha256": manifest.config_sha256,
        "dataset": {
            **DATASET,
            "analysis_unit": "complete-case unique clip, aggregated to participant median",
            "subject_aggregation": "median of clip cadences within subject and cell",
            "reference": "Xsens subject cadence in subject_xsens.csv",
        },
        "scope": {
            "analysis_role": "secondary_descriptive",
            "claim_scope": {
                "supported": (
                    "secondary camera x direction breakdown of complete-case cadence error"
                ),
                "not_supported": (
                    "confirmatory G1-G4 claims, cross-camera transport, external validation, "
                    "or clinical use"
                ),
            },
            "camera_positions": list(CAMERA_POSITIONS),
            "walking_directions": list(WALKING_DIRECTIONS),
            "camera_view": "top/bottom dual-camera; cameras are not hardware-synchronised",
            "frame_rate_hz": 30,
            "calibration_status": "not_applicable",
            "calibration_note": (
                "cadence is a temporal measure; the released pose CSVs carry no "
                "camera calibration and no metric stride length is reported"
            ),
            "missing_data": {
                "n_clips_all": internal_payload.get("n_clips_all"),
                "n_complete_case_clips": len(units),
                "n_complete_case_participants": len(participants),
                "n_incomplete_clips": int(internal_payload.get("n_clips_all") or 0) - len(units),
            },
        },
        "source_reliability": source_artefact_record(
            args.reliability_results,
            reliability_manifest_path,
            reliability_payload,
            args.repo_root,
        ),
        "source_fusion": source_artefact_record(
            args.fusion_results,
            fusion_manifest_path,
            fusion_payload,
            args.repo_root,
        ),
        "source_internal": source_artefact_record(
            args.internal_results,
            internal_manifest_path,
            internal_payload,
            args.repo_root,
        ),
        "methods": [
            {
                "code": code,
                "label": METHOD_DEFINITIONS[code][0],
                "description": METHOD_DEFINITIONS[code][1],
            }
            for code in METHOD_CODES
        ],
        "oracle_policy": "Oracle is an upper bound and is excluded from method ranking.",
        "bootstrap": {
            "method": "participant-clustered percentile bootstrap within each cell",
            "replicates": config.bootstrap_replicates,
            "seed": config.bootstrap_seed,
            "confidence": config.bootstrap_confidence,
        },
        "design": {
            "expected_participants": args.expected_participants,
            "expected_clips": args.expected_clips,
            "expected_clips_per_camera": args.expected_clips_per_camera,
            "observed_participants": len(participants),
            "observed_clips": len(units),
            "observed_clips_per_camera": {
                camera: per_camera[camera] for camera in CAMERA_POSITIONS
            },
            "observed_clips_per_direction": {
                direction: per_direction[direction] for direction in WALKING_DIRECTIONS
            },
            "observed_clips_per_cell": per_cell,
            "n_equal_weight_confidence_fallbacks": confidence.n_equal_weight_fallback,
            "participants_complete": participants_complete,
            "clips_complete": clips_complete,
            "per_camera_complete": per_camera_complete,
            "cells_complete": cells_complete,
            "cells_estimable": cells_estimable,
            "complete": design_complete,
        },
        "strata": [asdict(cell) for cell in report.cells],
        "camera_marginals": [asdict(cell) for cell in report.camera_marginals],
        "direction_marginals": [asdict(cell) for cell in report.direction_marginals],
        "overall": asdict(report.overall),
        "missing_cells": list(report.missing_cells),
        "internal_parity": asdict(parity),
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
                "n_clips": len(units),
                "n_participants": len(participants),
                "missing_cells": list(report.missing_cells),
                "internal_parity_match": parity.match,
                "cell_mae": {
                    cell.cell_id: {
                        row.method: row.mae_steps_min
                        for row in cell.methods
                        if row.method != "Oracle"
                    }
                    for cell in report.cells
                },
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
