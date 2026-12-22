"""Run the TOAGA cross-camera transport experiment.

The reliability artefact supplies the four out-of-fold features and the Xsens
reference for every complete three-model clip. The fusion artefact supplies the
aggregated common-mode signals that were computed from the released pose CSVs.
The transport library re-fits the reliability model and the common-mode
thresholds on the source camera only, applies the frozen fusion and abstention
rules to the target camera, and reports T1-T3.

Usage:
    uv run gait transport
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
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    validate_source_artefact,
    write_json_atomic,
)
from gait_analysis.reliability import load_reliability_predictions
from gait_analysis.transport import (
    TransportConfig,
    build_transport_clips,
    build_transport_folds,
    evaluate_transport,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELIABILITY = REPO_ROOT / "results" / "reliability.json"
DEFAULT_FUSION = REPO_ROOT / "results" / "fusion.json"
DEFAULT_OUT = REPO_ROOT / "results" / "transport.json"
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
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--expected-participants", type=int, default=11)
    parser.add_argument("--expected-clips", type=int, default=88)
    parser.add_argument("--expected-clips-per-camera", type=int, default=44)
    parser.add_argument("--seed", type=int, default=20261117)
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
    if not args.fusion_results.is_file():
        parser.error(f"fusion artefact not found: {args.fusion_results}")
    reliability_manifest_path = args.reliability_manifest or args.reliability_results.with_suffix(
        ".manifest.json"
    )
    fusion_manifest_path = args.fusion_manifest or args.fusion_results.with_suffix(".manifest.json")
    for path, label in (
        (reliability_manifest_path, "reliability manifest"),
        (fusion_manifest_path, "fusion manifest"),
    ):
        if not path.is_file():
            parser.error(f"{label} not found: {path}")

    reliability_payload = json.loads(args.reliability_results.read_text(encoding="utf-8"))
    reliability_manifest = json.loads(reliability_manifest_path.read_text(encoding="utf-8"))
    fusion_payload = json.loads(args.fusion_results.read_text(encoding="utf-8"))
    fusion_manifest = json.loads(fusion_manifest_path.read_text(encoding="utf-8"))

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
    if problems:
        parser.error("; ".join(problems))
    source_reliability = fusion_payload.get("source_reliability")
    if not isinstance(source_reliability, dict):
        parser.error("fusion artefact has no source_reliability object")
    if source_reliability.get("sha256") != sha256_file(args.reliability_results):
        parser.error("fusion artefact was not built from the supplied reliability artefact")
    if source_reliability.get("run_id") != reliability_payload.get("run_id"):
        parser.error("fusion artefact reliability run_id does not match the supplied artefact")

    predictions = load_reliability_predictions(reliability_payload)
    transport_clips, excluded_incomplete = build_transport_clips(
        predictions,
        fusion_payload,
    )

    participants = sorted({row.participant_id for row in transport_clips})
    per_camera = Counter(row.camera_position for row in transport_clips)
    participants_complete = len(participants) == args.expected_participants
    clips_complete = len(transport_clips) == args.expected_clips
    cameras_complete = all(
        per_camera[camera] == args.expected_clips_per_camera for camera in ("top", "bottom")
    )
    design_complete = participants_complete and clips_complete and cameras_complete

    config = TransportConfig(bootstrap_seed=args.seed)
    if reliability_payload.get("config") != asdict(config.reliability):
        parser.error("transport reliability config does not match the source reliability artefact")
    if fusion_payload.get("config") != asdict(config.fusion):
        parser.error("transport fusion config does not match the source fusion artefact")
    folds = build_transport_folds(transport_clips, config)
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
            "transport": asdict(config),
            "design": {
                "expected_participants": args.expected_participants,
                "expected_clips": args.expected_clips,
                "expected_clips_per_camera": args.expected_clips_per_camera,
            },
        },
        input_paths=[
            args.reliability_results,
            reliability_manifest_path,
            args.fusion_results,
            fusion_manifest_path,
        ],
        seed=args.seed,
        repo_root=args.repo_root,
        ignore_paths=[*ignored_outputs, *ignored_paths],
        notes={
            "dataset": DATASET["id"],
            "dataset_doi": DATASET["doi"],
            "source_reliability": display_path(args.reliability_results, args.repo_root),
            "source_fusion": display_path(args.fusion_results, args.repo_root),
            "stage": "transport",
            "transport_folds": [
                {
                    "source_camera": fold.source_camera,
                    "target_camera": fold.target_camera,
                    "test_participant_id": fold.test_participant_id,
                    "train_participant_ids": list(fold.train_participant_ids),
                    "same_camera_train_participant_ids": list(
                        fold.same_camera_train_participant_ids
                    ),
                }
                for fold in folds
            ],
        },
    )

    report = evaluate_transport(transport_clips, run_id=manifest.run_id, config=config)
    canonical = design_complete and (not manifest.git_dirty or args.allow_dirty)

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
            "analysis_unit": "participant-level MAE; clip-level for coverage and ranking",
            "reference": "Xsens subject cadence in subject_xsens.csv",
        },
        "scope": {
            "camera_positions": ["top", "bottom"],
            "camera_view": "top/bottom dual-camera; cameras are not hardware-synchronised",
            "frame_rate_hz": 30,
            "calibration_status": "not_applicable",
            "calibration_note": (
                "cadence is a temporal measure; the released pose CSVs carry no "
                "camera calibration and no metric stride length is reported"
            ),
            "missing_data": {
                "n_fusion_clips": len(transport_clips) + len(excluded_incomplete),
                "n_complete_triples": len(transport_clips),
                "n_excluded_incomplete": len(excluded_incomplete),
                "complete_fraction": len(transport_clips)
                / max(1, len(transport_clips) + len(excluded_incomplete)),
            },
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
        "source_fusion": {
            "path": display_path(args.fusion_results, args.repo_root),
            "sha256": sha256_file(args.fusion_results),
            "manifest_path": display_path(fusion_manifest_path, args.repo_root),
            "manifest_sha256": sha256_file(fusion_manifest_path),
            "run_id": fusion_payload["run_id"],
            "git_commit": fusion_payload["git_commit"],
            "git_dirty": fusion_payload["git_dirty"],
            "artifact_role": fusion_payload["artifact_role"],
        },
        "design": {
            "expected_participants": args.expected_participants,
            "expected_clips": args.expected_clips,
            "expected_clips_per_camera": args.expected_clips_per_camera,
            "observed_participants": len(participants),
            "observed_clips": len(transport_clips),
            "observed_clips_per_camera": {
                "top": per_camera["top"],
                "bottom": per_camera["bottom"],
            },
            "excluded_incomplete_clip_keys": excluded_incomplete,
            "n_excluded_incomplete": len(excluded_incomplete),
            "participants_complete": participants_complete,
            "clips_complete": clips_complete,
            "cameras_complete": cameras_complete,
            "complete": design_complete,
        },
        "folds": [asdict(row) for row in report.folds],
        "clips": [asdict(row) for row in report.clips],
        "participants": [asdict(row) for row in report.participants],
        "coverage_80": asdict(report.coverage),
        "t1": asdict(report.t1),
        "t1_by_direction": [asdict(row) for row in report.t1_by_direction],
        "t2": asdict(report.t2),
        "t2_by_direction": [asdict(row) for row in report.t2_by_direction],
        "t3": asdict(report.t3),
        "t3_by_direction": [asdict(row) for row in report.t3_by_direction],
        "direction_counts": {
            direction: dict(counts) for direction, counts in report.direction_counts.items()
        },
        "design_warnings": list(report.design_warnings),
        "overall_transport_status": report.overall_status,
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
                "n_clips": len(transport_clips),
                "n_participants": len(participants),
                "n_folds": len(report.folds),
                "t1": {
                    "status": report.t1.status,
                    "spearman_rho": report.t1.spearman_rho,
                    "ci": [report.t1.ci_low, report.t1.ci_high],
                },
                "t2": {
                    "status": report.t2.status,
                    "retained": report.t2.n_retained,
                    "target": report.t2.target_retained,
                    "retained_participants": report.t2.n_retained_participants,
                    "primary_participants": report.t2.n_primary_participants,
                },
                "t3": {
                    "status": report.t3.status,
                    "median_delta_mae_steps_min": report.t3.median_delta_mae_steps_min,
                    "ci": [report.t3.ci_low_steps_min, report.t3.ci_high_steps_min],
                },
                "design_warnings": list(report.design_warnings),
                "overall_transport_status": report.overall_status,
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
