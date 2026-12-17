"""Train and evaluate the P2 reliability model on the frozen parity artefact.

The script reads the accepted clip rows from ``results/pipeline_parity.json``
instead of re-decoding 394 pose CSVs. The parity artefact already carries each
clip's cadence, ACF peak, confidence means, and missing-frame fractions, and its
own manifest pins the code commit and input hashes. The Xsens reference cadence
comes from the frozen pilot tables and is hashed here as an input.

The library owns feature extraction, LOSO folds, ridge fitting, and calibration;
this script only parses arguments, reads inputs, and writes the artefact.

Usage:
    uv run gait reliability \\
        --parity-results results/pipeline_parity.json \\
        --pilot-results /path/to/toaga/results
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
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.parity import load_parity_clips, load_pilot_reference
from gait_analysis.reliability import (
    ReliabilityConfig,
    build_features,
    evaluate,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = REPO_ROOT / "results" / "reliability.json"
DATASET = {
    "id": "TOAGA",
    "doi": "10.1038/s41597-022-01495-z",
    "reference_doi": "10.5281/zenodo.14039922",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parity-results", type=Path, required=True)
    parser.add_argument("--parity-manifest", type=Path, default=None)
    parser.add_argument("--pilot-results", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--expected-participants", type=int, default=11)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument(
        "--allow-failed",
        action="store_true",
        help="write a dirty-tree run to --out instead of the .failed artefact",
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

    for path in (args.parity_results, args.pilot_results):
        if not path.exists():
            parser.error(f"required input not found: {path}")
    parity_manifest_path = args.parity_manifest or args.parity_results.with_suffix(".manifest.json")
    if not parity_manifest_path.is_file():
        parser.error(f"parity manifest not found: {parity_manifest_path}")

    config = ReliabilityConfig()
    pilot_clip_csv = args.pilot_results / "sequence_features.csv"
    pilot_subject_csv = args.pilot_results / "subject_xsens.csv"
    pilot_excluded_csv = args.pilot_results / "excluded.csv"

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
            "reliability": config,
            "design": {"expected_participants": args.expected_participants},
        },
        input_paths=[
            args.parity_results,
            parity_manifest_path,
            pilot_clip_csv,
            pilot_subject_csv,
            pilot_excluded_csv,
        ],
        seed=args.seed,
        repo_root=args.repo_root,
        ignore_paths=[*ignored_outputs, *ignored_paths],
        notes={
            "dataset": DATASET["id"],
            "dataset_doi": DATASET["doi"],
            "source_parity": display_path(args.parity_results, args.repo_root),
            "pilot_results": display_path(args.pilot_results, args.repo_root),
            "stage": "reliability",
        },
    )

    parity_payload = json.loads(args.parity_results.read_text(encoding="utf-8"))
    parity_manifest = json.loads(parity_manifest_path.read_text(encoding="utf-8"))
    parity_run_id = str(parity_payload.get("run_id", ""))
    if not parity_run_id:
        parser.error(f"parity artefact has no run_id: {args.parity_results}")
    if parity_manifest.get("run_id") != parity_run_id:
        parser.error(
            "parity artefact run_id does not match its manifest: "
            f"{parity_run_id} vs {parity_manifest.get('run_id')}"
        )
    parity_commit = parity_payload.get("git_commit")
    if parity_manifest.get("git_commit") != parity_commit:
        parser.error(
            "parity artefact git_commit does not match its manifest: "
            f"{parity_commit} vs {parity_manifest.get('git_commit')}"
        )

    clips = load_parity_clips(parity_payload)
    pilot = load_pilot_reference(args.pilot_results)
    all_features = build_features(clips)
    features = [row for row in all_features if row.participant_id in pilot.xsens_cadence]
    missing_reference = sorted(
        {
            row.participant_id
            for row in all_features
            if row.participant_id not in pilot.xsens_cadence
        }
    )
    if not features:
        parser.error("no accepted clips for participants with an Xsens reference")

    report = evaluate(
        features,
        pilot.xsens_cadence,
        run_id=manifest.run_id,
        config=config,
    )
    design_complete = report.n_participants == args.expected_participants
    canonical = design_complete and (
        not manifest.git_dirty or args.allow_failed or args.allow_dirty
    )

    payload = {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": asdict(config),
        "config_sha256": manifest.config_sha256,
        "dataset": {**DATASET, "reference": "Xsens subject cadence in subject_xsens.csv"},
        "source_parity": {
            "path": display_path(args.parity_results, args.repo_root),
            "sha256": sha256_file(args.parity_results),
            "manifest_path": display_path(parity_manifest_path, args.repo_root),
            "manifest_sha256": sha256_file(parity_manifest_path),
            "run_id": parity_run_id,
            "git_commit": parity_commit,
            "git_dirty": parity_payload.get("git_dirty"),
        },
        "n_features_all": len(all_features),
        "n_features": len(features),
        "n_excluded_without_reference": len(all_features) - len(features),
        "participants_without_reference": missing_reference,
        "expected_participants": args.expected_participants,
        "design_complete": design_complete,
        "n_predictions": report.n_predictions,
        "n_participants": report.n_participants,
        "n_clips": report.n_clips,
        "overall_spearman": report.overall_spearman,
        "within_subject_spearman": report.within_subject_spearman,
        "g4_min_spearman": config.g4_min_spearman,
        "meets_g4": report.meets_g4,
        "flag_counts": dict(report.flag_counts),
        "predictions": [asdict(item) for item in report.predictions],
        "artifact_role": "canonical" if canonical else "failed_debug",
    }

    target = canonical_out if payload["artifact_role"] == "canonical" else failed_out
    write_json_atomic(target, payload)
    manifest.record_output(target, display_path=display_path(target, args.repo_root))
    manifest.mark_finished()
    manifest_path = target.with_suffix(".manifest.json")
    manifest.write(manifest_path)

    print(
        json.dumps(
            {
                "run_id": report.run_id,
                "git_dirty": manifest.git_dirty,
                "meets_g4": report.meets_g4,
                "overall_spearman": report.overall_spearman,
                "within_subject_spearman": report.within_subject_spearman,
                "n_predictions": report.n_predictions,
                "n_participants": report.n_participants,
                "design_complete": design_complete,
                "n_features": len(features),
                "flag_counts": dict(report.flag_counts),
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
