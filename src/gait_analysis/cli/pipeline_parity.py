"""Run the TOAGA events -> cadence pipeline and reconcile it with the pilot.

The script reads every released TOAGA pose CSV, runs the library ingest,
preprocess, event, and cadence stages, aggregates subject-level cadence per
model, and writes ``results/pipeline_parity.json``. The pilot CSVs under
``<toaga-root>/results`` are frozen reference inputs: they are parsed and
validated here, hashed into the manifest, and reconciled by
``gait_analysis.parity.build_report``.

The script is I/O only: argument parsing, dataset reading, hashing, and writing
the artefact. Every pass rule lives in the library.

Usage:
    uv run gait parity --toaga-root /path/to/toaga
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
from gait_analysis.events import (
    ClipCadence,
    EventConfig,
    aggregate_subject_cadence,
    detect_gait_events,
    summarize_clip,
)
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.parity import (
    ParityTolerances,
    StageFailure,
    build_report,
    clip_counts,
    load_pilot_reference,
)
from gait_analysis.pose import IngestConfig, load_pose_csv
from gait_analysis.preprocessing import PreprocessConfig, preprocess

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUT = REPO_ROOT / "results" / "pipeline_parity.json"
DATASET = {
    "id": "TOAGA",
    "doi": "10.1038/s41597-022-01495-z",
    "reference_doi": "10.5281/zenodo.14039922",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toaga-root", type=Path, required=True)
    parser.add_argument("--pilot-results", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument(
        "--allow-failed",
        action="store_true",
        help="write a failed run to --out instead of the .failed artefact",
    )
    add_ignore_dirty_path_argument(parser)
    args = parser.parse_args(argv)
    ignored_paths = parse_ignore_dirty_paths(
        parser,
        args.ignore_dirty_path,
        repo_root=args.repo_root,
        results_dir=Path(args.out).resolve().parent,
    )

    pose_root = args.toaga_root / "pose" / "Pose Tracking"
    pilot_dir = args.pilot_results or args.toaga_root / "results"
    for path in (pose_root, pilot_dir):
        if not path.exists():
            parser.error(f"required input not found: {path}")

    pose_paths = sorted(pose_root.glob("*/*/*.csv"))
    if not pose_paths:
        parser.error(f"no pose CSVs under {pose_root}")

    ingest_config = IngestConfig()
    preprocess_config = PreprocessConfig()
    event_config = EventConfig()
    # The frozen TOAGA pilot has 11 Xsens participants × 3 pose models.
    tolerances = ParityTolerances(expected_comparable_subjects=33)
    pilot_clip_csv = pilot_dir / "sequence_features.csv"
    pilot_subject_csv = pilot_dir / "subject_xsens.csv"
    pilot_excluded_csv = pilot_dir / "excluded.csv"

    # The manifest is created before any stage runs so ``created_at_utc`` and
    # the clean-tree flag describe the start of the run, not the writing of its
    # output. The run's own artefact paths are excluded from the clean-tree
    # check; otherwise a rerun could never pass because it is about to rewrite
    # them.
    canonical_out = Path(args.out)
    failed_out = canonical_out.with_name(f"{canonical_out.stem}.failed{canonical_out.suffix}")
    ignored_outputs = [
        canonical_out,
        failed_out,
        canonical_out.with_suffix(".manifest.json"),
        failed_out.with_suffix(".manifest.json"),
    ]
    n_pose_files, corpus_sha256 = corpus_digest(pose_paths)
    manifest = new_run_manifest(
        config={
            "ingest": ingest_config,
            "preprocess": preprocess_config,
            "events": event_config,
            "parity": tolerances,
        },
        input_paths=[pilot_clip_csv, pilot_subject_csv, pilot_excluded_csv],
        seed=args.seed,
        repo_root=args.repo_root,
        ignore_paths=[*ignored_outputs, *ignored_paths],
        notes={
            "dataset": DATASET["id"],
            "dataset_doi": DATASET["doi"],
            "pose_root": "pose/Pose Tracking",
            "n_pose_files": n_pose_files,
            "corpus_sha256": corpus_sha256,
            "corpus_hash_method": "sha256 over sorted (file name, file sha256) pairs",
            "pilot_results": display_path(pilot_dir, args.repo_root),
            "stage": "ingest+preprocess+events+cadence",
        },
    )

    clips, failures = run_pipeline(
        pose_paths,
        ingest_config,
        preprocess_config,
        event_config,
    )
    subjects = aggregate_subject_cadence(clips)
    pilot = load_pilot_reference(pilot_dir)
    report = build_report(
        run_id=manifest.run_id,
        clips=clips,
        subjects=subjects,
        pilot=pilot,
        failures=failures,
        pose_file_names=[path.name for path in pose_paths],
        git_dirty=manifest.git_dirty,
        tolerances=tolerances,
    )

    payload = {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": {
            "ingest": asdict(ingest_config),
            "preprocess": asdict(preprocess_config),
            "events": asdict(event_config),
            "parity": asdict(report.tolerances),
        },
        "config_sha256": manifest.config_sha256,
        "packages": manifest.packages,
        "dataset": {
            **DATASET,
            "pose_root": "pose/Pose Tracking",
            "n_pose_files": n_pose_files,
            "corpus_sha256": corpus_sha256,
        },
        "reference": {
            "pilot_clip_csv": pilot_clip_csv.name,
            "pilot_clip_csv_sha256": sha256_file(pilot_clip_csv),
            "pilot_subject_csv": pilot_subject_csv.name,
            "pilot_subject_csv_sha256": sha256_file(pilot_subject_csv),
            "pilot_excluded_csv": pilot_excluded_csv.name,
            "pilot_excluded_csv_sha256": sha256_file(pilot_excluded_csv),
        },
        "pipeline_clip_counts": clip_counts(clips),
        "pilot_clip_counts": dict(pilot.clip_counts),
        **asdict(report),
        "artifact_role": "canonical" if report.passed or args.allow_failed else "failed_debug",
        "passed": report.passed,
    }

    out_path = canonical_out if report.passed or args.allow_failed else failed_out
    write_json_atomic(out_path, payload)
    manifest.record_output(out_path, display_path=display_path(out_path, args.repo_root))
    manifest.mark_finished()
    manifest.write(out_path.with_suffix(".manifest.json"))

    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "passed": report.passed,
                "checks": report.checks.as_dict(),
                "pipeline_clip_counts": clip_counts(clips),
                "pilot_clip_counts": dict(pilot.clip_counts),
                "subject_mae": {row.model: row.mae_steps_min for row in report.subject_mae},
                "pilot_subject_mae": {
                    row.model: row.mae_steps_min for row in report.pilot_subject_mae
                },
                "n_excluded": len(report.excluded),
                "n_failures": len(failures),
                "n_clips_over_cadence_warning": report.warnings.n_clips_over_cadence_warning,
                "out": str(out_path),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0 if report.passed else 1


def run_pipeline(
    pose_paths: list[Path],
    ingest_config: IngestConfig,
    preprocess_config: PreprocessConfig,
    event_config: EventConfig,
) -> tuple[list[ClipCadence], list[StageFailure]]:
    clips: list[ClipCadence] = []
    failures: list[StageFailure] = []
    for path in pose_paths:
        try:
            sequence = load_pose_csv(path, ingest_config)
            signal = preprocess(sequence, preprocess_config)
            events = detect_gait_events(signal, event_config)
            clips.append(summarize_clip(signal, events))
        except StageError as exc:
            failures.append(StageFailure(clip_id=path.name, stage=exc.stage, reason=exc.reason))
    return clips, failures


def corpus_digest(paths: list[Path]) -> tuple[int, str]:
    """Stable digest over sorted file names and their SHA256 hashes."""

    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.name):
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("utf-8"))
        digest.update(b"\n")
    return len(paths), digest.hexdigest()


if __name__ == "__main__":
    sys.exit(main())
