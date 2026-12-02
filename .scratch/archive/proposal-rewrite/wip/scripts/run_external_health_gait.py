"""Run AlphaPose-only external cadence validation on Health&Gait.

The released Health&Gait package provides AlphaPose JSON and participant-level
OptoGait cadence but no source video. This script evaluates the frozen TOAGA
cadence pipeline on every released clip and aggregates clips to the
participant/speed level before comparing with the reference.

Usage:
    uv run python scripts/run_external_health_gait.py \
        --pose-root data/derived/health_and_gait/Health_Gait/pose \
        --metadata-dir data/derived/health_and_gait/Health_Gait
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from gait_analysis.external import (
    HealthGaitConfig,
    evaluate_clips,
    jsonable,
    load_dataset_estimation,
    load_reference,
    summarize_external,
)
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    write_json_atomic,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POSE_ROOT = REPO_ROOT / "data" / "derived" / "health_and_gait" / "Health_Gait" / "pose"
DEFAULT_METADATA_DIR = REPO_ROOT / "data" / "derived" / "health_and_gait" / "Health_Gait"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "external_health_gait.json"


def build_pose_manifest(pose_root: Path, metadata_dir: Path, output: Path) -> Path:
    records = []
    for path in sorted(pose_root.glob("PA*/*/*.json")):
        records.append(
            {
                "path": str(path.relative_to(pose_root)),
                "bytes": path.stat().st_size,
            }
        )
    payload = {
        "pose_root": str(display_path(pose_root, REPO_ROOT)),
        "n_files": len(records),
        "files": records,
    }
    target = output.with_suffix(".pose_manifest.json")
    write_json_atomic(target, payload)
    return target


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-root", type=Path, default=DEFAULT_POSE_ROOT)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-trim", action="store_true")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    args = parser.parse_args()

    pose_root = args.pose_root.resolve()
    metadata_dir = args.metadata_dir.resolve()
    output = args.output.resolve()
    manifest_path = (args.manifest or output.with_suffix(".manifest.json")).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    config = HealthGaitConfig(
        trim_missing_edges=not args.no_trim,
        bootstrap_samples=args.bootstrap_samples,
    )
    pose_manifest = build_pose_manifest(pose_root, metadata_dir, output)
    input_paths = [
        pose_manifest,
        metadata_dir / "gait_parameters.csv",
        metadata_dir / "patients_measures.csv",
        metadata_dir / "gait_parameters_estimation.csv",
    ]
    manifest = new_run_manifest(
        config=config,
        input_paths=input_paths,
        seed=config.bootstrap_seed,
        repo_root=REPO_ROOT,
        notes={
            "analysis": "Health&Gait AlphaPose-only external cadence validation",
            "pose_root": str(display_path(pose_root, REPO_ROOT)),
            "metadata_dir": str(display_path(metadata_dir, REPO_ROOT)),
            "limit": args.limit,
        },
        ignore_paths=[output, manifest_path, pose_manifest],
    )

    rows, errors = evaluate_clips(pose_root, config, limit=args.limit)
    reference = load_reference(metadata_dir)
    estimation = load_dataset_estimation(metadata_dir)
    summary = summarize_external(rows, errors, reference, estimation, config)

    payload = {
        "run_id": manifest.run_id,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config_sha256": manifest.config_sha256,
        "config": asdict(config),
        "data": {
            "pose_root": str(display_path(pose_root, REPO_ROOT)),
            "metadata_dir": str(display_path(metadata_dir, REPO_ROOT)),
            "pose_manifest": str(display_path(pose_manifest, REPO_ROOT)),
            "pose_manifest_sha256": sha256_file(pose_manifest),
            "gait_parameters_sha256": sha256_file(metadata_dir / "gait_parameters.csv"),
            "patients_measures_sha256": sha256_file(metadata_dir / "patients_measures.csv"),
            "gait_parameters_estimation_sha256": sha256_file(
                metadata_dir / "gait_parameters_estimation.csv"
            ),
        },
        **summary,
    }
    write_json_atomic(output, jsonable(payload))

    table = pd.DataFrame(summary["participant_speed"])
    table.to_csv(output.with_suffix(".participant_speed.csv"), index=False)
    clips = pd.DataFrame(summary["clip_results"])
    clips.to_csv(output.with_suffix(".clips.csv"), index=False)

    manifest.record_output(output, display_path=display_path(output, REPO_ROOT))
    manifest.record_output(
        output.with_suffix(".participant_speed.csv"),
        display_path=display_path(output.with_suffix(".participant_speed.csv"), REPO_ROOT),
    )
    manifest.record_output(
        output.with_suffix(".clips.csv"),
        display_path=display_path(output.with_suffix(".clips.csv"), REPO_ROOT),
    )
    manifest.mark_finished()
    manifest.write(manifest_path)

    overall = summary["metrics"]["overall"]
    print(
        f"clips={summary['n_clips']} errors={summary['n_clip_errors']} "
        f"participant_speed={summary['n_usable_participant_speed']} "
        f"MAE={overall['mae_steps_min']} r={overall['pearson_r']}"
    )
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
