"""Run the Health&Gait AlphaPose-only cadence portability appendix.

The released Health&Gait package provides AlphaPose JSON and participant-level
OptoGait cadence but no source video and no second pose model. This runner
evaluates the frozen TOAGA cadence pipeline on the frozen first 200 clips
(PA000-PA028), aggregates accepted clips to participant x speed, and writes a
canonical appendix artefact plus a human-facing Markdown summary.

Only the frozen design can produce a canonical artefact. The debug overrides
exist so synthetic fixtures can exercise the write path; a run that does not
match :data:`FROZEN_DESIGN` is always labelled ``failed_debug``.

Usage:
    uv run python scripts/run_health_gait_appendix.py
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from gait_analysis.health_gait import (
    FROZEN_EVENTS,
    FROZEN_PREPROCESS,
    AppendixProvenance,
    HealthGaitConfig,
    evaluate_clips,
    load_reference,
    render_appendix_markdown,
    summarize_health_gait,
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
DEFAULT_OUT = REPO_ROOT / "results" / "health_gait_appendix.json"
DEFAULT_DOC = REPO_ROOT / "docs" / "health-gait-appendix.md"
DATASET = "Health&Gait"
REFERENCE_SYSTEM = "OptoGait"


@dataclass(frozen=True)
class DesignSpec:
    """The exact clip prefix and expected aggregate counts for one run."""

    limit: int
    expected_clips: int
    expected_participants: int
    expected_participant_speed: int
    expected_usable: int
    prefix_first: str
    prefix_last: str


FROZEN_DESIGN = DesignSpec(
    limit=200,
    expected_clips=200,
    expected_participants=29,
    expected_participant_speed=57,
    expected_usable=41,
    prefix_first="PA000/FGS/WJ_1_AlphaPose.json",
    prefix_last="PA028/FGS/WoJ_2_AlphaPose.json",
)

# Field-name allowlists catch a new config field that silently falls back to a
# default. Pinning values alone would not notice an added knob.
PINNED_PREPROCESS_FIELDS = frozenset(
    {
        "target_hz",
        "band_low_hz",
        "band_high_hz",
        "filter_order",
        "low_confidence_threshold",
        "min_source_hz",
        "edge_fill_policy",
        "resample_to_target",
    }
)
PINNED_EVENT_FIELDS = frozenset(
    {
        "peak_min_separation_s",
        "peak_prominence_sd",
        "min_events_per_side",
        "min_stride_intervals",
        "stride_min_s",
        "stride_max_s",
        "acf_min_lag_s",
        "acf_max_lag_s",
        "acf_min_peak",
    }
)


def build_pose_manifest(
    paths: list[Path],
    pose_root: Path,
    output: Path,
    *,
    repo_root: Path,
) -> Path:
    """Hash the frozen prefix so the appendix can name its exact pose inputs."""

    records = [
        {
            "path": str(path.relative_to(pose_root)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in paths
    ]
    write_json_atomic(
        output,
        {
            "pose_root": display_path(pose_root, repo_root),
            "n_files": len(records),
            "files": records,
        },
    )
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-root", type=Path, default=DEFAULT_POSE_ROOT)
    parser.add_argument("--metadata-dir", type=Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--pose-manifest", type=Path, default=None)
    parser.add_argument("--doc", type=Path, default=DEFAULT_DOC)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--limit", type=int, default=FROZEN_DESIGN.limit)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--expected-clips", type=int, default=FROZEN_DESIGN.expected_clips)
    parser.add_argument(
        "--expected-participants",
        type=int,
        default=FROZEN_DESIGN.expected_participants,
    )
    parser.add_argument(
        "--expected-participant-speed",
        type=int,
        default=FROZEN_DESIGN.expected_participant_speed,
    )
    parser.add_argument("--expected-usable", type=int, default=FROZEN_DESIGN.expected_usable)
    args = parser.parse_args(argv)

    pose_root = args.pose_root.resolve()
    metadata_dir = args.metadata_dir.resolve()
    repo_root = args.repo_root.resolve()
    out = args.out.resolve()
    doc = args.doc.resolve()
    if args.limit <= 0:
        parser.error("--limit must be positive")
    if args.expected_usable <= 0:
        parser.error("--expected-usable must be positive")
    if out.suffix != ".json":
        parser.error("--out must end with .json")
    if 0 < args.bootstrap_samples < 100:
        parser.error("--bootstrap-samples must be zero or at least 100")
    if not pose_root.is_dir():
        parser.error(f"pose root not found: {pose_root}")
    if not metadata_dir.is_dir():
        parser.error(f"metadata directory not found: {metadata_dir}")

    all_paths = sorted(pose_root.glob("PA*/*/*.json"))
    if len(all_paths) < args.limit:
        parser.error(f"pose root has {len(all_paths)} clips, fewer than --limit {args.limit}")
    paths = all_paths[: args.limit]
    design_spec = DesignSpec(
        limit=args.limit,
        expected_clips=args.expected_clips,
        expected_participants=args.expected_participants,
        expected_participant_speed=args.expected_participant_speed,
        expected_usable=args.expected_usable,
        prefix_first=str(paths[0].relative_to(pose_root)),
        prefix_last=str(paths[-1].relative_to(pose_root)),
    )

    config = HealthGaitConfig(bootstrap_samples=args.bootstrap_samples)
    failed_out = out.with_name(f"{out.stem}.failed{out.suffix}")
    participant_csv = out.with_suffix(".participant_speed.csv")
    canonical_pose_manifest = out.with_suffix(".pose_manifest.json")
    failed_pose_manifest = failed_out.with_name(f"{failed_out.stem}.pose_manifest.json")
    ignored_outputs = [
        out,
        failed_out,
        out.with_suffix(".manifest.json"),
        failed_out.with_suffix(".manifest.json"),
        canonical_pose_manifest,
        failed_pose_manifest,
        participant_csv,
        doc,
    ]
    if args.pose_manifest is not None:
        ignored_outputs.append(args.pose_manifest.resolve())
    manifest = new_run_manifest(
        config={
            "health_gait": asdict(config),
            "design": asdict(design_spec),
            "dataset": DATASET,
        },
        input_paths=[
            metadata_dir / "gait_parameters.csv",
            metadata_dir / "patients_measures.csv",
        ],
        seed=config.bootstrap_seed,
        repo_root=repo_root,
        ignore_paths=ignored_outputs,
        notes={
            "dataset": DATASET,
            "reference_system": REFERENCE_SYSTEM,
            "stage": "health_gait_appendix",
            "analysis": "AlphaPose-only cadence portability check",
            "design": asdict(design_spec),
            "not_l4_evidence": True,
        },
    )

    clips, errors = evaluate_clips(pose_root, config, limit=args.limit)
    reference = load_reference(metadata_dir)
    summary = summarize_health_gait(clips, errors, reference, config)

    observed = {
        "clips": summary.n_clips,
        "participants": summary.n_participants,
        "participant_speed": summary.n_participant_speed,
        "usable": summary.n_usable_participant_speed,
        "clip_errors": summary.n_clip_errors,
        "under_40_units": summary.under_40_usable_units,
    }
    checks = {
        "frozen_design": design_spec == FROZEN_DESIGN,
        "clips_complete": summary.n_clips == design_spec.expected_clips,
        "participants_complete": (summary.n_participants == design_spec.expected_participants),
        "participant_speed_complete": (
            summary.n_participant_speed == design_spec.expected_participant_speed
        ),
        "usable_complete": summary.n_usable_participant_speed == design_spec.expected_usable,
        "no_clip_errors": summary.n_clip_errors == 0,
        "frozen_preprocess": config.preprocess == FROZEN_PREPROCESS,
        "frozen_events": config.events == FROZEN_EVENTS,
        "preprocess_fields_pinned": (
            frozenset(config.preprocess.__dataclass_fields__) == PINNED_PREPROCESS_FIELDS
        ),
        "event_fields_pinned": (
            frozenset(config.events.__dataclass_fields__) == PINNED_EVENT_FIELDS
        ),
        "trim_missing_edges": config.trim_missing_edges is True,
        "median_aggregation": config.clip_aggregation == "median",
        "bootstrap_adequate": config.bootstrap_samples >= 100,
    }
    design_complete = all(checks.values())
    canonical = design_complete and not manifest.git_dirty
    pose_manifest_path = (
        args.pose_manifest.resolve()
        if args.pose_manifest is not None
        else (canonical_pose_manifest if canonical else failed_pose_manifest)
    )
    build_pose_manifest(paths, pose_root, pose_manifest_path, repo_root=repo_root)
    manifest.notes["pose_manifest"] = display_path(pose_manifest_path, repo_root)

    payload = {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": manifest.config,
        "config_sha256": manifest.config_sha256,
        "schema_version": 1,
        "artifact_role": "canonical" if canonical else "failed_debug",
        "appendix": {
            "kind": "single_model_portability",
            "model": "AlphaPose",
            "analysis_unit": "participant x speed",
            "reference_system": REFERENCE_SYSTEM,
            "full_scheme": False,
            "l4_evidence": False,
            "source_video": None,
        },
        "data": {
            "dataset": DATASET,
            "pose_root": display_path(pose_root, repo_root),
            "metadata_dir": display_path(metadata_dir, repo_root),
            "pose_manifest": display_path(pose_manifest_path, repo_root),
            "pose_manifest_sha256": sha256_file(pose_manifest_path),
            "gait_parameters_sha256": sha256_file(metadata_dir / "gait_parameters.csv"),
            "patients_measures_sha256": sha256_file(metadata_dir / "patients_measures.csv"),
            "source_hz": config.source_hz,
            "camera_view": "unknown",
            "calibration_status": "not_applicable",
            "calibration_note": (
                "cadence is a temporal measure; the released pose release has no "
                "pixel-to-metre calibration and no metric stride length is reported"
            ),
        },
        "design": {
            **asdict(design_spec),
            "observed": observed,
            "checks": checks,
            "complete": design_complete,
        },
        **asdict(summary),
        "confounds": {
            "age": {
                "under_40_units": summary.under_40_usable_units,
                "n_usable_units": summary.n_usable_participant_speed,
                "distribution": dict(summary.age_band_counts),
                "note": "the frozen prefix is dominated by young adults",
            },
            "clip_length_s": {
                "min": summary.clip_duration_s.min_s,
                "max": summary.clip_duration_s.max_s,
                "note": "short clips limit event detection precision",
            },
        },
        "claim_scope": {
            "supported": [
                "AlphaPose-only cadence agreement with OptoGait in the frozen clip prefix",
                "participant x speed aggregation with coverage and age/clip-length confounds",
            ],
            "unsupported": [
                "fusion, ESS abstention, or common-mode flags: only one pose model is released",
                "RQ4 external transport or L4 evidence",
                "external validity beyond this dataset, age distribution, and protocol",
                "clinical use, diagnosis, fall prediction, or treatment advice",
            ],
        },
    }

    target = out if canonical else failed_out
    write_json_atomic(target, payload)
    manifest.record_output(target, display_path=display_path(target, repo_root))
    manifest.record_output(
        pose_manifest_path,
        display_path=display_path(pose_manifest_path, repo_root),
    )
    if canonical:
        table = pd.DataFrame([asdict(row) for row in summary.participant_speed])
        table.insert(0, "run_id", manifest.run_id)
        table["calibration_status"] = "not_applicable"
        table.to_csv(participant_csv, index=False)
        manifest.record_output(
            participant_csv,
            display_path=display_path(participant_csv, repo_root),
        )
        provenance = AppendixProvenance(
            run_id=manifest.run_id,
            git_commit=manifest.git_commit,
            config_sha256=manifest.config_sha256,
            pose_manifest_path=display_path(pose_manifest_path, repo_root),
            pose_manifest_sha256=sha256_file(pose_manifest_path),
            source_hz=config.source_hz,
            camera_view="unknown",
            calibration_status="not_applicable",
        )
        doc.parent.mkdir(parents=True, exist_ok=True)
        doc.write_text(
            render_appendix_markdown(summary, provenance=provenance),
            encoding="utf-8",
        )
        manifest.record_output(doc, display_path=display_path(doc, repo_root))
    manifest.mark_finished()
    manifest.write(target.with_suffix(".manifest.json"))

    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "artifact_role": payload["artifact_role"],
                "git_dirty": manifest.git_dirty,
                "design_complete": design_complete,
                "n_clips": summary.n_clips,
                "n_participants": summary.n_participants,
                "n_participant_speed": summary.n_participant_speed,
                "n_usable": summary.n_usable_participant_speed,
                "mae_steps_min": summary.metrics.overall.mae_steps_min,
                "bias_steps_min": summary.metrics.overall.bias_steps_min,
                "pearson_r": summary.metrics.overall.pearson_r,
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
