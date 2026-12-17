"""Run the canonical fixed-duration window and position sweep.

The script reloads the canonical reliability clip set, re-runs the frozen
preprocessing and event stages on centered and shifted fixed-duration windows,
checks that the rebuilt full clips reproduce the source cadence, and writes the
typed sweep report with its run manifest. The analysis is descriptive: the
minimum-duration rule is a reporting tolerance, not a clinical threshold or a
new gate.

Usage:
    uv run gait window-sweep \\
        --pose-root "/path/to/toaga/pose/Pose Tracking"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from gait_analysis.canonical_chain import (
    add_ignore_dirty_path_argument,
    parse_ignore_dirty_paths,
)
from gait_analysis.errors import StageError
from gait_analysis.events import EventConfig, clip_key
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    validate_source_artefact,
    write_json_atomic,
)
from gait_analysis.pose import PoseSequence, load_pose_csv
from gait_analysis.preprocessing import PreprocessConfig
from gait_analysis.reliability import (
    ReliabilityPrediction,
    load_reliability_predictions,
)
from gait_analysis.windows import (
    WINDOW_MODELS,
    FullClipReference,
    MinimumDurationTolerance,
    WindowConfig,
    WindowSweepReport,
    compare_full_clip_to_reference,
    evaluate_minimum_duration,
    sweep_windows,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RELIABILITY = REPO_ROOT / "results" / "reliability.json"
DEFAULT_OUT = REPO_ROOT / "results" / "window_sweep.json"
DATASET = {
    "id": "TOAGA",
    "doi": "10.1038/s41597-022-01495-z",
    "reference_doi": "10.5281/zenodo.14039922",
}
STRICT_TOLERANCE = MinimumDurationTolerance(
    failure_rate_max=0.05,
    mae_max_steps_min=1.5,
    paired_mae_max_steps_min=0.25,
)
PRIMARY_TOLERANCE = MinimumDurationTolerance()
WIDE_TOLERANCE = MinimumDurationTolerance(
    failure_rate_max=0.20,
    mae_max_steps_min=3.0,
    paired_mae_max_steps_min=1.0,
)
FROZEN_PARITY_TOLERANCE_STEPS_MIN = 1e-9


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reliability-results", type=Path, default=DEFAULT_RELIABILITY)
    parser.add_argument("--reliability-manifest", type=Path, default=None)
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--parity-tolerance-steps-min", type=float, default=1e-9)
    parser.add_argument(
        "--durations-s",
        type=float,
        nargs="+",
        default=None,
        help="override the frozen duration grid (testing and sensitivity only)",
    )
    parser.add_argument(
        "--positions",
        choices=("centered", "shifted"),
        nargs="+",
        default=None,
        help="override the window positions (testing and sensitivity only)",
    )
    parser.add_argument("--shifted-offset-s", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument(
        "--allow-failed",
        action="store_true",
        help="exit 0 when the run is not canonical; the artefact role stays failed_debug",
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

    reliability_payload = json.loads(args.reliability_results.read_text(encoding="utf-8"))
    reliability_manifest = json.loads(reliability_manifest_path.read_text(encoding="utf-8"))
    problems = validate_source_artefact(
        reliability_payload,
        reliability_manifest,
        args.reliability_results,
        label="reliability",
        design_complete=reliability_payload.get("design_complete") is True,
        require_clean=not args.allow_dirty,
    )
    if problems:
        parser.error("; ".join(problems))

    predictions = load_reliability_predictions(reliability_payload)
    clip_ids = sorted({row.clip_id for row in predictions})
    if len(clip_ids) != len(predictions):
        raise StageError("windows", "reliability predictions contain duplicate clip_id rows")
    expected_participants = _payload_count(reliability_payload, "n_participants", parser)
    expected_clips = _payload_count(reliability_payload, "n_clips", parser)
    expected_model_clip_rows = _payload_count(reliability_payload, "n_predictions", parser)
    if expected_model_clip_rows != len(predictions):
        parser.error("reliability n_predictions does not match the number of prediction rows")
    reference_cadence: dict[str, float] = {}
    for row in predictions:
        existing = reference_cadence.get(row.participant_id)
        if existing is not None and existing != row.reference_cadence_steps_min:
            raise StageError(
                "windows",
                f"participant {row.participant_id} has conflicting reference cadences",
            )
        reference_cadence[row.participant_id] = row.reference_cadence_steps_min

    pose_index = index_pose_files(args.pose_root)
    missing = [clip_id for clip_id in clip_ids if clip_id not in pose_index]
    if missing:
        raise StageError(
            "windows",
            f"pose files missing for {len(missing)} clips, first: {missing[:3]}",
        )
    pose_paths = [pose_index[clip_id] for clip_id in clip_ids]
    predictions_by_clip_id = {row.clip_id: row for row in predictions}

    sequences: list[PoseSequence] = []
    for clip_id in clip_ids:
        sequence = load_pose_csv(pose_index[clip_id])
        validate_pose_identity(sequence, predictions_by_clip_id[clip_id])
        sequences.append(sequence)
    source_rates_hz = sorted(
        {round(1.0 / float(np.median(np.diff(sequence.time_s))), 6) for sequence in sequences}
    )
    camera_positions = sorted({sequence.camera_position for sequence in sequences})

    window_config = WindowConfig(
        durations_s=(
            tuple(args.durations_s) if args.durations_s is not None else WindowConfig().durations_s
        ),
        positions=(
            tuple(args.positions) if args.positions is not None else WindowConfig().positions
        ),
        shifted_offset_s=args.shifted_offset_s,
    )
    frozen_window_config = WindowConfig()
    is_frozen_grid = window_config == frozen_window_config
    is_frozen_parity = math.isclose(
        args.parity_tolerance_steps_min,
        FROZEN_PARITY_TOLERANCE_STEPS_MIN,
        rel_tol=0.0,
        abs_tol=0.0,
    )
    preprocess_config = PreprocessConfig()
    event_config = EventConfig()
    report = sweep_windows(
        sequences,
        reference_cadence,
        window_config,
        preprocess_config,
        event_config,
    )
    references = [
        FullClipReference(
            clip_id=row.clip_id,
            participant_id=row.participant_id,
            model=row.model,
            cadence_steps_min=row.cadence_steps_min,
        )
        for row in predictions
    ]
    parity = compare_full_clip_to_reference(
        report.full_clip_rows,
        references,
        tolerance=args.parity_tolerance_steps_min,
    )

    minimum_duration = _minimum_duration_block(
        report,
        min_stride_intervals=event_config.min_stride_intervals,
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
        "window": asdict(window_config),
        "preprocess": asdict(preprocess_config),
        "event": asdict(event_config),
        "tolerances": {
            "primary": asdict(PRIMARY_TOLERANCE),
            "strict": asdict(STRICT_TOLERANCE),
            "wide": asdict(WIDE_TOLERANCE),
        },
        "design": {
            "expected_participants": expected_participants,
            "expected_clips": expected_clips,
            "expected_model_clip_rows": expected_model_clip_rows,
            "parity_tolerance_steps_min": args.parity_tolerance_steps_min,
        },
    }
    manifest = new_run_manifest(
        config=run_config,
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
            "stage": "window_sweep",
        },
    )

    participants_complete = report.n_participants == expected_participants
    clips_complete = report.n_unique_clips == expected_clips
    model_rows_complete = report.n_model_clips == expected_model_clip_rows
    conditions_complete = len(report.conditions) == len(window_config.requests())
    condition_rows_complete = all(
        condition.n_attempted == expected_model_clip_rows for condition in report.conditions
    )
    full_clip_rows_complete = len(report.full_clip_rows) == expected_model_clip_rows
    some_windows_accepted = any(condition.n_ok > 0 for condition in report.conditions)
    design_complete = all(
        [
            participants_complete,
            clips_complete,
            model_rows_complete,
            conditions_complete,
            condition_rows_complete,
            full_clip_rows_complete,
            some_windows_accepted,
            parity.match,
        ]
    )
    canonical = (
        design_complete
        and is_frozen_grid
        and is_frozen_parity
        and (not manifest.git_dirty or args.allow_dirty)
    )

    payload = {
        "run_id": manifest.run_id,
        "created_at_utc": manifest.created_at_utc,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "uv_lock_sha256": manifest.uv_lock_sha256,
        "config": run_config,
        "window_config": asdict(window_config),
        "preprocess_config": asdict(preprocess_config),
        "event_config": asdict(event_config),
        "config_sha256": manifest.config_sha256,
        "dataset": {
            **DATASET,
            "analysis_unit": (
                "model-clip window; subject errors aggregate to participant median per model, "
                "while event and stride-cycle medians are row-level"
            ),
            "subject_aggregation": (
                "median of accepted window cadences within participant and model"
            ),
            "reference": "Xsens subject cadence in subject_xsens.csv",
        },
        "scope": {
            "analysis_role": "secondary_descriptive",
            "claim_scope": {
                "supported": (
                    "descriptive corpus-specific window-length and window-position sensitivity "
                    "of cadence against a paired full-clip reference"
                ),
                "not_supported": (
                    "a universal minimum clip length, clinical thresholds, diagnosis, fall "
                    "prediction, external validation, or cross-camera transport"
                ),
            },
            "frame_rate_hz": source_rates_hz[0] if len(source_rates_hz) == 1 else None,
            "observed_source_rates_hz": source_rates_hz,
            "camera_positions": camera_positions,
            "camera_view": (
                "top/bottom dual-camera; cameras are not hardware-synchronised"
                if camera_positions == ["bottom", "top"]
                else f"{', '.join(camera_positions)} camera view"
            ),
            "calibration_status": "not_applicable",
            "calibration_note": (
                "cadence is a temporal measure; the released pose CSVs carry no camera "
                "calibration and no metric stride length is reported"
            ),
            "missing_data": {
                "n_model_clip_rows": report.n_model_clips,
                "n_unique_clips": report.n_unique_clips,
                "n_participants": report.n_participants,
                "n_invalid_input_windows": report.n_invalid_input,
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
        "pose_corpus": {
            "root": display_path(args.pose_root, args.repo_root),
            "n_files": len(pose_paths),
            "name_sha256": _name_digest(pose_paths),
            "content_sha256": _content_digest(pose_paths),
        },
        "design": {
            "expected_participants": expected_participants,
            "expected_clips": expected_clips,
            "expected_model_clip_rows": expected_model_clip_rows,
            "expected_conditions": len(window_config.requests()),
            "observed_participants": report.n_participants,
            "observed_clips": report.n_unique_clips,
            "observed_model_clip_rows": report.n_model_clips,
            "observed_conditions": len(report.conditions),
            "full_clip_rows": len(report.full_clip_rows),
            "n_invalid_input_windows": report.n_invalid_input,
            "participants_complete": participants_complete,
            "clips_complete": clips_complete,
            "model_clip_rows_complete": model_rows_complete,
            "conditions_complete": conditions_complete,
            "condition_clip_totals_complete": condition_rows_complete,
            "full_clip_rows_complete": full_clip_rows_complete,
            "some_windows_accepted": some_windows_accepted,
            "frozen_grid": is_frozen_grid,
            "frozen_parity_tolerance": is_frozen_parity,
            "full_clip_parity_match": parity.match,
            "complete": design_complete,
        },
        "full_clip_parity": asdict(parity),
        "minimum_duration": minimum_duration,
        "window_rows": [asdict(row) for row in report.window_rows],
        "full_clip_rows": [asdict(row) for row in report.full_clip_rows],
        "conditions": [asdict(condition) for condition in report.conditions],
    }

    target = canonical_out if canonical else failed_out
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
                "full_clip_parity_match": parity.match,
                "n_model_clip_rows": report.n_model_clips,
                "n_unique_clips": report.n_unique_clips,
                "n_participants": report.n_participants,
                "conditions": [
                    {
                        "condition_id": condition.condition_id,
                        "failure_rate_all": condition.failure_rate_all,
                        "model_mae_steps_min": {
                            model.model: model.mae_vs_reference_steps_min
                            for model in condition.models
                        },
                        "model_paired_mae_steps_min": {
                            model.model: model.paired_mae_vs_full_clip_steps_min
                            for model in condition.models
                        },
                    }
                    for condition in report.conditions
                ],
                "minimum_duration": minimum_duration,
                "out": str(target),
            },
            indent=2,
        )
    )
    return 0 if (canonical or args.allow_failed) else 1


def _minimum_duration_block(
    report: WindowSweepReport,
    *,
    min_stride_intervals: int,
) -> dict:
    block: dict[str, dict] = {}
    for label, tolerance in (
        ("primary", PRIMARY_TOLERANCE),
        ("strict", STRICT_TOLERANCE),
        ("wide", WIDE_TOLERANCE),
    ):
        block[label] = {}
        for model in (None, *WINDOW_MODELS):
            scope = "all_models" if model is None else model
            block[label][scope] = {}
            for position in ("centered", "shifted"):
                if not any(condition.position == position for condition in report.conditions):
                    continue
                result = evaluate_minimum_duration(
                    report,
                    tolerance,
                    position=position,
                    model=model,
                    min_stride_intervals=min_stride_intervals,
                )
                block[label][scope][position] = asdict(result)
    return block


def _payload_count(
    payload: dict,
    key: str,
    parser: argparse.ArgumentParser,
) -> int:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        parser.error(f"reliability artefact has no non-negative integer {key}")
    return value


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
            "windows",
            f"duplicate pose file names under {pose_root}: {sorted(set(duplicates))[:3]}",
        )
    if not index:
        raise StageError("windows", f"no pose CSV files under {pose_root}")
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
            "windows",
            f"{sequence.source_path.name} participant does not match prediction "
            f"{prediction.participant_id}",
        )
    if sequence.model != prediction.model:
        raise StageError(
            "windows",
            f"{sequence.source_path.name} model does not match prediction {prediction.model}",
        )
    if expected_key != prediction.clip_key:
        raise StageError(
            "windows",
            f"{sequence.source_path.name} clip key {expected_key} does not match "
            f"prediction {prediction.clip_key}",
        )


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


if __name__ == "__main__":
    sys.exit(main())
