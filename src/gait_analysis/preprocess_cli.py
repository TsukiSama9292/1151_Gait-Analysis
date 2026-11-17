from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .manifest import RunManifest, display_path, new_run_manifest, write_json_atomic
from .pose import IngestConfig, load_pose_csv
from .preprocessing import PreprocessConfig, PreprocessedSignal, preprocess

DEFAULT_SEED = 20261118


def run_preprocess(
    *,
    input_path: str | Path,
    out_dir: str | Path,
    repo_root: str | Path,
    seed: int = DEFAULT_SEED,
    ingest_config: IngestConfig | None = None,
    config: PreprocessConfig | None = None,
) -> RunManifest:
    """Run the documented ingest -> preprocess path and persist its evidence."""

    resolved_ingest = ingest_config or IngestConfig()
    resolved_config = config or PreprocessConfig()
    root = Path(repo_root)

    # The manifest exists before ingest runs, so its timestamp and clean-tree
    # flag describe the start of the run. Sequence-specific notes are added
    # once the file has been parsed.
    manifest = new_run_manifest(
        config={"ingest": resolved_ingest, "preprocess": resolved_config},
        input_paths=[input_path],
        seed=seed,
        repo_root=root,
        notes={
            "stage": "ingest+preprocess",
            "dataset_id": "TOAGA",
            "dataset_source": "Mehdizadeh et al. 2022, doi:10.1038/s41597-022-01495-z",
            "randomness": "deterministic; seed reserved for downstream resampling",
        },
    )

    sequence = load_pose_csv(input_path, resolved_ingest)
    signal = preprocess(sequence, resolved_config)
    manifest.notes.update(
        {
            "participant_id": sequence.participant_id,
            "pose_source_model": sequence.model,
            "camera_position": sequence.camera_position,
            "walking_direction": sequence.walking_direction,
            "trial_index": sequence.trial_index,
            "coordinate_frame": signal.coordinate_frame,
            "calibration_status": signal.calibration_status,
            "time_origin": signal.time_origin,
            "signal_kind": signal.signal_kind,
        }
    )

    target_dir = Path(out_dir) / manifest.run_id
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem

    signal_path = target_dir / f"{stem}.signal.npz"
    np.savez(
        signal_path,
        run_id=np.array(manifest.run_id),
        time_s=signal.time_s,
        left_ankle_y_px=signal.left_ankle_y_px,
        right_ankle_y_px=signal.right_ankle_y_px,
        left_observed_mask=signal.left_observed_mask,
        right_observed_mask=signal.right_observed_mask,
        left_valid_mask=signal.left_valid_mask,
        right_valid_mask=signal.right_valid_mask,
        source_time_s=signal.sequence.time_s,
        left_confidence_source=_confidence_array(signal, "left"),
        right_confidence_source=_confidence_array(signal, "right"),
        source_time_offset_s=np.array(signal.features.source_time_offset_s),
    )

    features_payload = {
        **asdict(signal.features),
        "run_id": manifest.run_id,
        "config_sha256": manifest.config_sha256,
        "input_sha256": manifest.inputs[0].sha256,
        "coordinate_frame": signal.coordinate_frame,
        "calibration_status": signal.calibration_status,
        "time_origin": signal.time_origin,
        "signal_kind": signal.signal_kind,
        "array_alignment": {
            "time_s": "target_grid",
            "left_ankle_y_px": "target_grid",
            "right_ankle_y_px": "target_grid",
            "left_observed_mask": "target_grid",
            "right_observed_mask": "target_grid",
            "left_valid_mask": "target_grid",
            "right_valid_mask": "target_grid",
            "source_time_s": "source_frames",
            "left_confidence_source": "source_frames",
            "right_confidence_source": "source_frames",
        },
        "confidence_policy": "source frames; never interpolated or resampled",
    }
    features_path = target_dir / f"{stem}.features.json"
    write_json_atomic(features_path, features_payload)

    manifest.record_output(signal_path, display_path=display_path(signal_path, root))
    manifest.record_output(features_path, display_path=display_path(features_path, root))
    manifest.mark_finished()
    manifest.write(target_dir / "manifest.json")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="TOAGA pose CSV")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    if args.repo_root is None:
        args.repo_root = _find_repo_root()
    if args.repo_root is None:
        parser.error("--repo-root is required when no git repository contains this script")

    out_dir = args.out_dir or args.repo_root / "data" / "derived" / "preprocess" / args.input.stem
    manifest = run_preprocess(
        input_path=args.input,
        out_dir=out_dir,
        repo_root=args.repo_root,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "run_id": manifest.run_id,
                "out_dir": str(Path(out_dir) / manifest.run_id),
            },
            ensure_ascii=False,
        )
    )
    return 0


def _confidence_array(signal: PreprocessedSignal, side: str) -> np.ndarray:
    """Source-frame confidence; the grid arrays never carry filled confidence.

    A missing confidence column stays explicit: the array is aligned to
    ``source_time_s`` and filled with ``NaN``, never silently resized to the
    resampled grid or replaced with a sentinel value.
    """

    track = signal.sequence.left if side == "left" else signal.sequence.right
    if track.confidence is None:
        return np.full(signal.sequence.time_s.shape, np.nan)
    return np.asarray(track.confidence, dtype=float, copy=True)


def _find_repo_root() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        if (parent / ".git").exists():
            return parent
    return None


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
