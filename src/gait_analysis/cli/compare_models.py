"""比較各姿態模型的步頻誤差：相同走路、相同區間、相同演算法。

舊模型用資料集的骨架，切到和新模型相同的區間後重算；新模型用本專案的步頻結果。只計入
期末報告的那些走路。正面、背面與上下相機分開列出，並附完全不看影片的對照。

Usage:
    uv run gait compare-models --alignment results/clip_alignment.json \
        --pose-csv-dir data/external/toaga --references results/reliability.json \
        --cadence results/pose_cadence_rtmpose.json results/pose_cadence_vitpose.json \
        --out results/pose_model_comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from gait_analysis.capture_clock import RealTimeMap
from gait_analysis.errors import StageError
from gait_analysis.manifest import display_path, new_run_manifest, write_json_atomic
from gait_analysis.model_comparison import (
    SEVERE_ERROR_STEPS_MIN,
    ClipEstimate,
    commonly_measured,
    compare_models,
    constant_guess,
)
from gait_analysis.pose import load_pose_csv, slice_pose_sequence
from gait_analysis.pose_cadence import (
    PRIMARY_SIGNAL,
    REASON_NOT_ALIGNED,
    PoseCadenceConfig,
    measure_sequence,
)
from gait_analysis.walker import ClipIdentity

REPO_ROOT = Path(__file__).resolve().parents[3]
LEGACY_MODELS = ("Alphapose", "Detectron", "OpenPose")
REASON_NO_JOINT = "joint_result_missing"
REASON_NO_SKELETON = "released_skeleton_missing"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=Path, required=True, help="對時結果 JSON")
    parser.add_argument("--pose-csv-dir", type=Path, required=True, help="資料集骨架 CSV 的資料夾")
    parser.add_argument("--references", type=Path, required=True, help="含參考步頻的可靠度結果")
    parser.add_argument("--cadence", type=Path, nargs="+", required=True, help="新模型的步頻結果")
    parser.add_argument("--out", type=Path, required=True, help="比較結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    references = _references(args.references)
    alignment = _read(args.alignment)
    clips = {
        clip["clip_key"]: clip for clip in alignment["clips"] if clip["clip_key"] in references
    }
    if set(clips) != set(references):
        parser.error("對時結果缺少部分有參考步頻的走路")
    csv_paths = {
        (key, model): path
        for key in clips
        for model in LEGACY_MODELS
        if (path := _csv_path(args.pose_csv_dir, key, model)) is not None
    }
    config = PoseCadenceConfig()
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "cadence": asdict(config),
            "severe_error_steps_min": SEVERE_ERROR_STEPS_MIN,
        },
        input_paths=[args.alignment, args.references, *args.cadence, *csv_paths.values()],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "compare_models", "calibration_status": "not_applicable"},
    )

    legacy = [
        _legacy_estimate(clip, model, csv_paths.get((key, model)), config)
        for model in LEGACY_MODELS
        for key, clip in clips.items()
    ]
    new, feet = [], []
    for path in args.cadence:
        cadence = _read(path)
        if cadence["alignment_run_id"] != alignment["run_id"]:
            parser.error(f"{path.name} 用的是另一份對時結果，區間不同，不能比較")
        primary, other = _new_estimates(cadence["clips"], set(clips))
        new += primary
        feet += other
    models = [*legacy, *new]
    everyone = commonly_measured(models)
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "units": "steps/min",
        "view": "frontal",
        "calibration_status": "not_applicable",
        "severe_error_steps_min": SEVERE_ERROR_STEPS_MIN,
        "legacy_models": list(LEGACY_MODELS),
        "legacy_source": "skeletons released with the dataset",
        "new_source": "run on the source videos by this project",
        "n_common_clips": len(everyone),
        "all_clips": _table(models, references, set(clips)),
        "common_clips": _table(models, references, everyone),
        "all_clips_by_group": _by_group(models, references, set(clips)),
        "common_clips_by_group": _by_group(models, references, everyone),
        "foot_joints": _table(feet, references, set(clips)),
        "constant_guess": {
            "all_clips": _table(constant_guess(references), references, set(clips)),
            "common_clips": _table(constant_guess(references), references, everyone),
        },
        "clips": [
            {**asdict(e), "reference_cadence_steps_min": references[e.clip_key]}
            for e in [*models, *feet]
        ],
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    for title in ("all_clips", "common_clips"):
        print(title)
        for model, row in payload[title].items():
            print(f"  {model}: {json.dumps(row)}")
    return 0


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _references(path: Path) -> dict[str, float]:
    references: dict[str, float] = {}
    for row in _read(path)["predictions"]:
        value = references.setdefault(row["clip_key"], row["reference_cadence_steps_min"])
        if value != row["reference_cadence_steps_min"]:
            raise ValueError(f"conflicting reference cadence for {row['clip_key']}")
    return references


def _csv_path(directory: Path, key: str, model: str) -> Path | None:
    clip = ClipIdentity.from_key(key)
    name = (
        f"{clip.participant_id}-{model}-{clip.camera_position}-"
        f"{clip.walking_direction}-{clip.trial_index}.csv"
    )
    return next(iter(sorted(directory.rglob(name))), None)


def _groups(key: str) -> tuple[str, str]:
    clip = ClipIdentity.from_key(key)
    return clip.camera_position, clip.walking_direction


def _legacy_estimate(
    clip: dict, model: str, path: Path | None, config: PoseCadenceConfig
) -> ClipEstimate:
    """資料集骨架切到共同區間後的步頻。"""

    key = clip["clip_key"]
    if not clip["aligned"]:
        return ClipEstimate(model, key, None, REASON_NOT_ALIGNED)
    placed = clip["models"].get(model)
    if path is None or placed is None:
        return ClipEstimate(model, key, None, REASON_NO_SKELETON)
    if placed["reason"]:
        return ClipEstimate(model, key, None, placed["reason"])
    # 區間是影片時間；換成真實秒數，再換到這份骨架自己的時間。
    start_s, end_s = RealTimeMap(**clip["clock"]).to_real([clip["start_s"], clip["end_s"]])
    try:
        sequence = slice_pose_sequence(
            load_pose_csv(path),
            float(start_s) - placed["offset_s"] - 1e-6,
            float(end_s) - placed["offset_s"] + 1e-6,
        )
    except StageError as exc:
        return ClipEstimate(model, key, None, exc.reason)
    result = measure_sequence(sequence, PRIMARY_SIGNAL, config)
    return ClipEstimate(model, key, result.cadence_steps_min, result.reason, result.flags)


def _new_estimates(
    rows: Sequence[dict], keys: set[str]
) -> tuple[list[ClipEstimate], list[ClipEstimate]]:
    """（腳踝的主要結果, 其他足部關節點的結果）。

    選不出走路的人時，步頻結果只有腳踝一列；足部關節點沿用同一個原因。
    """

    by_signal: dict[str, dict[str, ClipEstimate]] = {}
    for row in rows:
        if row["clip_key"] in keys:
            signal = row["signal"]
            name = row["model"] if signal == PRIMARY_SIGNAL else f"{row['model']} {signal}"
            by_signal.setdefault(signal, {})[row["clip_key"]] = ClipEstimate(
                name, row["clip_key"], row["cadence_steps_min"], row["reason"], tuple(row["flags"])
            )
    primary = by_signal.pop(PRIMARY_SIGNAL)
    feet = []
    for own in by_signal.values():
        name = next(iter(own.values())).model
        feet += [
            own.get(key) or ClipEstimate(name, key, None, ankle.reason or REASON_NO_JOINT)
            for key, ankle in primary.items()
        ]
    return list(primary.values()), feet


def _by_group(
    estimates: Sequence[ClipEstimate], references: dict[str, float], keys: set[str]
) -> dict[str, dict[str, dict]]:
    return {
        group: _table(estimates, references, {key for key in keys if group in _groups(key)})
        for group in ("front", "back", "top", "bottom")
    }


def _table(
    estimates: Sequence[ClipEstimate], references: dict[str, float], keys: set[str]
) -> dict[str, dict]:
    return {
        model: asdict(summary)
        for model, summary in compare_models(estimates, references, keys).items()
    }


if __name__ == "__main__":
    sys.exit(main())
