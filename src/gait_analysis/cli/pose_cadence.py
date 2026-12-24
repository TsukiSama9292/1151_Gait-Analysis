"""用影片姿態檔算步頻，演算法參數和期末報告相同。

主要結果用腳踝；姿態模型有足跟、腳趾時另外列出。時間區間是新舊方法的共同區間，並換算
成真實秒數。不讀參考步頻；沒有對上影片的走路會列出原因。

Usage:
    uv run gait pose-cadence --poses-dir data/derived/video_poses \
        --alignment results/clip_alignment.json --out results/pose_cadence_rtmpose.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from gait_analysis.capture_clock import RealTimeMap
from gait_analysis.errors import StageError
from gait_analysis.manifest import display_path, new_run_manifest, write_json_atomic
from gait_analysis.pose_cadence import (
    PRIMARY_SIGNAL,
    REASON_NOT_ALIGNED,
    ClipSpan,
    PoseCadence,
    PoseCadenceConfig,
    measure_clip,
    rejected,
)
from gait_analysis.video_poses import VideoPoses, load_video_poses
from gait_analysis.walker import ClipIdentity

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses-dir", type=Path, required=True, help="影片姿態檔的資料夾")
    parser.add_argument("--alignment", type=Path, required=True, help="對時結果 JSON")
    parser.add_argument("--out", type=Path, required=True, help="步頻結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    alignment = json.loads(args.alignment.read_text(encoding="utf-8"))
    clips = alignment["clips"]
    if not clips:
        parser.error("對時結果中沒有任何走路")
    paths = {clip["video"]: args.poses_dir / f"{clip['video']}.npz" for clip in clips}
    config = PoseCadenceConfig()
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config=asdict(config),
        input_paths=[args.alignment, *(path for path in paths.values() if path.is_file())],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={
            "stage": "pose_cadence",
            "reference_cadence_used": False,
            "calibration_status": "not_applicable",
        },
    )

    rows, models = [], set()
    for name, path in sorted(paths.items()):
        try:
            poses: VideoPoses | StageError = load_video_poses(path)
            models.add(poses.model)
        except StageError as exc:
            poses = exc
        for clip in clips:
            if clip["video"] == name:
                rows += [_row(clip, result) for result in _results(clip, poses, config)]
    if len(models) != 1:
        parser.error(
            f"一個資料夾只能放一個模型的姿態檔，找到：{sorted(models) or '沒有可讀的檔案'}"
        )
    model = models.pop()
    rows = [{"model": model, **row} for row in rows]
    primary = [row for row in rows if row["signal"] == PRIMARY_SIGNAL]
    manifest.notes["pose_model"] = model
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "pose_model": model,
        "alignment_run_id": alignment["run_id"],
        "primary_signal": PRIMARY_SIGNAL,
        "all_trials": _summary(primary),
        "report_analysis": _summary([row for row in primary if row["in_report_analysis"]]),
        "clips": rows,
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps({k: payload[k] for k in ("all_trials", "report_analysis")}, indent=2))
    return 0


def _results(
    clip: dict, poses: VideoPoses | StageError, config: PoseCadenceConfig
) -> tuple[PoseCadence, ...]:
    if not clip["aligned"]:
        return (rejected(PRIMARY_SIGNAL, StageError("track", REASON_NOT_ALIGNED)),)
    if isinstance(poses, StageError):
        return (rejected(PRIMARY_SIGNAL, poses),)
    span = ClipSpan(
        ClipIdentity.from_key(clip["clip_key"]),
        clip["start_s"],
        clip["end_s"],
        RealTimeMap(**clip["clock"]),
    )
    return measure_clip(poses, span, config)


def _row(clip: dict, result: PoseCadence) -> dict[str, object]:
    kept = ("clip_key", "video", "view", "in_report_analysis", "start_s", "end_s")
    return {**{key: clip[key] for key in kept}, **asdict(result)}


def _summary(rows: list[dict]) -> dict[str, object]:
    return {
        "n_clips": len(rows),
        "n_measured": sum(row["cadence_steps_min"] is not None for row in rows),
        "rejected": dict(Counter(row["reason"] for row in rows if row["reason"])),
        "flags": dict(Counter(flag for row in rows for flag in row["flags"])),
    }


if __name__ == "__main__":
    sys.exit(main())
