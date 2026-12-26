"""找出資料集每趟走路在原始影片中的起點，讓新舊方法比較同一段。

只用骨架位置比對，不讀參考步頻。對不準的片段會列出原因。``--analysis-clips`` 指定
期末報告用的可靠度結果，只讀其中的片段名稱，用來標出那 100 段。

Usage:
    uv run gait align-clips --poses-dir data/derived/video_poses \
        --pose-csv-dir data/external/toaga --analysis-clips results/reliability.json \
        --out data/derived/runs/clip_alignment.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from gait_analysis.alignment import AlignmentConfig, ClipAlignment, align_recording
from gait_analysis.errors import StageError
from gait_analysis.events import clip_key
from gait_analysis.manifest import display_path, new_run_manifest, write_json_atomic
from gait_analysis.pose import load_pose_csv
from gait_analysis.video_poses import load_video_poses

REPO_ROOT = Path(__file__).resolve().parents[3]
REASON_NO_POSES = "video_poses_unavailable"
MAX_WORKERS = 6

# 片段 -> 舊模型 -> 骨架 CSV
TrialFiles = dict[str, dict[str, Path]]
AlignmentJob = tuple[Path, TrialFiles, AlignmentConfig]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses-dir", type=Path, required=True, help="影片姿態檔的資料夾")
    parser.add_argument("--pose-csv-dir", type=Path, required=True, help="資料集骨架 CSV 的資料夾")
    parser.add_argument("--analysis-clips", type=Path, help="標出報告所用片段的可靠度結果 JSON")
    parser.add_argument("--out", type=Path, required=True, help="對時結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    recordings: dict[str, TrialFiles] = defaultdict(lambda: defaultdict(dict))
    csv_paths, unreadable = [], []
    for path in sorted(args.pose_csv_dir.rglob("*-*-*-*-*.csv")):
        try:
            clip = load_pose_csv(path)
        except StageError as exc:
            unreadable.append({"file": path.name, "reason": exc.reason})
            continue
        csv_paths.append(path)
        key = clip_key(
            clip.participant_id, clip.camera_position, clip.walking_direction, clip.trial_index
        )
        recordings[f"{clip.participant_id}-{clip.camera_position}"][key][clip.model] = path
    if not recordings:
        parser.error(f"沒有找到骨架 CSV：{args.pose_csv_dir}")
    analysis_keys = _analysis_keys(args.analysis_clips) if args.analysis_clips else None

    config = AlignmentConfig()
    manifest_path = args.out.with_suffix(".manifest.json")
    pose_paths = {name: args.poses_dir / f"{name}.npz" for name in recordings}
    inputs = [*csv_paths, *(path for path in pose_paths.values() if path.is_file())]
    manifest = new_run_manifest(
        config=asdict(config),
        input_paths=inputs + ([args.analysis_clips] if args.analysis_clips else []),
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={
            "stage": "align",
            "reference_cadence_used": False,
            "calibration_status": "pixels_only",
        },
    )
    names = sorted(recordings)
    jobs = [(pose_paths[name], dict(recordings[name]), config) for name in names]
    rows = [
        {
            "clip_key": key,
            "video": name,
            "view": "frontal",
            "in_report_analysis": None if analysis_keys is None else key in analysis_keys,
            **asdict(result),
        }
        for name, results in zip(names, _run_jobs(jobs), strict=True)
        for key, result in results.items()
    ]
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "all_trials": _summary(rows),
        "report_analysis": _summary([row for row in rows if row["in_report_analysis"]]),
        "unreadable_files": unreadable,
        "clips": rows,
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps({k: payload[k] for k in ("all_trials", "report_analysis")}, indent=2))
    return 0


def _run_jobs(jobs: list[AlignmentJob]) -> list[dict[str, ClipAlignment]]:
    if len(jobs) == 1:
        return [_align_files(jobs[0])]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(min(MAX_WORKERS, len(jobs)), mp_context=context) as pool:
        return list(pool.map(_align_files, jobs))


def _align_files(job: AlignmentJob) -> dict[str, ClipAlignment]:
    """單一影片的對時；一支影片的檔案有問題，不影響其他影片。"""

    poses_path, trials, config = job
    if not poses_path.is_file():
        return {key: ClipAlignment(False, reason=REASON_NO_POSES) for key in sorted(trials)}
    try:
        video = load_video_poses(poses_path)
    except StageError as exc:
        return {key: ClipAlignment(False, reason=str(exc)) for key in sorted(trials)}
    clips = {
        key: {model: load_pose_csv(path) for model, path in files.items()}
        for key, files in trials.items()
    }
    return align_recording(clips, video, config)


def _analysis_keys(path: Path) -> set[str]:
    predictions = json.loads(path.read_text(encoding="utf-8"))["predictions"]
    return {row["clip_key"] for row in predictions}


def _summary(rows: list[dict]) -> dict[str, object]:
    excluded = Counter(
        f"{model}: {one['reason']}"
        for row in rows
        for model, one in (row["models"] or {}).items()
        if one["reason"]
    )
    return {
        "n_clips": len(rows),
        "n_aligned": sum(row["aligned"] for row in rows),
        "rejected": dict(Counter(row["reason"] for row in rows if not row["aligned"])),
        "models_not_aligned": dict(sorted(excluded.items())),
    }


if __name__ == "__main__":
    sys.exit(main())
