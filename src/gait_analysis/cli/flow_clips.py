"""對已對上影片的每趟走路算光流步頻，每種參數組合各一筆。

只讀影片與對時結果，不讀參考步頻；選哪一種方法與參數由 ``flow-validate`` 決定。光流只
計算一次，各組合共用。

Usage:
    uv run gait flow-clips --method dis --alignment data/derived/runs/clip_alignment.json \
        --videos-dir data/derived/toaga_videos --out data/derived/runs/flow_clips_dis.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING

from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    package_versions,
    write_json_atomic,
)
from gait_analysis.walker import ClipSpan

if TYPE_CHECKING:
    from gait_analysis.flow_cadence import FlowCadence
    from gait_analysis.flow_methods import FlowMethod
    from gait_analysis.video import VideoDecodeConfig

    Job = tuple[Path, ClipSpan, VideoDecodeConfig]

REPO_ROOT = Path(__file__).resolve().parents[3]
DIS_WORKERS = 4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("dis", "raft"), required=True, help="光流方法")
    parser.add_argument("--alignment", type=Path, required=True, help="對時結果 JSON")
    parser.add_argument("--videos-dir", type=Path, required=True, help="來源影片的資料夾")
    parser.add_argument("--out", type=Path, required=True, help="光流步頻結果 JSON")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda", help="RAFT 使用")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        from gait_analysis.flow_cadence import settings_grid
        from gait_analysis.flow_methods import make_flow_method
        from gait_analysis.video import VideoDecodeConfig
    except ModuleNotFoundError as exc:
        parser.error(f"缺少影像套件 {exc.name}；請先執行 uv sync --group vision --group flow")

    alignment = json.loads(args.alignment.read_text(encoding="utf-8"))
    clips = [clip for clip in alignment["clips"] if clip["aligned"]]
    if not clips:
        parser.error("對時結果中沒有對上的走路")
    videos = sorted({args.videos_dir / f"{clip['video']}.mp4" for clip in clips})
    missing = [video.name for video in videos if not video.is_file()]
    if missing:
        parser.error(f"找不到影片：{', '.join(missing)}")
    weights_dir = args.repo_root / "data" / "derived" / "models"
    try:
        method = make_flow_method(args.method, weights_dir, device=args.device)
    except ModuleNotFoundError as exc:
        parser.error(f"缺少光流套件 {exc.name}；請先執行 uv sync --group vision --group flow")
    except StageError as exc:
        parser.error(str(exc))
    # 兩種方法讀同樣的彩色影格，灰階由它轉換，比較才公平。
    decode = VideoDecodeConfig(keep_colour=True)
    grid = settings_grid()
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "method": args.method,
            "method_settings": method.settings,
            "decode": asdict(decode),
            "settings": {name: asdict(config) for name, config in grid.items()},
        },
        input_paths=[args.alignment, *videos],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "flow_clips", "reference_cadence_used": False, "view": "frontal"},
    )
    manifest.packages.update(package_versions(("av", "opencv-python-headless")))
    manifest.packages.update(method.packages)

    jobs = [
        (args.videos_dir / f"{clip['video']}.mp4", ClipSpan.from_alignment(clip), decode)
        for clip in clips
    ]
    if args.method == "dis" and len(jobs) > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(min(DIS_WORKERS, len(jobs)), mp_context=context) as pool:
            measured = list(pool.map(_measure_dis, jobs))
    else:
        measured = [_measure(job, method) for job in jobs]
    rows = [
        {
            "clip_key": clip["clip_key"],
            "video": clip["video"],
            "view": "frontal",
            "in_report_analysis": clip["in_report_analysis"],
            "settings": {name: asdict(result) for name, result in zip(grid, results, strict=True)},
        }
        for clip, results in zip(clips, measured, strict=True)
    ]
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "alignment_run_id": alignment["run_id"],
        "method": args.method,
        "method_settings": method.settings,
        "settings": {name: asdict(config) for name, config in grid.items()},
        "decode": asdict(decode),
        "calibration_status": "not_applicable",
        "not_aligned": [c["clip_key"] for c in alignment["clips"] if not c["aligned"]],
        "clips": rows,
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    accepted = {name: sum(row["settings"][name]["status"] == "ok" for row in rows) for name in grid}
    print(json.dumps({"n_clips": len(rows), "accepted": accepted}, indent=2))
    return 0


def _measure_dis(job: Job) -> tuple[FlowCadence, ...]:
    from gait_analysis.flow_methods import DisFlow

    return _measure(job, DisFlow())


def _measure(job: Job, method: FlowMethod) -> tuple[FlowCadence, ...]:
    from gait_analysis.flow_cadence import measure_flow_cadences, rejected_decode, settings_grid
    from gait_analysis.video import VideoDecodeError, decode_video

    path, span, decode = job
    configs = tuple(settings_grid().values())
    try:
        video = decode_video(path, decode, start_s=span.start_s, end_s=span.end_s, clock=span.clock)
    except VideoDecodeError as exc:
        return (rejected_decode(exc, "frontal"),) * len(configs)
    return measure_flow_cadences(video, configs, method, view="frontal")


if __name__ == "__main__":
    sys.exit(main())
