"""把一段來源影片變成有雜訊、太暗或動態模糊的版本，參數固定、可重現。

影格先縮小到 960 像素高再劣化。輸出為無損 MP4，旁邊附上影像品質（PSNR、SSIM）
與執行清單。每段影片與每種條件各用一組雜訊。含有真人的輸出屬於參與者資料，只能
留在本機。

Usage:
    uv run gait degrade --video <影片> --condition noise-severe --out <輸出.mp4>
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict
from itertools import tee
from pathlib import Path

from gait_analysis.conditions import DEGRADATION_SEED
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    package_versions,
    write_json_atomic,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="來源影片（只讀取，不修改）")
    parser.add_argument("--condition", required=True, help="劣化條件，例如 noise-severe")
    parser.add_argument("--out", type=Path, required=True, help="輸出影片（.mp4）")
    parser.add_argument("--height", type=int, default=None, help="影格高度上限（預設 960）")
    parser.add_argument("--start-s", type=float, default=0.0, help="起點（秒）")
    parser.add_argument("--end-s", type=float, default=math.inf, help="終點（秒），不含")
    parser.add_argument("--seed", type=int, default=DEGRADATION_SEED)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        from gait_analysis.degradation import (
            FROZEN_CONDITIONS,
            WORKING_HEIGHT_PX,
            clip_seed,
            degrade_frames,
        )
        from gait_analysis.image_quality import QualitySummary
        from gait_analysis.video import (
            VideoDecodeError,
            declared_frame_count,
            read_frames,
            write_lossless_video,
        )
    except ModuleNotFoundError as exc:
        parser.error(f"缺少影像套件 {exc.name}；請先執行 uv sync --group vision")

    height_px = WORKING_HEIGHT_PX if args.height is None else args.height
    if args.condition not in FROZEN_CONDITIONS:
        parser.error(f"未知的劣化條件；可用：{', '.join(FROZEN_CONDITIONS)}")
    if height_px < 1:
        parser.error("--height 必須大於 0")
    if not 0.0 <= args.start_s < args.end_s:
        parser.error("時間範圍必須符合 0 <= start < end")
    if not args.video.is_file():
        parser.error(f"找不到影片：{args.video}")
    if args.out.suffix != ".mp4":
        parser.error("輸出檔名必須以 .mp4 結尾")
    report_path = args.out.with_suffix(".json")
    manifest_path = args.out.with_suffix(".manifest.json")
    outputs = (args.out, report_path, manifest_path)
    if args.video.resolve() in {path.resolve() for path in outputs}:
        parser.error("輸出位置和來源影片相同；原始影片不得覆寫")

    config = FROZEN_CONDITIONS[args.condition]
    end_s = None if math.isinf(args.end_s) else args.end_s
    seed = clip_seed(args.seed, args.condition, args.video.name, args.start_s)
    manifest = new_run_manifest(
        config={
            "condition": args.condition,
            "degradation": asdict(config),
            "height_px": height_px,
            "start_s": args.start_s,
            "end_s": end_s,
        },
        input_paths=[args.video],
        seed=args.seed,
        repo_root=args.repo_root,
        ignore_paths=list(outputs),
        notes={"stage": "degrade", "clip_seed": seed},
    )
    manifest.packages.update(package_versions(("av", "opencv-python-headless")))

    # 逐格處理：長影片不必整段放進記憶體。
    summary = QualitySummary()
    source_times_s: list[float] = []

    def degraded_frames():
        source = read_frames(args.video, height_px=height_px, start_s=args.start_s, end_s=end_s)
        frames, inputs = tee(source)
        images = degrade_frames((frame.image for frame in inputs), config, seed=seed)
        for frame, image in zip(frames, images, strict=True):
            source_times_s.append(frame.source_time_s)
            summary.add(frame.image, image)
            yield frame.time_s, image

    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(f".{args.out.stem}.partial.mp4")
    try:
        write_lossless_video(partial, degraded_frames())
        partial.replace(args.out)
    except VideoDecodeError as exc:
        print(exc, file=sys.stderr)
        return 1
    finally:
        partial.unlink(missing_ok=True)

    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "condition": args.condition,
        "n_frames": len(source_times_s),
        "source_start_s": source_times_s[0],
        "quality": summary.as_dict(),
    }
    write_json_atomic(report_path, payload)
    for path in (args.out, report_path):
        manifest.record_output(path, display_path=display_path(path, args.repo_root))
    manifest.notes["frames"] = {
        "source_expected": declared_frame_count(args.video),
        "written": len(source_times_s),
    }
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
