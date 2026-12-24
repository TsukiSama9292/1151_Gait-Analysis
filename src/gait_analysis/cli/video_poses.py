"""用 RTMPose 找出影片每格所有人的關節點，存成姿態檔。

可一次處理多支影片，模型只載入一次。中斷後重跑，會略過設定與影片都沒變的部分。
姿態檔屬於參與者資料，只能留在本機。

Usage:
    uv run gait video-poses --video <影片> [<影片> ...] --out-dir data/derived/video_poses
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    RunManifest,
    display_path,
    new_run_manifest,
    package_versions,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, nargs="+", required=True, help="來源影片")
    parser.add_argument("--out-dir", type=Path, required=True, help="姿態檔的資料夾")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        from gait_analysis.rtmpose import RtmPoseConfig, RtmPoseRunner
        from gait_analysis.video import declared_frame_count
        from gait_analysis.video_poses import save_video_poses
    except ModuleNotFoundError as exc:
        parser.error(f"缺少影像套件 {exc.name}；請先執行 uv sync --group vision --group pose")

    for video in args.video:
        if not video.is_file():
            parser.error(f"找不到影片：{video}")
    if len({video.stem for video in args.video}) != len(args.video):
        parser.error("影片檔名重複，姿態檔會互相覆寫")
    config = RtmPoseConfig(device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for video in args.video:
        out = args.out_dir / f"{video.stem}.npz"
        manifest_path = out.with_suffix(".manifest.json")
        manifest = new_run_manifest(
            config=asdict(config),
            input_paths=[video],
            seed=0,
            repo_root=args.repo_root,
            ignore_paths=[out, manifest_path],
            notes={"stage": "pose", "calibration_status": "pixels_only"},
        )
        if _is_current(out, manifest_path, manifest):
            print(json.dumps({"video": video.name, "skipped": "up_to_date"}), flush=True)
        else:
            jobs.append((video, out, manifest_path, manifest))
    if not jobs:
        return 0

    try:
        runner = RtmPoseRunner(config, args.repo_root / "data" / "derived" / "models")
    except ModuleNotFoundError as exc:
        parser.error(f"缺少姿態套件 {exc.name}；請先執行 uv sync --group vision --group pose")
    except StageError as exc:
        print(exc, file=sys.stderr)
        return 1

    n_failed = 0
    for video, out, manifest_path, manifest in jobs:
        started = time.monotonic()
        try:
            poses = runner.run(video)
        except StageError as exc:
            print(f"{video.name}: {exc}", file=sys.stderr)
            n_failed += 1
            continue
        save_video_poses(out, poses)
        expected = declared_frame_count(video)
        frames = {
            "expected": expected,
            "decoded": poses.n_frames,
            "with_person": len(set(poses.person_frame.tolist())),
        }
        manifest.notes["model"] = poses.model
        manifest.notes["frames"] = frames
        manifest.notes["frames_per_s"] = round(poses.n_frames / (time.monotonic() - started), 1)
        manifest.notes["flags"] = (
            ["frames_dropped"] if expected is not None and poses.n_frames < expected else []
        )
        manifest.packages.update(
            package_versions(("av", "opencv-python-headless", "rtmlib", "onnxruntime-gpu"))
        )
        manifest.record_output(out, display_path=display_path(out, args.repo_root))
        manifest.mark_finished()
        manifest.write(manifest_path)
        print(json.dumps({"video": video.name, **frames, **_speed(manifest)}), flush=True)
    return 1 if n_failed else 0


def _speed(manifest: RunManifest) -> dict[str, object]:
    return {key: manifest.notes[key] for key in ("frames_per_s", "flags")}


def _is_current(out: Path, manifest_path: Path, wanted: RunManifest) -> bool:
    """已有的姿態檔是否來自相同影片與相同設定，而且內容沒有被改過。"""

    if not out.is_file() or not manifest_path.is_file():
        return False
    saved = json.loads(manifest_path.read_text(encoding="utf-8"))
    return (
        saved.get("config_sha256") == wanted.config_sha256
        and [record["sha256"] for record in saved["inputs"]] == [r.sha256 for r in wanted.inputs]
        and [record["sha256"] for record in saved["outputs"]] == [sha256_file(out)]
    )


if __name__ == "__main__":
    sys.exit(main())
