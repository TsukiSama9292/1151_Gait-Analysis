"""用 REDS 公開影片，替每種劣化選一種傳統修復方法；規則見 ``restoration_choice``。

影格直接從下載的壓縮檔讀取，不解壓縮。結果同時列出每個候選的品質，以及用在清晰影片時損失多少。

Usage:
    uv run gait choose-restoration --reds-zip data/external/reds/val_sharp.zip \
        --out results/restoration_choice.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, Any

from gait_analysis.conditions import CLEAN, DEGRADATION_SEED, NO_RESTORATION
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    package_versions,
    write_json_atomic,
)
from gait_analysis.restoration_choice import QualityScore, choose_by_rank

if TYPE_CHECKING:
    from gait_analysis.reds import RedsVideos

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reds-zip", type=Path, required=True, help="REDS 的 val_sharp.zip")
    parser.add_argument("--out", type=Path, required=True, help="選擇結果 JSON")
    parser.add_argument("--frame-step", type=int, default=20, help="每支影片每幾格取一格")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        from gait_analysis.degradation import FROZEN_CONDITIONS
        from gait_analysis.reds import RedsVideos
        from gait_analysis.restoration import CANDIDATES
    except ModuleNotFoundError as exc:
        parser.error(f"缺少影像套件 {exc.name}；請先執行 uv sync --group vision")
    if args.frame_step < 1 or args.workers < 1:
        parser.error("--frame-step 與 --workers 必須大於 0")
    try:
        videos = RedsVideos(args.reds_zip)
    except (OSError, StageError) as exc:
        parser.error(str(exc))

    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "conditions": {name: asdict(config) for name, config in FROZEN_CONDITIONS.items()},
            "candidates": {k: [asdict(c) for c in own] for k, own in CANDIDATES.items()},
            "frame_step": args.frame_step,
        },
        input_paths=[args.reds_zip],
        seed=DEGRADATION_SEED,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={
            "stage": "choose_restoration",
            "dataset": "REDS val_sharp, CC BY 4.0",
            "participant_data_used": False,
        },
    )
    manifest.packages.update(package_versions(("opencv-python-headless",)))

    context = multiprocessing.get_context("spawn")
    jobs = [(videos, name, args.frame_step) for name in videos.names]
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        per_video = list(pool.map(_score_video, jobs))
    quality = {
        condition: {
            candidate: _average([video[condition][candidate] for video in per_video])
            for candidate in own
        }
        for condition, own in per_video[0].items()
    }
    chosen = {}
    for kind, candidates in CANDIDATES.items():
        severities = [name for name, config in FROZEN_CONDITIONS.items() if config.kind == kind]
        averaged = {
            config.name: QualityScore(
                fmean(quality[condition][config.name]["psnr_db"] for condition in severities),
                fmean(quality[condition][config.name]["ssim"] for condition in severities),
            )
            for config in candidates
        }
        best = choose_by_rank(averaged)
        config = next(config for config in candidates if config.name == best)
        chosen[kind] = {
            "name": best,
            "config": asdict(config),
            "ranking": {name: asdict(score) for name, score in averaged.items()},
        }
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "n_videos": len(per_video),
        "chosen": chosen,
        "quality": quality,
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps({kind: own["name"] for kind, own in chosen.items()}))
    return 0


def _average(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """每支影片權重相同；和原圖完全相同的影格沒有 PSNR，另外計數。"""

    psnr = [row["psnr_db"] for row in rows if row["psnr_db"] is not None]
    return {
        "psnr_db": fmean(psnr) if psnr else None,
        "ssim": fmean(row["ssim"] for row in rows),
        "n_frames": sum(row["n_frames"] for row in rows),
        "n_unchanged_frames": sum(row["n_unchanged_frames"] for row in rows),
    }


def _score_video(job: tuple[RedsVideos, str, int]) -> dict[str, dict[str, dict[str, Any]]]:
    """一支影片在每種條件下，不修復與每個候選的品質。清晰影片套用全部候選。"""

    import cv2

    from gait_analysis.degradation import FROZEN_CONDITIONS, clip_seed, degrade_frames
    from gait_analysis.image_quality import QualitySummary
    from gait_analysis.restoration import CANDIDATES, restore_frames

    videos, name, step = job
    cv2.setNumThreads(1)
    start = (step - 1) // 2
    count = -(-(videos.n_frames(name) - start) // step)
    if count < 1:
        raise StageError("ingest", f"video {name} is shorter than half the frame step")
    clean = videos.read(name, start, count, step=step)

    def score(images) -> dict[str, Any]:
        summary = QualitySummary()
        for original, image in zip(clean, images, strict=True):
            summary.add(original, image)
        return summary.as_dict()

    everything = [config for own in CANDIDATES.values() for config in own]
    results = {CLEAN: {config.name: score(restore_frames(clean, config)) for config in everything}}
    for condition, degradation in FROZEN_CONDITIONS.items():
        seed = clip_seed(DEGRADATION_SEED, condition, name, 0.0)
        degraded = list(degrade_frames(clean, degradation, seed=seed))
        results[condition] = {NO_RESTORATION: score(degraded)}
        for config in CANDIDATES[degradation.kind]:
            results[condition][config.name] = score(restore_frames(degraded, config))
    return results


if __name__ == "__main__":
    sys.exit(main())
