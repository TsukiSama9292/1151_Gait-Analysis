"""產生研究論文與簡報共用的圖。

修復對照圖固定取 REDS 第一支驗證影片正中間的那一格，不挑選看起來最好的影格；只取畫面下緣中央，
也就是腿的位置，不會拍到路人的臉。REDS 是 CC BY 4.0 的公開影片，圖中沒有任何參與者影像。

Usage:
    uv run gait research-figures --reds data/external/reds/val_sharp.zip \
        --network data/derived/restoration/full-0/network.pt --out-dir results/figures
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from gait_analysis.conditions import DEGRADATION_KINDS, DEGRADATION_SEED
from gait_analysis.degradation import FROZEN_CONDITIONS, clip_seed, degrade_frames
from gait_analysis.errors import StageError
from gait_analysis.manifest import display_path, new_run_manifest, package_versions
from gait_analysis.reds import RedsVideos
from gait_analysis.research_figures import (
    CONDITION_LABELS,
    FIGURES_MANIFEST,
    crop_lower_middle,
    draw_example_grid,
    draw_loss_changes,
    draw_measurement_flow,
)
from gait_analysis.restoration import RestorationConfig, restore_frames
from gait_analysis.restoration_net import WINDOW_FRAMES, load_network, restore_with_network

REPO_ROOT = Path(__file__).resolve().parents[3]
CROP_WIDTH_PX, CROP_HEIGHT_PX = 640, 360


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--reds", type=Path, required=True, help="REDS 驗證影片的壓縮檔")
    parser.add_argument("--network", type=Path, required=True, help="自有網路（種子 0）的權重")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    comparison_path = args.results / "restoration_comparison.json"
    choice_path = args.results / "restoration_choice.json"
    manifest = new_run_manifest(
        config={"crop_px": [CROP_WIDTH_PX, CROP_HEIGHT_PX], "seed": DEGRADATION_SEED},
        input_paths=[comparison_path, choice_path, args.network, args.reds],
        seed=DEGRADATION_SEED,
        repo_root=args.repo_root,
        ignore_paths=[args.out_dir],
        notes={"stage": "research_figures", "example_source": "REDS, CC BY 4.0"},
    )
    manifest.packages.update(package_versions(("torch", "opencv-python-headless")))
    videos = RedsVideos(args.reds)
    name = videos.names[0]
    start = (videos.n_frames(name) - WINDOW_FRAMES) // 2
    manifest.notes["example"] = {"video": name, "frame": start + WINDOW_FRAMES // 2}
    chosen = json.loads(choice_path.read_text(encoding="utf-8"))["chosen"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        # 全部畫好才一起換上，避免新舊的圖混在一起。
        with tempfile.TemporaryDirectory(prefix=".figures-", dir=args.out_dir) as folder:
            staging = Path(folder)
            draw_measurement_flow(staging / "measurement-flow.png")
            comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
            draw_loss_changes(comparison, staging / "loss-changes.png")
            rows = _example_rows(
                videos.read(name, start, WINDOW_FRAMES), chosen, args.network, name
            )
            draw_example_grid(rows, staging / "restoration-example.png")
            outputs = [path.replace(args.out_dir / path.name) for path in sorted(staging.iterdir())]
    except StageError as exc:
        parser.error(str(exc))
    for path in outputs:
        manifest.record_output(path, display_path=display_path(path, args.repo_root))
    manifest.mark_finished()
    manifest.write(args.out_dir / FIGURES_MANIFEST)
    print(json.dumps([str(path) for path in outputs], indent=2))
    return 0


def _example_rows(
    clean: list[np.ndarray], chosen: dict[str, Any], network_path: Path, video: str
) -> list[tuple[str, list[np.ndarray]]]:
    """三種重度劣化各一列：清晰、變差、傳統方法與自有網路的中間那格。"""

    network = load_network(network_path, device="cpu")
    rows = []
    for kind in DEGRADATION_KINDS:
        condition = f"{kind}-severe"
        seed = clip_seed(DEGRADATION_SEED, condition, video, 0.0)
        degraded = list(degrade_frames(clean, FROZEN_CONDITIONS[condition], seed=seed))
        versions = (
            clean,
            degraded,
            list(restore_frames(degraded, RestorationConfig(**chosen[kind]["config"]))),
            list(restore_with_network(degraded, network)),
        )
        middle = [
            crop_lower_middle(
                frames[WINDOW_FRAMES // 2], width=CROP_WIDTH_PX, height=CROP_HEIGHT_PX
            )
            for frames in versions
        ]
        rows.append((CONDITION_LABELS[condition].split("・")[0], middle))
    return rows


if __name__ == "__main__":
    sys.exit(main())
