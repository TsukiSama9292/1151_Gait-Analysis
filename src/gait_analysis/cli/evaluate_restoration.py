"""在沒訓練過的 REDS 影片上比較修復網路，並依凍結的標準判定 S2。

完整版與對照組以種子配對，同一個種子的兩個網路必須只差動作目標；否則拒絕比較。凍結的判定只看最小的
種子。只換種子也會讓網路不同，所以另外檢查：每個種子的方向是否一致，以及動作目標的效果是否大於
「同一版本、不同種子」之間的差距。

Usage:
    uv run gait evaluate-restoration --reds-zip data/external/reds/val_sharp.zip \
        --full data/derived/restoration/full-0 data/derived/restoration/full-1 \
        --ablation data/derived/restoration/no_motion-0 data/derived/restoration/no_motion-1 \
        --restoration-choice results/restoration_choice.json --out results/restoration_reds.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any

from gait_analysis.conditions import (
    CLASSICAL,
    CLEAN,
    DEGRADATION_SEED,
    DEGRADED_CONDITIONS,
    NO_RESTORATION,
)
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    package_versions,
    write_json_atomic,
)
from gait_analysis.participant_stats import MeanInterval

if TYPE_CHECKING:
    from gait_analysis.reds import RedsVideos
    from gait_analysis.restoration_eval import EvaluationConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
FULL, ABLATION = "full", "no_motion"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reds-zip", type=Path, required=True, help="REDS 清晰影片的壓縮檔")
    parser.add_argument("--videos", nargs="+", help="只評估這些影片；預設為全部")
    parser.add_argument(
        "--full", type=Path, nargs="+", required=True, help="完整版的訓練資料夾，每個種子一個"
    )
    parser.add_argument(
        "--ablation", type=Path, nargs="+", required=True, help="拿掉動作目標版，種子相同"
    )
    parser.add_argument("--restoration-choice", type=Path, help="傳統修復的選擇結果")
    parser.add_argument("--out", type=Path, required=True, help="評估結果 JSON")
    parser.add_argument("--pairs-per-video", type=int, default=8)
    parser.add_argument("--workers", type=int, default=1, help="同時評估幾支影片；不影響結果")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        from gait_analysis.reds import RedsVideos
        from gait_analysis.restoration_eval import (
            PRIMARY_METRIC,
            EvaluationConfig,
            paired_difference,
        )
        from gait_analysis.restoration_net import read_training
    except ModuleNotFoundError as exc:
        parser.error(f"缺少套件 {exc.name}；請先執行 uv sync --group vision --group flow")

    if args.workers < 1:
        parser.error("--workers 必須大於 0")
    try:
        versions = {
            FULL: [read_training(folder) for folder in args.full],
            ABLATION: [read_training(folder) for folder in args.ablation],
        }
        problem = _unfair(versions[FULL], versions[ABLATION])
        if problem:
            parser.error(problem)
        trained = {_arm(name, run): run for name, runs in versions.items() for run in runs}
        folders = {
            _arm(name, run): folder
            for name, own in ((FULL, args.full), (ABLATION, args.ablation))
            for run, folder in zip(versions[name], own, strict=True)
        }
        videos = RedsVideos(args.reds_zip, videos=args.videos)
        seen = {own for run in trained.values() for own in run["config"]["videos"].values()}
        if seen & set(videos.fingerprints.values()):
            parser.error("評估影片和訓練影片重複")
        config = EvaluationConfig(args.pairs_per_video)
    except (StageError, ValueError, OSError) as exc:
        parser.error(str(exc))
    chosen = {}
    if args.restoration_choice is not None:
        if not args.restoration_choice.is_file():
            parser.error(f"找不到檔案：{args.restoration_choice}")
        choice = json.loads(args.restoration_choice.read_text(encoding="utf-8"))
        if choice["git_dirty"]:
            parser.error("修復方法的選擇結果來自尚未提交的程式碼")
        chosen = choice["chosen"]

    classical = {kind: own["config"] for kind, own in chosen.items()}

    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "evaluation": asdict(config),
            "videos": videos.fingerprints,
            "primary_metric": PRIMARY_METRIC,
            "networks": {name: run["config_sha256"] for name, run in trained.items()},
            "classical": classical,
        },
        input_paths=[
            args.reds_zip,
            *(folder / "network.pt" for folder in folders.values()),
            *([args.restoration_choice] if args.restoration_choice else []),
        ],
        seed=DEGRADATION_SEED,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={
            "stage": "evaluate_restoration",
            "dataset": "REDS, CC BY 4.0",
            "participant_data_used": False,
            "device": args.device,
            "workers": args.workers,
        },
    )
    manifest.packages.update(package_versions(("torch", "torchvision", "opencv-python-headless")))
    evaluate = partial(
        _evaluate_video,
        videos=videos,
        networks={name: folder / "network.pt" for name, folder in folders.items()},
        classical=classical,
        config=config,
        device=args.device,
    )
    rows = []
    context = multiprocessing.get_context("spawn")
    try:
        with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
            for row in pool.map(evaluate, videos.names):
                rows.append(row)
                print(json.dumps({"video": row["video"], "done": len(rows)}), flush=True)
    except StageError as exc:
        parser.error(str(exc))

    metrics = list(rows[0]["conditions"][CLEAN][NO_RESTORATION])
    seeds = sorted(run["config"]["training"]["seed"] for run in versions[FULL])
    arms = {name: [f"{name}/seed-{seed}" for seed in seeds] for name in versions}

    def compare(first: list[str], second: list[str]) -> dict:
        groups = {"six_conditions": DEGRADED_CONDITIONS}
        groups |= {condition: (condition,) for condition in (CLEAN, *DEGRADED_CONDITIONS)}
        return {
            group: {
                metric: _as_dict(
                    paired_difference(rows, first, second, metric, conditions=conditions)
                )
                for metric in metrics
            }
            for group, conditions in groups.items()
            # 傳統方法只用在劣化影片。
            if CLEAN not in conditions or [CLASSICAL] not in (first, second)
        }

    by_seed = {
        f"seed-{seed}": compare([full], [ablation])
        for seed, full, ablation in zip(seeds, arms[FULL], arms[ABLATION], strict=True)
    }
    seed_gaps = {
        f"{first}_minus_{second}": compare([first], [second])
        for own in arms.values()
        for first, second in combinations(own, 2)
    }
    references = [NO_RESTORATION, *([CLASSICAL] if chosen else [])]
    comparisons = {
        f"{FULL}_minus_{ABLATION}": compare(arms[FULL], arms[ABLATION]),
        **{f"{FULL}_minus_{other}": compare(arms[FULL], [other]) for other in references},
    }

    def primary(comparison: dict) -> dict:
        return comparison["six_conditions"][PRIMARY_METRIC]

    frozen = primary(by_seed[f"seed-{seeds[0]}"])
    effect = primary(comparisons[f"{FULL}_minus_{ABLATION}"])["mean"]
    s2 = {
        "metric": PRIMARY_METRIC,
        "difference": frozen,
        "passed": frozen["high"] is not None and frozen["high"] < 0.0,
        # 以下兩項不屬於凍結的標準；只有一個種子時無法檢查。
        "every_seed_improves": None,
        "larger_than_seed_gaps": None,
    }
    if seed_gaps:
        s2["every_seed_improves"] = all(primary(own)["mean"] < 0.0 for own in by_seed.values())
        largest_gap = max(abs(primary(own)["mean"]) for own in seed_gaps.values())
        s2["larger_than_seed_gaps"] = effect < 0.0 and abs(effect) > largest_gap
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "training_run_ids": {name: run["run_id"] for name, run in trained.items()},
        "ablation_run_ids": sorted(run["run_id"] for run in versions[ABLATION]),
        "video_fingerprints": videos.fingerprints,
        "primary_metric": PRIMARY_METRIC,
        "motion_weight": versions[FULL][0]["config"]["training"]["motion_weight"],
        "training_steps": versions[FULL][0]["config"]["training"]["steps"],
        "s2": s2,
        "comparisons": comparisons,
        "full_minus_no_motion_by_seed": by_seed,
        "same_version_seed_gaps": seed_gaps,
        "videos": rows,
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps(s2, indent=2))
    return 0


def _evaluate_video(
    name: str,
    *,
    videos: RedsVideos,
    networks: dict[str, Path],
    classical: dict[str, dict[str, Any]],
    config: EvaluationConfig,
    device: str,
) -> dict[str, Any]:
    """一支影片的結果。在自己的行程中載入網路，所以可以同時處理多支影片。"""

    from gait_analysis.restoration import RestorationConfig, restore_frames
    from gait_analysis.restoration_eval import evaluate_video
    from gait_analysis.restoration_net import load_network, restore_with_network

    loaded = {
        arm: partial(restore_with_network, network=load_network(path, device=device))
        for arm, path in networks.items()
    }
    restorers = {condition: dict(loaded) for condition in (CLEAN, *DEGRADED_CONDITIONS)}
    if classical:
        for condition in DEGRADED_CONDITIONS:
            own = RestorationConfig(**classical[condition.split("-")[0]])
            restorers[condition][CLASSICAL] = partial(restore_frames, config=own)
    return evaluate_video(videos, name, restorers, config)


def _arm(version: str, run: dict) -> str:
    return f"{version}/seed-{run['config']['training']['seed']}"


def _unfair(full: list[dict], ablation: list[dict]) -> str | None:
    """同一個種子的兩個網路只能差動作目標；同一版本的網路只能差種子。"""

    from gait_analysis.restoration_net import training_settings

    runs = [*full, *ablation]
    if any(run["git_dirty"] for run in runs):
        return "有網路是用尚未提交的程式碼訓練的"
    weights = [
        {run["config"]["training"]["motion_weight"] for run in own} for own in (full, ablation)
    ]
    if len(weights[0]) != 1 or min(weights[0]) <= 0.0 or weights[1] != {0.0}:
        return "完整版必須有相同的動作目標，對照組必須沒有"
    seeds = [sorted(run["config"]["training"]["seed"] for run in own) for own in (full, ablation)]
    if seeds[0] != seeds[1] or len(set(seeds[0])) != len(seeds[0]):
        return "完整版與對照組的種子必須相同，而且不能重複"
    # 種子與動作目標已經檢查過，其餘設定全部必須相同。
    varied = ("motion_weight", "seed")
    settings = [training_settings(run, without=varied) for run in runs]
    if any(own != settings[0] for own in settings):
        return "除了動作目標與種子，還有其他設定不同"
    return None


def _as_dict(interval: MeanInterval | None) -> dict | None:
    """這裡的統計單位是影片，不是參與者。"""

    if interval is None:
        return None
    own = asdict(interval)
    return {"n_videos": own.pop("n_participants"), **own}


if __name__ == "__main__":
    sys.exit(main())
