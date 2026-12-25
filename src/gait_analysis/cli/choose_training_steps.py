"""比較只差訓練步數的兩個試跑網路，選定正式訓練的步數；規則見 ``restoration_choice``。

兩個網路都沒有動作目標；影片必須是從訓練集保留、之後不拿來評分的影片（正式選擇用 220 到 239）。
規則只適用於 10,000 步對 30,000 步；其他步數只列出差距，不選步數。

Usage:
    uv run gait choose-training-steps --reds-zip data/external/reds/train_sharp.zip \
        --videos $(seq 220 239) --short data/derived/restoration/pilot/w0-10000 \
        --long data/derived/restoration/pilot/w0-30000 --out results/training_steps.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from functools import partial
from pathlib import Path

from gait_analysis.conditions import DEGRADATION_SEED, DEGRADED_CONDITIONS
from gait_analysis.errors import StageError
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    package_versions,
    write_json_atomic,
)
from gait_analysis.participant_stats import MeanInterval
from gait_analysis.restoration_choice import (
    LONG_PILOT_STEPS,
    QUALITY_METRIC,
    SHORT_PILOT_STEPS,
    WORTHWHILE_PSNR_GAIN_DB,
    choose_training_steps,
)

SHORT, LONG = "short", "long"
REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reds-zip", type=Path, required=True, help="REDS 清晰影片的壓縮檔")
    parser.add_argument("--videos", nargs="+", required=True, help="從訓練集保留的影片")
    parser.add_argument("--short", type=Path, required=True, help="步數較少的訓練資料夾")
    parser.add_argument("--long", type=Path, required=True, help="步數較多的訓練資料夾")
    parser.add_argument("--out", type=Path, required=True, help="選擇結果 JSON")
    parser.add_argument("--pairs-per-video", type=int, default=8)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        from gait_analysis.reds import RedsVideos
        from gait_analysis.restoration_eval import (
            EvaluationConfig,
            evaluate_video,
            paired_difference,
        )
        from gait_analysis.restoration_net import (
            load_network,
            read_training,
            restore_with_network,
            training_settings,
        )
    except ModuleNotFoundError as exc:
        parser.error(f"缺少套件 {exc.name}；請先執行 uv sync --group vision --group flow")

    folders = {SHORT: args.short, LONG: args.long}
    try:
        runs = {name: read_training(folder) for name, folder in folders.items()}
        if any(run["git_dirty"] for run in runs.values()):
            parser.error("有網路是用尚未提交的程式碼訓練的")
        if any(run["config"]["training"]["motion_weight"] != 0.0 for run in runs.values()):
            parser.error("兩個網路都必須沒有動作目標")
        steps = [run["config"]["training"]["steps"] for run in runs.values()]
        if steps[0] >= steps[1]:
            parser.error("--long 的步數必須比 --short 多")
        settings = [training_settings(run, without=("steps",)) for run in runs.values()]
        if settings[0] != settings[1]:
            parser.error("除了步數，還有其他設定不同")
        videos = RedsVideos(args.reds_zip, videos=args.videos)
        seen = set(runs[SHORT]["config"]["videos"].values())
        if seen & set(videos.fingerprints.values()):
            parser.error("評估影片和訓練影片重複")
        restorers = {
            name: partial(
                restore_with_network,
                network=load_network(folder / "network.pt", device=args.device),
            )
            for name, folder in folders.items()
        }
        config = EvaluationConfig(args.pairs_per_video)
    except (StageError, ValueError, OSError) as exc:
        parser.error(str(exc))

    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "evaluation": asdict(config),
            "videos": videos.fingerprints,
            "quality_metric": QUALITY_METRIC,
            "worthwhile_psnr_gain_db": WORTHWHILE_PSNR_GAIN_DB,
            "networks": {name: run["config_sha256"] for name, run in runs.items()},
        },
        input_paths=[args.reds_zip, *(folder / "network.pt" for folder in folders.values())],
        seed=DEGRADATION_SEED,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={
            "stage": "choose_training_steps",
            "dataset": "REDS, CC BY 4.0",
            "participant_data_used": False,
        },
    )
    manifest.packages.update(package_versions(("torch", "torchvision", "opencv-python-headless")))
    rows = []
    for name in videos.names:
        rows.append(
            evaluate_video(videos, name, dict.fromkeys(DEGRADED_CONDITIONS, restorers), config)
        )
        print(json.dumps({"video": name, "done": len(rows)}), flush=True)
    gain = paired_difference(rows, [LONG], [SHORT], QUALITY_METRIC)
    if gain is None:
        print("錯誤：沒有任何影片算得出畫質差距", file=sys.stderr)
        return 1
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "quality_metric": QUALITY_METRIC,
        "compared_steps": steps,
        "training_run_ids": {name: run["run_id"] for name, run in runs.items()},
        "psnr_gain_db": _as_dict(gain),
        "psnr_gain_db_by_condition": {
            condition: _as_dict(
                paired_difference(rows, [LONG], [SHORT], QUALITY_METRIC, conditions=(condition,))
            )
            for condition in DEGRADED_CONDITIONS
        },
        # 規則沒有寫到的步數不能套用，所以不給答案。
        "training_steps": (
            choose_training_steps(gain.mean)
            if steps == [SHORT_PILOT_STEPS, LONG_PILOT_STEPS]
            else None
        ),
        "videos": rows,
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps({key: payload[key] for key in ("training_steps", "psnr_gain_db")}))
    return 0


def _as_dict(interval: MeanInterval | None) -> dict | None:
    """這裡的統計單位是影片，不是參與者。"""

    if interval is None:
        return None
    own = asdict(interval)
    return {"n_videos": own.pop("n_participants"), **own}


if __name__ == "__main__":
    sys.exit(main())
