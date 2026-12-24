"""由小規模試跑的評估結果選定動作目標的權重；規則見 ``restoration_choice``。

每份評估是同一個對照組和一種權重的比較，影片必須是從訓練集保留、之後不拿來評分的影片。

Usage:
    uv run gait choose-motion-weight --evaluations data/derived/restoration/pilot/*/eval.json \
        --out results/motion_weight.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from gait_analysis.manifest import display_path, new_run_manifest, write_json_atomic
from gait_analysis.restoration_choice import (
    MAX_PSNR_LOSS_DB,
    WeightTrial,
    choose_motion_weight,
)

# 只看細節的畫質：亮度分支不受動作目標影響，它的誤差會蓋過差別。
QUALITY_METRIC = "brightness_aligned_psnr_db"
REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluations", type=Path, nargs="+", required=True, help="每種權重一份評估結果"
    )
    parser.add_argument("--out", type=Path, required=True, help="選擇結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    runs = [json.loads(path.read_text(encoding="utf-8")) for path in args.evaluations]
    if any(run["git_dirty"] for run in runs):
        parser.error("有評估結果來自尚未提交的程式碼")
    for name in ("primary_metric", "training_steps", "ablation_run_ids", "video_fingerprints"):
        if any(run[name] != runs[0][name] for run in runs):
            parser.error(f"各份評估的 {name} 不同，不能比較")
    if len({run["motion_weight"] for run in runs}) != len(runs):
        parser.error("同一個權重有兩份評估")

    metric = runs[0]["primary_metric"]
    trials = []
    for run in runs:
        change = run["comparisons"]["full_minus_no_motion"]["six_conditions"]
        trials.append(
            WeightTrial(
                run["motion_weight"], change[metric]["mean"], change[QUALITY_METRIC]["mean"]
            )
        )
    trials.sort(key=lambda trial: trial.motion_weight)
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "metric": metric,
            "quality_metric": QUALITY_METRIC,
            "max_psnr_loss_db": MAX_PSNR_LOSS_DB,
        },
        input_paths=args.evaluations,
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "choose_motion_weight", "participant_data_used": False},
    )
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "metric": metric,
        "quality_metric": QUALITY_METRIC,
        "training_steps": runs[0]["training_steps"],
        "motion_weight": choose_motion_weight(trials),
        "trials": [asdict(trial) for trial in trials],
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps({"motion_weight": payload["motion_weight"], "trials": payload["trials"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
