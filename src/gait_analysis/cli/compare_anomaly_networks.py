"""脈衝網路、一般網路與簡單方法，哪一個比較能看出骨架步頻量錯了（工單 18）。

分兩步執行。先用 ``--people train`` 在訓練組挑訓練輪數與示警門檻；兩種網路都贏過「只看骨架步頻」
時，才能用 ``--people test`` 打開測試組，而且只能測一次。標籤來自不同次走路的參考步頻，帶有雜訊。

Usage:
    uv run gait compare-anomaly-networks --people train \
        --plan data/derived/runs/health_gait_flow_plan.json \
        --flow data/derived/runs/health_gait_flow.json --flow-root … \
        --pose-root … --out data/derived/runs/anomaly_networks_training.json
    uv run gait compare-anomaly-networks --people test \
        --choices data/derived/runs/anomaly_networks_training.json … \
        --out data/derived/runs/anomaly_networks.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from gait_analysis.errors import StageError
from gait_analysis.health_gait import load_health_gait_json
from gait_analysis.manifest import (
    display_path,
    git_dirty,
    joint_sha256,
    new_run_manifest,
    package_versions,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.model_comparison import SEVERE_ERROR_STEPS_MIN
from gait_analysis.participant_stats import BootstrapConfig
from gait_analysis.side_flow import SideFlowConfig, flow_image_paths, leg_signals

if TYPE_CHECKING:
    from gait_analysis.anomaly_networks import LabelledClip

N_THREADS = 1
REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--people", choices=("train", "test"), required=True)
    parser.add_argument("--choices", type=Path, help="測試時必填：訓練組選好的設定")
    parser.add_argument("--plan", type=Path, required=True, help="含分組名單與參考值的計畫 JSON")
    parser.add_argument("--flow", type=Path, required=True, help="沒看過的人的逐段步頻結果")
    parser.add_argument("--flow-root", type=Path, required=True, help="光流圖根目錄")
    parser.add_argument("--pose-root", type=Path, required=True, help="資料集骨架根目錄")
    parser.add_argument("--epochs", type=int, nargs="+", help="候選訓練輪數；預設沿用規格")
    parser.add_argument("--folds", type=int, help="交叉驗證的折數；預設沿用規格")
    parser.add_argument("--seeds", type=int, help="種子數；預設沿用規格")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True, help="結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        import torch

        from gait_analysis.anomaly_networks import (
            MethodChoice,
            NetworkComparisonConfig,
            choose_on_training,
            compare_on_test,
            trained_adequately,
        )
    except ModuleNotFoundError as exc:
        parser.error(f"缺少套件 {exc.name}；請先執行 uv sync --group vision --group flow")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    flow = json.loads(args.flow.read_text(encoding="utf-8"))
    if flow["plan_run_id"] != plan["run_id"] or flow["people"] != "unseen":
        parser.error("步頻結果和計畫不是同一組")
    changed = {
        name: value
        for name, value in (
            ("epochs", args.epochs and tuple(args.epochs)),
            ("n_folds", args.folds),
            ("n_seeds", args.seeds),
        )
        if value is not None
    }
    testing, choices = args.people == "test", {}
    used_marker = args.plan.with_suffix(".anomaly_test_used.json")
    if testing:
        if used_marker.exists():
            parser.error("測試組只能用一次，已經測過了")
        if args.choices is None or changed:
            parser.error("測試時要提供 --choices，而且不能更改設定")
        chosen = json.loads(args.choices.read_text(encoding="utf-8"))
        if chosen["plan_run_id"] != plan["run_id"] or chosen["flow_run_id"] != flow["run_id"]:
            parser.error("訓練組的設定來自另一份計畫或步頻結果")
        if any(own["git_dirty"] for own in (plan, flow, chosen)) or git_dirty(args.repo_root):
            parser.error("程式碼、計畫、步頻結果與訓練組的設定都必須來自已提交的版本")
        choices = {name: MethodChoice(**own) for name, own in chosen["choices"].items()}
        if not trained_adequately(choices):
            parser.error("網路在訓練組沒有贏過只看骨架步頻，無法比較，不打開測試組")
        changed = chosen["comparison_config"] | {
            "epochs": tuple(chosen["comparison_config"]["epochs"])
        }
    try:
        config = NetworkComparisonConfig(**changed)
    except ValueError as exc:
        parser.error(str(exc))

    # 執行緒數會讓結果有很小的差異，所以固定。
    torch.set_num_threads(N_THREADS)
    bootstrap, side_flow = BootstrapConfig(), SideFlowConfig()
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "people": args.people,
            "comparison": asdict(config),
            "bootstrap": asdict(bootstrap),
            "side_flow": asdict(side_flow),
            "severe_error_steps_min": SEVERE_ERROR_STEPS_MIN,
            "split_sha256": plan["split"]["sha256"],
            "n_threads": N_THREADS,
        },
        input_paths=[args.plan, args.flow, *([args.choices] if testing else [])],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "compare_anomaly_networks", "calibration_status": "not_applicable"},
    )
    manifest.packages.update(package_versions(("torch", "opencv-python-headless")))
    references = {
        (row["participant_id"], row["speed"]): float(row["cadence_steps_min"])
        for row in plan["references"]
        if row["excluded_reason"] is None
    }
    rows = [
        (row, references[row["participant_id"], row["speed"]])
        for row in flow["clips"]
        # 訓練步驟不讀測試組的任何資料。
        if (testing or row["participant_id"] in plan["split"]["train"])
        and row["frozen_skeleton_steps_min"] is not None
        and (row["participant_id"], row["speed"]) in references
    ]
    load = partial(_load_clip, flow_root=args.flow_root, pose_root=args.pose_root, config=side_flow)
    try:
        if args.workers > 1:
            with ProcessPoolExecutor(args.workers) as pool:
                clips = list(pool.map(load, rows, chunksize=4))
        else:
            clips = [load(row) for row in rows]
        groups = {
            name: [clip for clip in clips if clip.participant_id in set(plan["split"][name])]
            for name in ("train", "test")
        }
        for name in ("train", "test") if testing else ("train",):
            if len({clip.anomalous for clip in groups[name]}) < 2:
                raise StageError("evaluation", f"the {name} group needs both kinds of clips")
        if testing:
            # 先留下記號再測試，中途失敗也不能重來。
            write_json_atomic(used_marker, {"run_id": manifest.run_id})
            compared = compare_on_test(groups["train"], groups["test"], choices, config, bootstrap)
            result = {"training_run_id": chosen["run_id"], **asdict(compared)}
            result["clip_scores"] = _score_rows(groups["test"], compared.clip_scores)
        else:
            choices = choose_on_training(groups["train"], config)
            result = {
                "comparison_config": asdict(config),
                "choices": {name: asdict(own) for name, own in choices.items()},
                "trained_adequately": trained_adequately(choices),
            }
    except (StageError, ValueError) as exc:
        print(f"錯誤：{exc}", file=sys.stderr)
        return 1
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "people": args.people,
        "plan_run_id": plan["run_id"],
        "flow_run_id": flow["run_id"],
        "split_sha256": plan["split"]["sha256"],
        "view": "sagittal",
        "frame_rate_hz": side_flow.frame_rate_hz,
        "calibration_status": "not_applicable",
        "label_note": "標籤來自不同次走路的參考步頻，每人每種速度只有一個，因此帶有雜訊",
        "groups": {name: _describe(own) for name, own in groups.items() if own},
        **result,
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    shown = {name: value for name, value in result.items() if name != "clip_scores"}
    print(json.dumps({"groups": payload["groups"], **shown}, indent=2))
    return 0


def _load_clip(
    labelled: tuple[Mapping, float], *, flow_root: Path, pose_root: Path, config: SideFlowConfig
) -> LabelledClip:
    from gait_analysis.anomaly_networks import LabelledClip, network_input

    row, reference_steps_min = labelled
    person, speed, clip = row["participant_id"], row["speed"], row["clip"]
    paths = flow_image_paths(flow_root / person / speed / "TVL1" / clip)
    pose_path = pose_root / person / speed / f"{clip}_AlphaPose.json"
    if not pose_path.is_file():
        raise StageError("health_gait", "a skeleton file is missing")
    if (
        joint_sha256(paths) != row["flow_images_sha256"]
        or sha256_file(pose_path) != row["pose_sha256"]
    ):
        raise StageError("health_gait", "inputs changed since the cadence run")
    # 少數片段的光流圖從 1 開始編號。
    signals = leg_signals(paths, config)
    signals[:, 0] += int(paths[0].stem) / config.frame_rate_hz
    pose = load_health_gait_json(pose_path, fps=config.frame_rate_hz)
    skeleton = row["frozen_skeleton_steps_min"]
    return LabelledClip(
        participant_id=person,
        signals=network_input(
            signals,
            np.column_stack([pose.left.y_px, pose.right.y_px]),
            pose.time_s,
            skeleton,
            config.frame_rate_hz,
        ),
        skeleton_steps_min=skeleton,
        flow_steps_min=row["flow_steps_min"],
        anomalous=abs(skeleton - reference_steps_min) > SEVERE_ERROR_STEPS_MIN,
    )


def _score_rows(
    clips: Sequence[LabelledClip], scores: Mapping[str, Sequence[Sequence[float]]]
) -> list[dict]:
    """逐段的分數；測試只有一次，留下來才能做事後的檢查。公開前要移除。"""

    return [
        {
            "participant_id": clip.participant_id,
            "anomalous": clip.anomalous,
            **{name: [own[index] for own in seeds] for name, seeds in scores.items()},
        }
        for index, clip in enumerate(clips)
    ]


def _describe(clips: Sequence[LabelledClip]) -> dict[str, int]:
    return {
        "n_participants": len({clip.participant_id for clip in clips}),
        "n_clips": len(clips),
        "n_anomalous": sum(clip.anomalous for clip in clips),
    }


if __name__ == "__main__":
    sys.exit(main())
