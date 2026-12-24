"""用 Health&Gait 的光流圖量步頻，和參考值、同一段影片的骨架比較。

``--people unseen`` 是正式測試，只跑一次：程式碼與計畫都必須來自已提交的版本，寫出結果時會在計畫
旁邊留下標記，之後一律拒絕。排除名單、參考值與分組都從計畫檔讀取。

Usage:
    uv run gait health-gait-flow --people unseen \
        --plan data/derived/runs/health_gait_flow_plan.json \
        --flow-root data/derived/health_gait_flow/Health_Gait/optical_flow \
        --pose-root data/derived/health_and_gait/Health_Gait/pose \
        --metadata-dir data/derived/health_and_gait/Health_Gait \
        --out data/derived/runs/health_gait_flow.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from gait_analysis.errors import StageError
from gait_analysis.health_gait import HealthGaitConfig, evaluate_clip, load_health_gait_json
from gait_analysis.health_gait_flow import (
    SENSITIVITY_MISMATCH_FRACS,
    SPEEDS,
    Unit,
    agrees_with_support_times,
    count_reasons,
    guess_from_others,
    paired_difference,
    summarize_agreement,
    summarize_units,
    unit_medians,
)
from gait_analysis.manifest import (
    display_path,
    git_dirty,
    new_run_manifest,
    package_versions,
    sha256_file,
    write_json_atomic,
)
from gait_analysis.model_comparison import SEVERE_ERROR_STEPS_MIN
from gait_analysis.side_flow import (
    SideFlowConfig,
    cadence_from_ankle_distance,
    flow_image_paths,
    measure_side_flow,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FLOW, MOTION_ONLY = "flow", "motion_only"
ANKLE_DISTANCE, FROZEN_SKELETON = "ankle_distance", "frozen_skeleton"
CONSTANT = "constant_guess"
SHORT_WALK_S = 2.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True, help="事先固定的計畫 JSON")
    parser.add_argument("--people", choices=("seen", "unseen"), required=True)
    parser.add_argument("--flow-root", type=Path, required=True, help="光流圖根目錄")
    parser.add_argument("--flow-method", choices=("TVL1", "GMFLOW"), default="TVL1")
    parser.add_argument("--pose-root", type=Path, required=True, help="資料集骨架根目錄")
    parser.add_argument("--metadata-dir", type=Path, required=True, help="參考資料所在資料夾")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True, help="結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    if args.workers < 1:
        parser.error("--workers must be positive")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    used_marker = args.plan.with_suffix(".unseen_used.json")
    if args.people == "unseen":
        if used_marker.exists():
            parser.error("沒看過的人只能測一次，已經測過了")
        if args.flow_method != "TVL1":
            parser.error("正式測試只使用事先選定的 TVL1")
        if plan["git_dirty"] or git_dirty(args.repo_root):
            parser.error("正式測試的程式碼與計畫都必須來自已提交的版本")
    gait_csv = args.metadata_dir / "gait_parameters.csv"
    if sha256_file(gait_csv) != plan["gait_parameters_sha256"]:
        parser.error("參考資料和計畫固定時不同")
    seen = set(plan["seen_participant_ids"])
    known = {row["participant_id"] for row in plan["references"]}
    people = seen if args.people == "seen" else known - seen
    folders = [
        folder
        for folder in sorted(args.flow_root.glob(f"*/*/{args.flow_method}/*"))
        if folder.is_dir() and folder.parts[-4] in people
    ]
    if not folders:
        parser.error("找不到這些人的光流圖")

    config = SideFlowConfig()
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "people": args.people,
            "flow_method": args.flow_method,
            "side_flow": asdict(config),
            "frozen_skeleton": asdict(HealthGaitConfig()),
            "severe_error_steps_min": SEVERE_ERROR_STEPS_MIN,
            "sensitivity_mismatch_fracs": SENSITIVITY_MISMATCH_FRACS,
            "short_walk_s": SHORT_WALK_S,
            "plan_run_id": plan["run_id"],
        },
        input_paths=[args.plan, gait_csv],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "health_gait_flow", "calibration_status": "not_applicable"},
    )
    manifest.packages.update(package_versions(("opencv-python-headless",)))
    measure = partial(_measure_clip, pose_root=args.pose_root, config=config)
    if args.workers == 1:
        clips = [measure(folder) for folder in folders]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            clips = list(pool.map(measure, folders, chunksize=4))

    older = set(plan["older_participant_ids"])
    covered = {(clip["participant_id"], clip["speed"]) for clip in clips}
    rows = [
        row
        for row in plan["references"]
        if (row["participant_id"], row["speed"]) in covered and row["cadence_steps_min"]
    ]
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "plan_run_id": plan["run_id"],
        "people": args.people,
        "units": "steps/min",
        "view": "sagittal",
        "frame_rate_hz": config.frame_rate_hz,
        "calibration_status": "not_applicable",
        "reference_note": "參考步頻和影片是不同次的走路，差距包含同一個人每次走路的變化",
        "n_people_without_flow_images": {
            speed: len(people - {who for who, pace in covered if pace == speed}) for speed in SPEEDS
        },
        "against_references": {
            name: _by_group(clips, references, older)
            for name, references in _reference_sets(rows).items()
        },
        "agreement_with_ankle_distance": {
            group: {
                name: asdict(
                    summarize_agreement(
                        [
                            (
                                clip["participant_id"],
                                clip[f"{name}_steps_min"],
                                clip["ankle_distance_steps_min"],
                            )
                            for clip in own
                        ]
                    )
                )
                for name in (FLOW, MOTION_ONLY)
            }
            for group, own in _clip_groups(clips, older, config).items()
        },
        "n_clips": len(clips),
        "clip_rejections": {
            name: count_reasons([clip[f"{name}_reason"] for clip in clips])
            for name in (FLOW, ANKLE_DISTANCE, FROZEN_SKELETON)
        },
        "n_clips_with_flag": dict(
            Counter(flag for clip in clips for flag in clip["flow_flags"] or ())
        ),
        "clips": clips,
    }
    if args.people == "unseen":
        write_json_atomic(used_marker, {"run_id": manifest.run_id})
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps({"n_clips": len(clips), "rejections": payload["clip_rejections"]}, indent=2))
    print(f"wrote {display_path(args.out, args.repo_root)}")
    return 0


def _measure_clip(folder: Path, *, pose_root: Path, config: SideFlowConfig) -> dict:
    """一段影片：光流、骨架腳踝距離，以及期末報告凍結的骨架方法。"""

    person, speed, _, clip = folder.parts[-4:]
    return {
        "participant_id": person,
        "speed": speed,
        "clip": clip,
        **_measure_flow(folder, config),
        **_measure_skeleton(pose_root / person / speed / f"{clip}_AlphaPose.json", config),
    }


def _measure_flow(folder: Path, config: SideFlowConfig) -> dict:
    row = dict.fromkeys(
        (
            "flow_images_sha256",
            "flow_steps_min",
            "motion_only_steps_min",
            "flow_reason",
            "flow_periodicity",
            "n_images",
            "n_person_frames",
            "flow_flags",
        )
    )
    try:
        paths = flow_image_paths(folder)
        row["flow_images_sha256"] = _joint_sha256(paths)
        flow = measure_side_flow(paths, config)
    except StageError as exc:
        return row | {"flow_reason": exc.reason}
    return row | {
        "flow_steps_min": flow.cadence_steps_min,
        "motion_only_steps_min": flow.motion_only_steps_min,
        "flow_reason": flow.reason,
        "flow_periodicity": flow.periodicity,
        "n_images": flow.n_images,
        "n_person_frames": flow.n_person_frames,
        "flow_flags": list(flow.flags),
    }


def _measure_skeleton(path: Path, config: SideFlowConfig) -> dict:
    row = {
        "pose_sha256": None,
        "ankle_distance_steps_min": None,
        "ankle_distance_reason": None,
        "frozen_skeleton_steps_min": None,
        "frozen_skeleton_reason": None,
    }
    if not path.is_file():
        missing = "pose_file_missing"
        return row | {"ankle_distance_reason": missing, "frozen_skeleton_reason": missing}
    row["pose_sha256"] = sha256_file(path)
    try:
        pose = load_health_gait_json(path, fps=config.frame_rate_hz)
    except StageError as exc:
        return row | {"ankle_distance_reason": exc.reason, "frozen_skeleton_reason": exc.reason}
    row["ankle_distance_steps_min"], row["ankle_distance_reason"] = cadence_from_ankle_distance(
        pose.time_s, np.abs(pose.left.x_px - pose.right.x_px), config
    )
    try:
        frozen = evaluate_clip(path)
    except StageError as exc:
        return row | {"frozen_skeleton_reason": exc.reason}
    if frozen.status == "ok" and frozen.cadence_steps_min is not None:
        return row | {"frozen_skeleton_steps_min": frozen.cadence_steps_min}
    return row | {"frozen_skeleton_reason": frozen.detail or frozen.status}


def _joint_sha256(paths: Sequence[Path]) -> str:
    """一段影片有上百張圖，合成一個雜湊記錄輸入。"""

    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _reference_sets(rows: Sequence[Mapping]) -> dict[str, dict[Unit, float]]:
    """主要結果用 10% 門檻；其餘是事先寫明的敏感度分析。"""

    def cadences(keep: Callable[[Mapping], bool]) -> dict[Unit, float]:
        return {_unit(row): float(row["cadence_steps_min"]) for row in rows if keep(row)}

    def within(row: Mapping, limit: float) -> bool:
        implied = row["implied_steps_min"]
        return implied is not None and agrees_with_support_times(
            row["cadence_steps_min"], implied, limit
        )

    return {
        "primary": cadences(lambda row: row["excluded_reason"] is None),
        **{
            f"within_{limit:.0%}": cadences(partial(within, limit=limit))
            for limit in SENSITIVITY_MISMATCH_FRACS
        },
        "every_reference": cadences(lambda row: True),
        "support_time_cadence": {
            _unit(row): float(row["implied_steps_min"]) for row in rows if row["implied_steps_min"]
        },
    }


def _unit(row: Mapping) -> Unit:
    return row["participant_id"], row["speed"]


def _by_group(
    clips: Sequence[Mapping], references: Mapping[Unit, float], older: Collection[str]
) -> dict:
    """每種方法的誤差，以及光流和兩個對照的成對比較；猜測值只由同一批參考值算出。"""

    estimates = {
        name: unit_medians([(_unit(clip), clip[f"{name}_steps_min"]) for clip in clips])
        for name in (FLOW, MOTION_ONLY, ANKLE_DISTANCE, FROZEN_SKELETON)
    }
    people_per_speed = Counter(speed for _, speed in references)
    if references and min(people_per_speed.values()) > 1:
        estimates[CONSTANT] = guess_from_others(references)
    groups = {
        "all": references,
        **{speed: {u: v for u, v in references.items() if u[1] == speed} for speed in SPEEDS},
        "age_60_and_over": {u: v for u, v in references.items() if u[0] in older},
    }
    return {
        group: {
            "methods": {
                name: asdict(summarize_units(own, chosen)) for name, own in estimates.items()
            },
            "flow_minus": {
                name: asdict(paired_difference(estimates[FLOW], estimates[name], chosen))
                for name in (CONSTANT, FROZEN_SKELETON)
                if name in estimates
            },
        }
        for group, chosen in groups.items()
    }


def _clip_groups(
    clips: Sequence[Mapping], older: Collection[str], config: SideFlowConfig
) -> dict[str, list[Mapping]]:
    def short(clip: Mapping) -> bool:
        return (clip["n_person_frames"] or 0) / config.frame_rate_hz < SHORT_WALK_S

    return {
        "all": list(clips),
        **{speed: [clip for clip in clips if clip["speed"] == speed] for speed in SPEEDS},
        "age_60_and_over": [clip for clip in clips if clip["participant_id"] in older],
        "under_2_s": [clip for clip in clips if short(clip)],
        "2_s_or_longer": [clip for clip in clips if not short(clip)],
    }


if __name__ == "__main__":
    sys.exit(main())
