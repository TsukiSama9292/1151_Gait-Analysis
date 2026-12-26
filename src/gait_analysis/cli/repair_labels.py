"""用光流修正骨架的左右腳標反，再用相同的步頻演算法比較修正前後。

唯一的參數以留一參與者方式選擇。另外跑「假設腳踝不動」與「只看腳踝在哪一側」兩個對照，看光流
有沒有貢獻。

Usage:
    uv run gait repair-labels --alignment data/derived/runs/clip_alignment.json \
        --videos-dir data/derived/toaga_videos --references results/reliability.json \
        --poses-dir data/derived/poses/rtmpose data/derived/poses/vitpose \
        --out data/derived/runs/label_repair.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from math import inf
from pathlib import Path
from typing import TYPE_CHECKING

from gait_analysis.degradation_gate import loss_change
from gait_analysis.errors import StageError
from gait_analysis.flow_validation import evaluate_held_out
from gait_analysis.manifest import display_path, new_run_manifest, write_json_atomic
from gait_analysis.model_comparison import (
    REJECTED_LOSS_STEPS_MIN,
    SEVERE_ERROR_STEPS_MIN,
    SEVERE_LOSS_STEPS_MIN,
    ClipEstimate,
    load_references,
    summarize_errors,
)
from gait_analysis.pose_cadence import (
    PRIMARY_SIGNAL,
    REASON_NOT_ALIGNED,
    SIGNAL_JOINTS,
    PoseCadence,
    PoseCadenceConfig,
    measure_sequence,
)
from gait_analysis.video_poses import load_video_poses
from gait_analysis.walker import ClipSpan, Walker, select_walker

if TYPE_CHECKING:
    from gait_analysis.video import DecodedVideo

REPO_ROOT = Path(__file__).resolve().parents[3]
SWITCH_COSTS_HEIGHTS = (0.01, 0.03, 0.06)
# 光流；假設腳踝不動；只看腳踝在畫面的哪一側。後兩者是對照。
FLOW, NO_FLOW, SIDE = METHODS = ("flow", "no_flow", "side")
GOOD_ERROR_STEPS_MIN = 5.0


@dataclass(frozen=True)
class _ClipResult:
    """一趟走路、一個模型：原本的結果，以及每種方法與參數修正後的結果。

    ``links`` 是每種方法與參數的（相鄰影格對數, 判定換邊的對數, 換邊時找得到的對數）。
    ``not_repaired`` 是沒有嘗試修正的原因。
    """

    original: ClipEstimate
    repaired: Mapping[str, Mapping[str, ClipEstimate]]
    n_swapped: Mapping[str, Mapping[str, int]]
    links: Mapping[str, Mapping[str, tuple[int, int, int]]]
    not_repaired: str | None = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=Path, required=True, help="對時結果 JSON")
    parser.add_argument("--videos-dir", type=Path, required=True, help="來源影片的資料夾")
    parser.add_argument("--poses-dir", type=Path, nargs="+", required=True, help="各模型的姿態檔")
    parser.add_argument("--references", type=Path, required=True, help="含參考步頻的可靠度結果")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True, help="結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    try:
        from gait_analysis.flow_methods import DisFlow
        from gait_analysis.label_repair import LabelRepairConfig
        from gait_analysis.video import VideoDecodeConfig
    except ModuleNotFoundError as exc:
        parser.error(f"缺少影像套件 {exc.name}；請先執行 uv sync --group vision")

    references = load_references(args.references)
    alignment = json.loads(args.alignment.read_text(encoding="utf-8"))
    clips = [clip for clip in alignment["clips"] if clip["clip_key"] in references]
    if {clip["clip_key"] for clip in clips} != set(references):
        parser.error("對時結果缺少部分有參考步頻的走路")
    videos = [
        args.videos_dir / f"{name}.mp4"
        for name in sorted({clip["video"] for clip in clips if clip["aligned"]})
    ]
    names = sorted({clip["video"] for clip in clips})
    poses = [folder / f"{name}.npz" for folder in args.poses_dir for name in names]
    missing = [path.name for path in (*videos, *poses) if not path.is_file()]
    if missing:
        parser.error(f"找不到 {len(missing)} 個輸入檔，例如 {missing[0]}")

    pose_config, decode, method = PoseCadenceConfig(), VideoDecodeConfig(), DisFlow()
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "switch_costs_heights": SWITCH_COSTS_HEIGHTS,
            "repair": asdict(LabelRepairConfig()),
            "pose_cadence": asdict(pose_config),
            "decode": asdict(decode),
            "flow_method": method.name,
            "flow_settings": method.settings,
            "good_error_steps_min": GOOD_ERROR_STEPS_MIN,
            "severe_error_steps_min": SEVERE_ERROR_STEPS_MIN,
            "rejected_loss_steps_min": REJECTED_LOSS_STEPS_MIN,
            "severe_loss_steps_min": SEVERE_LOSS_STEPS_MIN,
        },
        input_paths=[args.alignment, args.references, *videos, *poses],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "repair_labels", "calibration_status": "not_applicable"},
    )
    manifest.packages.update(method.packages)

    measure = partial(_measure_clip, videos_dir=args.videos_dir, poses_dirs=args.poses_dir)
    if args.workers > 1:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
            measured = list(pool.map(measure, clips))
    else:
        measured = [measure(clip) for clip in clips]
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "alignment_run_id": alignment["run_id"],
        "units": "steps/min",
        "view": "frontal",
        "calibration_status": "not_applicable",
        "models": {
            own[0].original.model: _summarize_model(own, references)
            for own in zip(*measured, strict=True)
        },
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(f"wrote {display_path(args.out, args.repo_root)}")
    return 0


def _measure_clip(
    clip: Mapping, *, videos_dir: Path, poses_dirs: Sequence[Path]
) -> list[_ClipResult]:
    """一趟走路的影片只讀一次，各模型共用。影片讀不到時保留原本的結果並記下原因。"""

    from gait_analysis.video import VideoDecodeConfig, VideoDecodeError, decode_video

    key, config = clip["clip_key"], PoseCadenceConfig()
    if not clip["aligned"]:
        return [
            _unchanged(ClipEstimate(poses.model, key, None, REASON_NOT_ALIGNED), REASON_NOT_ALIGNED)
            for poses in (
                load_video_poses(folder / f"{clip['video']}.npz") for folder in poses_dirs
            )
        ]
    span = ClipSpan.from_alignment(clip)
    video: DecodedVideo | None = None
    no_video = ""
    try:
        video = decode_video(
            videos_dir / f"{clip['video']}.mp4",
            VideoDecodeConfig(),
            start_s=span.start_s,
            end_s=span.end_s,
            clock=span.clock,
        )
    except VideoDecodeError as exc:
        # 只留代碼；完整訊息含影片檔名。
        no_video = exc.code
    results = []
    for folder in poses_dirs:
        poses = load_video_poses(folder / f"{clip['video']}.npz")
        try:
            walker = select_walker(
                poses, config.walker, start_s=span.start_s, end_s=span.end_s, clock=span.clock
            )
        except StageError as exc:
            results.append(_unchanged(ClipEstimate(poses.model, key, None, exc.reason), exc.reason))
            continue
        original = _estimate(walker, span, key, config)
        if video is None:
            results.append(_unchanged(original, no_video))
            continue
        try:
            results.append(_repair(walker, video, poses.frame_height_px, original, span, config))
        except StageError as exc:
            results.append(_unchanged(original, exc.reason))
    return results


def _repair(
    walker: Walker,
    video: DecodedVideo,
    frame_height_px: int,
    original: ClipEstimate,
    span: ClipSpan,
    config: PoseCadenceConfig,
) -> _ClipResult:
    from gait_analysis.flow_methods import DisFlow
    from gait_analysis.label_repair import (
        LabelRepairConfig,
        detectable,
        find_swaps,
        find_swaps_by_side,
        find_switches,
        link_ankles,
        swap_ankles,
    )

    swaps, counts = {}, {}
    for name, method in ((FLOW, DisFlow()), (NO_FLOW, None)):
        links = link_ankles(walker, video, frame_height_px, method, LabelRepairConfig())
        swaps[name] = {str(cost): find_swaps(links, cost) for cost in SWITCH_COSTS_HEIGHTS}
        counts[name] = {
            str(cost): (
                links.kept.size,
                int(find_switches(links, cost).sum()),
                int(detectable(links, cost).sum()),
            )
            for cost in SWITCH_COSTS_HEIGHTS
        }
    # 這個對照沒有參數；放在相同的格式裡，選哪個都一樣。
    swaps[SIDE] = dict.fromkeys(map(str, SWITCH_COSTS_HEIGHTS), find_swaps_by_side(walker))
    return _ClipResult(
        original,
        {
            name: {
                cost: _estimate(swap_ankles(walker, swapped), span, original.clip_key, config)
                for cost, swapped in own.items()
            }
            for name, own in swaps.items()
        },
        {
            name: {cost: int(swapped.sum()) for cost, swapped in own.items()}
            for name, own in swaps.items()
        },
        counts,
    )


def _estimate(walker: Walker, span: ClipSpan, key: str, config: PoseCadenceConfig) -> ClipEstimate:
    result: PoseCadence = measure_sequence(
        walker.sequence(span.clip, SIGNAL_JOINTS[PRIMARY_SIGNAL]), PRIMARY_SIGNAL, config
    )
    flags = (*walker.flags, *result.flags)
    return ClipEstimate(walker.model, key, result.cadence_steps_min, result.reason, flags)


def _unchanged(original: ClipEstimate, reason: str) -> _ClipResult:
    costs = [str(cost) for cost in SWITCH_COSTS_HEIGHTS]
    return _ClipResult(
        original,
        {method: dict.fromkeys(costs, original) for method in METHODS},
        {method: dict.fromkeys(costs, 0) for method in METHODS},
        {method: dict.fromkeys(costs, (0, 0, 0)) for method in (FLOW, NO_FLOW)},
        reason,
    )


def _summarize_model(results: Sequence[_ClipResult], references: Mapping[str, float]) -> dict:
    """``loss_change`` 的正值表示修正後變差。"""

    original = [result.original for result in results]
    summary: dict = {"original": {"errors": asdict(summarize_errors(original, references))}}
    chosen_rows, swapped = {}, {}
    for method in METHODS:
        held_out = evaluate_held_out(
            {
                str(cost): [result.repaired[method][str(cost)] for result in results]
                for cost in SWITCH_COSTS_HEIGHTS
            },
            references,
        )
        rows = {estimate.clip_key: estimate for estimate in held_out.estimates}
        chosen_rows[method] = [rows[estimate.clip_key] for estimate in original]
        swapped[method] = [
            result.n_swapped[method][held_out.chosen[result.original.participant_id]]
            for result in results
        ]
        summary[method] = {
            "errors": asdict(summarize_errors(chosen_rows[method], references)),
            "loss_change": asdict(
                loss_change([({"": original}, {"": chosen_rows[method]})], references)
            ),
            "n_broken": _count_moved(original, chosen_rows[method], references),
            "n_rescued": _count_moved(chosen_rows[method], original, references),
            "n_walks_changed": sum(count > 0 for count in swapped[method]),
            "switch_cost_heights_for_all": held_out.final,
            "candidate_loss_steps_min": held_out.loss_steps_min,
        }
        if method != SIDE:
            summary[method]["accurate_walks"] = _link_rates(
                [
                    result.links[method][held_out.final]
                    for result in results
                    if _error(result.original, references) <= GOOD_ERROR_STEPS_MIN
                ]
            )
    for control in (NO_FLOW, SIDE):
        summary[f"flow_minus_{control}"] = asdict(
            loss_change([({"": chosen_rows[control]}, {"": chosen_rows[FLOW]})], references)
        )
    summary["not_repaired"] = dict(Counter(r.not_repaired for r in results if r.not_repaired))
    summary["clips"] = [
        {
            "clip_key": before.clip_key,
            "reference_steps_min": references[before.clip_key],
            "original_steps_min": before.cadence_steps_min,
            **{
                f"{method}_steps_min": chosen_rows[method][index].cadence_steps_min
                for method in METHODS
            },
            **{f"{method}_n_frames_swapped": swapped[method][index] for method in METHODS},
        }
        for index, before in enumerate(original)
    ]
    return summary


def _link_rates(links: Sequence[tuple[int, int, int]]) -> dict[str, float | int | None]:
    """原本就準的走路中：誤判換邊的比例，以及真的換邊時找得到的比例。"""

    total, switched, found = (sum(own) for own in zip(*links, strict=True)) if links else (0, 0, 0)
    return {
        "n_walks": len(links),
        "n_frame_pairs": total,
        "switched_frac": switched / total if total else None,
        "detectable_frac": found / total if total else None,
    }


def _error(estimate: ClipEstimate, references: Mapping[str, float]) -> float:
    cadence = estimate.cadence_steps_min
    return inf if cadence is None else abs(cadence - references[estimate.clip_key])


def _count_moved(
    good: Sequence[ClipEstimate], bad: Sequence[ClipEstimate], references: Mapping[str, float]
) -> int:
    """在 ``good`` 誤差 5 步/分以內，在 ``bad`` 卻是嚴重錯誤或量不出來的趟數。"""

    return sum(
        _error(one, references) <= GOOD_ERROR_STEPS_MIN
        and _error(other, references) > SEVERE_ERROR_STEPS_MIN
        for one, other in zip(good, bad, strict=True)
    )


if __name__ == "__main__":
    sys.exit(main())
