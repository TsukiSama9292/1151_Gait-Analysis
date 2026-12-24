"""選出光流方法與參數，並判定成功標準 S1。

選擇規則事先寫在規格裡。每位參與者的誤差，都用其他人選出的方法與參數計算；最後再用全部
參與者選一次，凍結給後續使用。

Usage:
    uv run gait flow-validate \
        --flow data/derived/runs/flow_clips_dis.json data/derived/runs/flow_clips_raft.json \
        --references results/reliability.json --out data/derived/runs/flow_validation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from gait_analysis.flow_validation import (
    S1_MAX_MAE_STEPS_MIN,
    S1_MAX_SEVERE_FRAC,
    evaluate_held_out,
    half_or_double,
    judge_s1,
)
from gait_analysis.manifest import display_path, new_run_manifest, write_json_atomic
from gait_analysis.model_comparison import (
    CLIP_GROUPS,
    REJECTED_LOSS_STEPS_MIN,
    SEVERE_ERROR_STEPS_MIN,
    SEVERE_LOSS_STEPS_MIN,
    ClipEstimate,
    clip_groups,
    constant_guess,
    load_references,
    summarize_errors,
)
from gait_analysis.participant_stats import BootstrapConfig, resample_participants
from gait_analysis.pose_cadence import REASON_NOT_ALIGNED

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", type=Path, nargs="+", required=True, help="各方法的光流結果")
    parser.add_argument("--references", type=Path, required=True, help="含參考步頻的可靠度結果")
    parser.add_argument("--out", type=Path, required=True, help="驗證結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    references = load_references(args.references)
    # 同分時取 DIS，不受指令列順序影響。
    runs = sorted(
        (json.loads(path.read_text(encoding="utf-8")) for path in args.flow),
        key=lambda run: run["method"],
    )
    problem = _incomparable(runs, references)
    if problem:
        parser.error(problem)
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "s1_max_mae_steps_min": S1_MAX_MAE_STEPS_MIN,
            "s1_max_severe_frac": S1_MAX_SEVERE_FRAC,
            "severe_error_steps_min": SEVERE_ERROR_STEPS_MIN,
            "rejected_loss_steps_min": REJECTED_LOSS_STEPS_MIN,
            "severe_loss_steps_min": SEVERE_LOSS_STEPS_MIN,
            "bootstrap": asdict(BootstrapConfig()),
            "split": "leave one participant out",
        },
        input_paths=[*args.flow, args.references],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "flow_validate", "calibration_status": "not_applicable"},
    )
    candidates = {
        name: estimates for run in runs for name, estimates in _candidates(run, references).items()
    }
    held_out = evaluate_held_out(candidates, references)
    final_method, final_setting = held_out.final.split(":")
    final_run = next(run for run in runs if run["method"] == final_method)
    summary = summarize_errors(held_out.estimates, references)
    severe_frac = summary.n_severe / summary.n_measured if summary.n_measured else None
    guess = constant_guess(references)
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "alignment_run_id": runs[0]["alignment_run_id"],
        "flow_run_ids": {run["method"]: run["run_id"] for run in runs},
        "units": "steps/min",
        "calibration_status": "not_applicable",
        "view": "frontal",
        "s1": {
            "verdict": judge_s1(summary),
            "mae_steps_min": summary.mae_steps_min,
            "severe_frac_of_measured": severe_frac,
            "severe_or_rejected_frac_of_all": summary.n_severe_or_rejected / summary.n_clips,
            "n_rejected": summary.n_clips - summary.n_measured,
            "participant_bootstrap": _bootstrap(held_out.estimates, references),
        },
        "held_out": asdict(summary),
        "held_out_by_group": {
            group: asdict(
                summarize_errors(
                    [e for e in held_out.estimates if group in clip_groups(e.clip_key)], references
                )
            )
            for group in CLIP_GROUPS
        },
        "half_or_double": half_or_double(held_out.estimates, references),
        "constant_guess": {
            "all_clips": asdict(summarize_errors(guess, references)),
            "clips_measured_by_flow": asdict(
                summarize_errors(
                    [
                        g
                        for g, e in zip(
                            sorted(guess, key=lambda g: g.clip_key), held_out.estimates, strict=True
                        )
                        if e.cadence_steps_min is not None
                    ],
                    references,
                )
            ),
        },
        "chosen_for_participant": held_out.chosen,
        "n_participants_scored_with_frozen_choice": list(held_out.chosen.values()).count(
            held_out.final
        ),
        "frozen_choice": {
            "name": held_out.final,
            "method": final_method,
            "setting": final_setting,
            "method_settings": final_run["method_settings"],
            "config": final_run["settings"][final_setting],
        },
        "candidate_loss_steps_min": held_out.loss_steps_min,
        "candidates": {
            name: asdict(summarize_errors(rows, references)) for name, rows in candidates.items()
        },
        "clips": [
            {**asdict(e), "reference_cadence_steps_min": references[e.clip_key]}
            for e in held_out.estimates
        ],
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps({k: payload[k] for k in ("s1", "held_out", "frozen_choice")}, indent=2))
    return 0


def _incomparable(runs: list[dict], references: dict[str, float]) -> str | None:
    """兩種光流必須在相同條件下、對相同的走路執行；回傳不符合的原因。"""

    if [run["method"] for run in runs] != ["dis", "raft"]:
        return "需要 DIS 與 RAFT 各一份結果"
    if any(run["git_dirty"] for run in runs):
        return "光流結果來自尚未提交的程式碼"
    for name in ("alignment_run_id", "decode", "settings", "git_commit"):
        if runs[0][name] != runs[1][name]:
            return f"兩種光流的 {name} 不同，不能比較"
    for run in runs:
        measured = {row["clip_key"] for row in run["clips"]}
        if not measured & references.keys():
            return f"{run['method']} 的結果和參考步頻沒有共同的走路"
        if references.keys() - measured - set(run["not_aligned"]):
            return f"{run['method']} 的結果缺少走路，又沒有列為沒對上影片"
    return None


def _candidates(run: dict, references: dict[str, float]) -> dict[str, list[ClipEstimate]]:
    """每種參數組合一個候選；沒對上影片的走路算被拒絕。"""

    rows = {row["clip_key"]: row for row in run["clips"] if row["clip_key"] in references}
    candidates = {}
    for setting in run["settings"]:
        name = f"{run['method']}:{setting}"
        candidates[name] = [
            _estimate(name, key, rows[key]["settings"][setting])
            if key in rows
            else ClipEstimate(name, key, None, REASON_NOT_ALIGNED)
            for key in sorted(references)
        ]
    return candidates


def _bootstrap(
    estimates: tuple[ClipEstimate, ...], references: dict[str, float]
) -> dict[str, list[float] | None]:
    """重抽參與者（連同其所有走路），看 S1 的兩個數字會變動多少。"""

    by_person: dict[str, list[ClipEstimate]] = {}
    for estimate in estimates:
        by_person.setdefault(estimate.participant_id, []).append(estimate)

    def statistics(people: Sequence[list[ClipEstimate]]) -> tuple[float, float] | None:
        summary = summarize_errors([e for own in people for e in own], references)
        if summary.mae_steps_min is None:
            return None
        return summary.mae_steps_min, summary.n_severe / summary.n_measured

    intervals = resample_participants(list(by_person.values()), statistics, BootstrapConfig())
    names = ("mae_steps_min", "severe_frac_of_measured")
    return dict(zip(names, intervals or (None, None), strict=True))


def _estimate(name: str, key: str, result: dict) -> ClipEstimate:
    return ClipEstimate(
        name, key, result["cadence_steps_min"], result["reason"], tuple(result["flags"])
    )


if __name__ == "__main__":
    sys.exit(main())
