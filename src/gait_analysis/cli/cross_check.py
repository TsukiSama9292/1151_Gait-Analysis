"""比較兩種裁判能不能抓到骨架的嚴重錯誤，並判定 S4：光流，或多跑一個骨架模型。

輪流檢查四個姿態模型。第二個骨架是其他模型中，在原始影片上損失最小的那一個，所以是最強的對手。
另外列出「猜固定步頻」當裁判的結果：如果它也抓得到，代表嚴重錯誤本來就很離譜。

原始影片沿用劣化影片決定的門檻，分開列出，不混入 S4。

Usage:
    uv run gait cross-check --runs data/derived/treated/*/treated.json \
        --references results/reliability.json --out data/derived/runs/cross_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from gait_analysis.conditions import CLEAN, DEGRADED_CONDITIONS, NEW_POSE_MODELS
from gait_analysis.cross_check import (
    CONSTANT,
    FLOW,
    JUDGES,
    MAX_CLAIM_P,
    SECOND_SKELETON,
    Check,
    Judgement,
    judge_held_out,
    judge_s4,
    make_checks,
    summarize_judgements,
)
from gait_analysis.degradation_gate import meets_every_threshold
from gait_analysis.manifest import display_path, new_run_manifest, write_json_atomic
from gait_analysis.model_comparison import (
    REJECTED_LOSS_STEPS_MIN,
    SEVERE_ERROR_STEPS_MIN,
    SEVERE_LOSS_STEPS_MIN,
    ClipEstimate,
    clip_loss,
    constant_guess,
    load_references,
)
from gait_analysis.treated_results import TreatedRun, load_untreated_runs

REPO_ROOT = Path(__file__).resolve().parents[3]
# 規格 D8：主要誤報率 10%；另外兩個只用來看結論會不會隨門檻改變。
PRIMARY_FALSE_ALARM_RATE = 0.10
FALSE_ALARM_RATES = (0.05, PRIMARY_FALSE_ALARM_RATE, 0.20)

JudgeEstimates = Callable[[TreatedRun, str], Sequence[ClipEstimate]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="沒有修復的七份結果")
    parser.add_argument("--references", type=Path, required=True, help="含參考步頻的可靠度結果")
    parser.add_argument("--out", type=Path, required=True, help="比較結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    references = load_references(args.references)
    try:
        runs = load_untreated_runs(args.runs, references)
        guesses = constant_guess(references)
    except ValueError as exc:
        parser.error(str(exc))

    second = {model: _strongest_other(model, runs[CLEAN], references) for model in NEW_POSE_MODELS}
    judges: dict[str, JudgeEstimates] = {
        FLOW: lambda run, model: run.flow,
        SECOND_SKELETON: lambda run, model: run.pose[second[model]],
        CONSTANT: lambda run, model: guesses,
    }

    def checks_of(judge: str, conditions: Sequence[str]) -> list[Check]:
        return [
            check
            for condition in conditions
            for model in NEW_POSE_MODELS
            for check in make_checks(
                condition,
                runs[condition].pose[model],
                judges[judge](runs[condition], model),
                references,
            )
        ]

    degraded = {judge: checks_of(judge, DEGRADED_CONDITIONS) for judge in JUDGES}
    clean = {judge: checks_of(judge, (CLEAN,)) for judge in JUDGES}
    try:
        judged = {
            rate: {judge: judge_held_out(own, own, rate) for judge, own in degraded.items()}
            for rate in FALSE_ALARM_RATES
        }
    except ValueError as exc:
        parser.error(f"無法決定門檻：{exc}")
    primary = judged[PRIMARY_FALSE_ALARM_RATE]
    s4 = judge_s4(
        primary,
        degradation_matters=not meets_every_threshold(
            {name: runs[name].pose for name in DEGRADED_CONDITIONS}, references
        ),
    )

    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "severe_error_steps_min": SEVERE_ERROR_STEPS_MIN,
            "rejected_loss_steps_min": REJECTED_LOSS_STEPS_MIN,
            "severe_loss_steps_min": SEVERE_LOSS_STEPS_MIN,
            "max_claim_p": MAX_CLAIM_P,
            "primary_false_alarm_rate": PRIMARY_FALSE_ALARM_RATE,
            "false_alarm_rates": FALSE_ALARM_RATES,
            "pose_models": NEW_POSE_MODELS,
        },
        input_paths=[*args.runs, args.references],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "cross_check", "calibration_status": "not_applicable"},
    )
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "alignment_run_id": runs[CLEAN].alignment_run_id,
        "treated_run_ids": {name: run.run_id for name, run in runs.items()},
        "units": "steps/min",
        "view": "frontal",
        "calibration_status": "not_applicable",
        "second_skeleton_for": second,
        "s4": asdict(s4),
        "n_skeleton_refused": {
            model: sum(
                estimate.cadence_steps_min is None
                for condition in DEGRADED_CONDITIONS
                for estimate in runs[condition].pose[model]
            )
            for model in NEW_POSE_MODELS
        },
        "degraded_video": {f"{rate:g}": _summaries(own) for rate, own in judged.items()},
        "degraded_video_by_model": _split(primary, lambda check: check.model),
        "degraded_video_by_condition": _split(primary, lambda check: check.condition),
        "clean_video": _on_clean_video(degraded, clean),
        "severe_errors": _severe_errors(primary),
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps(payload["s4"], indent=2))
    return 0


def _strongest_other(model: str, clean: TreatedRun, references: Mapping[str, float]) -> str:
    """其他模型中，原始影片上損失最小的；拒絕與嚴重錯誤也算進損失。"""

    others = [name for name in NEW_POSE_MODELS if name != model]
    return min(
        others,
        key=lambda name: fmean(clip_loss(e, references[e.clip_key]) for e in clean.pose[name]),
    )


def _summaries(judged: Mapping[str, Sequence[Judgement]]) -> dict[str, dict]:
    return {judge: asdict(summarize_judgements(own)) for judge, own in judged.items()}


def _on_clean_video(
    degraded: Mapping[str, Sequence[Check]], clean: Mapping[str, Sequence[Check]]
) -> dict:
    """門檻由劣化影片決定；某個模型在劣化影片完全沒有步頻時，沒有門檻可用。"""

    try:
        judged = {
            judge: judge_held_out(degraded[judge], own, PRIMARY_FALSE_ALARM_RATE)
            for judge, own in clean.items()
        }
    except ValueError as exc:
        return {"judges": None, "reason": str(exc)}
    return {"judges": _summaries(judged), "reason": None}


def _split(
    judged: Mapping[str, Sequence[Judgement]], group: Callable[[Check], str]
) -> dict[str, dict]:
    names = dict.fromkeys(group(one.check) for one in judged[FLOW])
    return {
        name: _summaries(
            {
                judge: [one for one in own if group(one.check) == name]
                for judge, own in judged.items()
            }
        )
        for name in names
    }


def _severe_errors(judged: Mapping[str, Sequence[Judgement]]) -> list[dict]:
    """每個嚴重錯誤一筆，附每個裁判的分數、門檻與結果，方便逐筆檢查。"""

    rows = []
    for index, flow in enumerate(judged[FLOW]):
        check = flow.check
        if not check.severe:
            continue
        rows.append(
            {
                "clip_key": check.clip_key,
                "condition": check.condition,
                "model": check.model,
                "error_steps_min": check.error_steps_min,
                "judges": {
                    judge: {
                        "score_steps_min": own[index].check.score_steps_min,
                        "threshold_steps_min": own[index].threshold_steps_min,
                        "outcome": own[index].outcome,
                    }
                    for judge, own in judged.items()
                },
            }
        )
    return rows


if __name__ == "__main__":
    sys.exit(main())
