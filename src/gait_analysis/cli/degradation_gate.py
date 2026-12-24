"""判定劣化是否影響步頻（規格 D3），並列出每種條件的誤差與變化。

Usage:
    uv run gait degradation-gate --runs data/derived/treated/*/treated.json \
        --references results/reliability.json --out results/degradation_gate.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from gait_analysis.conditions import (
    CLEAN,
    CONDITIONS,
    DEGRADED_CONDITIONS,
    NEW_POSE_MODELS,
    NO_RESTORATION,
)
from gait_analysis.degradation_gate import (
    ModelEstimates,
    describe_arm,
    loss_change,
    meets_every_threshold,
    shared_severe_clips,
)
from gait_analysis.flow_validation import S1_MAX_MAE_STEPS_MIN, S1_MAX_SEVERE_FRAC, judge_s1
from gait_analysis.manifest import display_path, new_run_manifest, write_json_atomic
from gait_analysis.model_comparison import (
    REJECTED_LOSS_STEPS_MIN,
    SEVERE_ERROR_STEPS_MIN,
    SEVERE_LOSS_STEPS_MIN,
    load_references,
    summarize_errors,
)
from gait_analysis.treated_results import (
    load_treated_run,
    why_incomparable,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="各條件的結果")
    parser.add_argument("--references", type=Path, required=True, help="含參考步頻的可靠度結果")
    parser.add_argument("--out", type=Path, required=True, help="關卡結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    references = load_references(args.references)
    try:
        loaded = [load_treated_run(path, references) for path in args.runs]
    except ValueError as exc:
        parser.error(str(exc))
    runs = {run.condition: run for run in loaded}
    if len(loaded) != len(CONDITIONS) or runs.keys() != set(CONDITIONS):
        parser.error("需要原始影片和六種劣化各一份結果")
    if any(run.restoration != NO_RESTORATION for run in loaded):
        parser.error("關卡只看沒有修復的結果")
    problem = why_incomparable(loaded)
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
            "conditions": CONDITIONS,
            "pose_models": NEW_POSE_MODELS,
        },
        input_paths=[*args.runs, args.references],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "degradation_gate", "calibration_status": "not_applicable"},
    )
    pose = {name: run.pose for name, run in runs.items()}
    flow = {name: run.flow for name, run in runs.items()}
    clean = pose[CLEAN]
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "alignment_run_id": loaded[0].alignment_run_id,
        "treated_run_ids": {name: run.run_id for name, run in runs.items()},
        "units": "steps/min",
        "view": "frontal",
        "calibration_status": "not_applicable",
        "frozen_rule": {
            "degradation_affects_cadence": not meets_every_threshold(
                {name: pose[name] for name in DEGRADED_CONDITIONS}, references
            ),
            "clean_video_meets_thresholds": {
                model: judge_s1(summarize_errors(rows, references)) == "passed"
                for model, rows in clean.items()
            },
        },
        "primary_loss_change": asdict(
            loss_change([(clean, pose[name]) for name in DEGRADED_CONDITIONS], references)
        ),
        "conditions": {
            name: {
                "loss_change_over_pose_models": asdict(
                    loss_change([(clean, pose[name])], references)
                ),
                "arms": {
                    **{
                        model: describe_arm(clean[model], rows, references)
                        for model, rows in pose[name].items()
                    },
                    "flow": describe_arm(flow[CLEAN], flow[name], references),
                },
                "severe_in_two_or_more_pose_models": _shared(clean, pose[name], references),
            }
            for name in CONDITIONS
        },
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps({k: payload[k] for k in ("frozen_rule", "primary_loss_change")}, indent=2))
    return 0


def _shared(
    clean: ModelEstimates,
    models: ModelEstimates,
    references: dict[str, float],
) -> dict[str, list[str]]:
    shared = shared_severe_clips(models, references)
    before = shared_severe_clips(clean, references)
    return {"clips": shared, "new_since_clean": sorted(set(shared) - set(before))}


if __name__ == "__main__":
    sys.exit(main())
