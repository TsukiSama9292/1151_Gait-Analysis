"""比較修復前後的步頻誤差：修復救回多少，以及會不會把好的影片弄壞。

每種修復都要有六種劣化的結果，也要有用在原始影片的結果，才看得到副作用。變化是「修復後減修復前」的
損失，負值表示變好；兩種修復之間則是「前者減後者」。

Usage:
    uv run gait compare-restorations --runs data/derived/treated*/*/treated.json \
        --references results/reliability.json --out data/derived/runs/restoration_comparison.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from itertools import permutations
from pathlib import Path

from gait_analysis.conditions import CLEAN, CONDITIONS, DEGRADED_CONDITIONS, NO_RESTORATION
from gait_analysis.degradation_gate import describe_arm, loss_change
from gait_analysis.manifest import display_path, new_run_manifest, write_json_atomic
from gait_analysis.model_comparison import (
    REJECTED_LOSS_STEPS_MIN,
    SEVERE_ERROR_STEPS_MIN,
    SEVERE_LOSS_STEPS_MIN,
    load_references,
)
from gait_analysis.treated_results import (
    TreatedRun,
    load_treated_run,
    why_incomparable,
)

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, nargs="+", required=True, help="所有結果")
    parser.add_argument("--references", type=Path, required=True, help="含參考步頻的可靠度結果")
    parser.add_argument("--out", type=Path, required=True, help="比較結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    references = load_references(args.references)
    try:
        runs = [load_treated_run(path, references) for path in args.runs]
    except ValueError as exc:
        parser.error(str(exc))
    problem = why_incomparable(runs)
    if problem:
        parser.error(problem)
    untreated = {run.condition: run for run in runs if run.restoration == NO_RESTORATION}
    restored = [run for run in runs if run.restoration != NO_RESTORATION]
    restorations = sorted({run.restoration for run in restored})
    if untreated.keys() != set(CONDITIONS) or not restorations:
        parser.error("需要七種條件沒有修復的結果，以及至少一種修復")
    degraded = {
        name: {
            run.condition: run
            for run in restored
            if run.restoration == name and run.condition != CLEAN
        }
        for name in restorations
    }
    for name, own in degraded.items():
        if own.keys() != set(DEGRADED_CONDITIONS):
            parser.error(f"{name} 沒有六種劣化的結果")
        on_clean = {
            run.restored_as
            for run in restored
            if run.restoration == name and run.condition == CLEAN
        }
        if on_clean != {run.restored_as for run in own.values()}:
            parser.error(f"{name} 用在原始影片的結果不齊全")

    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "severe_error_steps_min": SEVERE_ERROR_STEPS_MIN,
            "rejected_loss_steps_min": REJECTED_LOSS_STEPS_MIN,
            "severe_loss_steps_min": SEVERE_LOSS_STEPS_MIN,
        },
        input_paths=[*args.runs, args.references],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "compare_restorations", "calibration_status": "not_applicable"},
    )

    def change(name: str, *, before: dict[str, TreatedRun]) -> dict:
        pairs = [(before[c].pose, degraded[name][c].pose) for c in DEGRADED_CONDITIONS]
        return asdict(loss_change(pairs, references))

    clean = dict.fromkeys(DEGRADED_CONDITIONS, untreated[CLEAN])
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "alignment_run_id": runs[0].alignment_run_id,
        "treated_run_ids": {run.label: run.run_id for run in runs},
        "units": "steps/min",
        "view": "frontal",
        "calibration_status": "not_applicable",
        "restorations": {
            name: {
                "loss_change_from_unrestored": change(name, before=untreated),
                "loss_change_from_clean": change(name, before=clean),
            }
            for name in restorations
        },
        "restoration_differences": {
            f"{first}_minus_{second}": change(first, before=degraded[second])
            for first, second in permutations(restorations, 2)
        },
        "quality": {run.label: run.quality for run in runs},
        "results": {
            run.label: {
                "loss_change_over_pose_models": asdict(
                    loss_change([(untreated[run.condition].pose, run.pose)], references)
                ),
                "arms": {
                    arm: describe_arm(before, after, references)
                    for arm, before, after in _arms(untreated[run.condition], run)
                },
            }
            for run in restored
        },
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps(payload["restorations"], indent=2))
    return 0


def _arms(before: TreatedRun, after: TreatedRun) -> list[tuple]:
    """（名稱, 修復前, 修復後）：四個姿態模型與光流。"""

    return [
        *((model, before.pose[model], rows) for model, rows in after.pose.items()),
        ("flow", before.flow, after.flow),
    ]


if __name__ == "__main__":
    sys.exit(main())
