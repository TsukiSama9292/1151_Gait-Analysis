"""比較光流步頻與參考步頻，和三個臨床量表的趨勢是否相近；只輸出彙總。

Usage:
    uv run gait clinical-trends --flow data/derived/runs/flow_validation.json \
        --scales data/external/toaga/Table1.xlsx --out results/clinical_trends.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from gait_analysis.clinical_trends import (
    MIN_WALKS,
    SCALE_COLUMNS,
    WalkCadence,
    average_by_person,
    load_scales,
    measure_trends,
)
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    package_versions,
    write_json_atomic,
)
from gait_analysis.participant_stats import BootstrapConfig
from gait_analysis.walker import ClipIdentity

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flow", type=Path, required=True, help="含逐趟步頻的光流驗證結果")
    parser.add_argument("--scales", type=Path, required=True, help="參與者量表分數（xlsx）")
    parser.add_argument("--out", type=Path, required=True, help="趨勢 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    flow = json.loads(args.flow.read_text(encoding="utf-8"))
    # 逐趟結果是留一參與者的估計；每個人選到的都要是凍結的方法，才等於用凍結方法量的步頻。
    if flow["n_participants_scored_with_frozen_choice"] != len(flow["chosen_for_participant"]):
        parser.error("有參與者的步頻不是用凍結的光流方法量的")
    walks = [
        WalkCadence(
            participant_id=ClipIdentity.from_key(row["clip_key"]).participant_id,
            flow_steps_min=row["cadence_steps_min"],
            reference_steps_min=row["reference_cadence_steps_min"],
        )
        for row in flow["clips"]
        if row["cadence_steps_min"] is not None
    ]
    people = {ClipIdentity.from_key(row["clip_key"]).participant_id for row in flow["clips"]}
    cadences = average_by_person(walks)
    bootstrap = BootstrapConfig()
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={
            "scales": SCALE_COLUMNS,
            "min_walks": MIN_WALKS,
            "bootstrap": asdict(bootstrap),
        },
        input_paths=[args.flow, args.scales],
        seed=bootstrap.seed,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "clinical_trends", "calibration_status": "not_applicable"},
    )
    manifest.packages.update(package_versions(("openpyxl",)))
    trends = measure_trends(cadences, load_scales(args.scales), bootstrap)
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "flow_run_id": flow["run_id"],
        "units": {"cadence": "steps/min", "tug_s": "s"},
        "view": "frontal",
        "frame_rate": "每格的實際時間見 flow_run_id 所用的對時結果",
        "calibration_status": "not_applicable",
        "note": (
            "重現檢查：人數很少，沒有校正年齡、性別與身高，沒有做顯著性檢定，不能用於診斷或跌倒預測"
        ),
        "n_participants": len(cadences),
        "n_people_with_too_few_walks": len(people) - len(cadences),
        "n_walks": sum(walk.participant_id in cadences for walk in walks),
        "n_walks_rejected": len(flow["clips"]) - len(walks),
        "trends": [asdict(trend) for trend in trends],
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    for trend in trends:
        print(trend)
    print(f"wrote {display_path(args.out, args.repo_root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
