"""看到光流結果之前，固定 Health&Gait 的參考值排除名單與參與者分組。

只讀參考資料與年齡，不讀光流圖、骨架或任何影片估計值。

Usage:
    uv run gait health-gait-plan --seen results/health_gait_appendix.participant_speed.csv \
        --metadata-dir data/derived/health_and_gait/Health_Gait \
        --out data/derived/runs/health_gait_flow_plan.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from gait_analysis.health_gait import load_reference
from gait_analysis.health_gait_flow import (
    MAX_REFERENCE_MISMATCH_FRAC,
    N_TEST,
    N_TRAIN,
    OLDER_AGE_YEARS,
    SPEEDS,
    check_references,
    count_reasons,
    split_people,
)
from gait_analysis.manifest import (
    display_path,
    new_run_manifest,
    sha256_file,
    write_json_atomic,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLIT_SEED = "health-gait-flow-2026-12-25"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, required=True, help="參考資料所在資料夾")
    parser.add_argument("--seen", type=Path, required=True, help="先前看過的參與者（CSV）")
    parser.add_argument("--out", type=Path, required=True, help="計畫 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    table = load_reference(args.metadata_dir)
    ages = {
        str(who): None if pd.isna(age) else float(age)
        for who, age in zip(table["ID"], table["Age"], strict=True)
    }
    seen = sorted(set(pd.read_csv(args.seen)["participant_id"].astype(str)))
    unknown = set(seen) - ages.keys()
    if unknown:
        parser.error(f"看過的名單有 {len(unknown)} 人不在參考資料中")
    references = check_references(table)
    split = split_people(
        {who: age for who, age in ages.items() if who not in set(seen)}, seed=SPLIT_SEED
    )

    manifest_path = args.out.with_suffix(".manifest.json")
    gait_csv = args.metadata_dir / "gait_parameters.csv"
    measures_csv = args.metadata_dir / "patients_measures.csv"
    manifest = new_run_manifest(
        config={
            "max_reference_mismatch_frac": MAX_REFERENCE_MISMATCH_FRAC,
            "split": {"seed": SPLIT_SEED, "train": N_TRAIN, "test": N_TEST},
            "older_age_years": OLDER_AGE_YEARS,
        },
        input_paths=[gait_csv, measures_csv, args.seen],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={"stage": "health_gait_plan", "calibration_status": "not_applicable"},
    )
    by_group = {
        name: {
            speed: count_reasons(
                [
                    row.excluded_reason or "kept"
                    for row in references
                    if row.speed == speed and (row.participant_id in seen) == is_seen
                ]
            )
            for speed in SPEEDS
        }
        for name, is_seen in (("seen", True), ("unseen", False))
    }
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "units": "steps/min",
        "gait_parameters_sha256": sha256_file(gait_csv),
        "seen_participant_ids": seen,
        "n_references": by_group,
        "split": {**asdict(split), "sha256": split.sha256},
        "older_participant_ids": sorted(
            who for who, age in ages.items() if age is not None and age >= OLDER_AGE_YEARS
        ),
        "references": [asdict(row) for row in references],
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps(by_group, indent=2))
    print(f"wrote {display_path(args.out, args.repo_root)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
