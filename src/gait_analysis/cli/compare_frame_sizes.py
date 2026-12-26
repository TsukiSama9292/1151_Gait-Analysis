"""檢查把影格縮小有沒有改變步頻：同一個姿態模型、同一批走路，只有影格高度不同。

不使用參考步頻。只計入期末報告的那些走路，輸出只有彙總數字。

Usage:
    uv run gait compare-frame-sizes --small data/derived/runs/cadence_rtmpose_960.json \
        --original data/derived/runs/cadence_rtmpose_1920.json \
        --out data/derived/runs/frame_size_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from gait_analysis.health_gait_flow import summarize_agreement
from gait_analysis.manifest import display_path, new_run_manifest, write_json_atomic
from gait_analysis.walker import ClipIdentity

REPO_ROOT = Path(__file__).resolve().parents[3]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--small", type=Path, required=True, help="縮小影格的步頻結果")
    parser.add_argument("--original", type=Path, required=True, help="原始影格的步頻結果")
    parser.add_argument("--out", type=Path, required=True, help="比較結果 JSON")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    small, original = (
        json.loads(path.read_text(encoding="utf-8")) for path in (args.small, args.original)
    )
    for key, name in (("pose_model", "姿態模型"), ("alignment_run_id", "對時結果")):
        if small[key] != original[key]:
            parser.error(f"兩份結果的{name}不同")
    if small["frame_height_px"] >= original["frame_height_px"]:
        parser.error("--small 的影格高度必須小於 --original")
    if small["git_dirty"] or original["git_dirty"]:
        parser.error("步頻結果來自尚未提交的程式")
    at_small, at_original = _walks(small), _walks(original)
    if not at_small or at_small.keys() != at_original.keys():
        parser.error("兩份結果的走路不同，或沒有任何走路")

    manifest_path = args.out.with_suffix(".manifest.json")
    manifest = new_run_manifest(
        config={"signal": small["primary_signal"], "walks": "report_analysis"},
        input_paths=[args.small, args.original],
        seed=0,
        repo_root=args.repo_root,
        ignore_paths=[args.out, manifest_path],
        notes={
            "stage": "compare_frame_sizes",
            "reference_cadence_used": False,
            "calibration_status": "not_applicable",
        },
    )
    pairs = [
        (ClipIdentity.from_key(key).participant_id, at_small[key], at_original[key])
        for key in sorted(at_small)
    ]
    payload = {
        "run_id": manifest.run_id,
        "git_commit": manifest.git_commit,
        "git_dirty": manifest.git_dirty,
        "config_sha256": manifest.config_sha256,
        "pose_model": small["pose_model"],
        "frame_height_px": {
            "small": small["frame_height_px"],
            "original": original["frame_height_px"],
        },
        "small_minus_original": asdict(summarize_agreement(pairs)),
        "n_measured_only_at": {
            "small": sum(a is not None and b is None for _, a, b in pairs),
            "original": sum(a is None and b is not None for _, a, b in pairs),
        },
    }
    write_json_atomic(args.out, payload)
    manifest.record_output(args.out, display_path=display_path(args.out, args.repo_root))
    manifest.mark_finished()
    manifest.write(manifest_path)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def _walks(result: dict) -> dict[str, float | None]:
    return {
        row["clip_key"]: row["cadence_steps_min"]
        for row in result["clips"]
        if row["signal"] == result["primary_signal"] and row["in_report_analysis"]
    }


if __name__ == "__main__":
    sys.exit(main())
