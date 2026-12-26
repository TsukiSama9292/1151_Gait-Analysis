"""產生可以公開的結果檔：移除參與者與逐段資料，只留彙總數字。

儲存庫是公開的，只放彙總數字（見 ``DATA_USE.md``）。完整結果留在不進版控的資料夾；公開檔記錄
完整結果的雜湊，被移除的部分留下筆數與雜湊，重跑後可以核對。只找得到兩個資料集的參與者編號。
只來自一個人的平均也會移除。

Usage:
    uv run gait publish-results --results data/derived/runs/flow_validation.json --out-dir results
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from gait_analysis.manifest import display_path, sha256_file, write_json_atomic

REPO_ROOT = Path(__file__).resolve().parents[3]
# TOAGA 的編號是 OAW01，Health&Gait 的編號是 PA000。
PARTICIPANT_ID = re.compile(r"OAW\d+|PA\d{3}")
COUNTS_OF_PEOPLE = ("n_participants", "n_measured_both")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, nargs="+", required=True, help="完整結果 JSON")
    parser.add_argument("--out-dir", type=Path, required=True, help="公開結果的資料夾")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    args = parser.parse_args(argv)

    for path in args.results:
        manifest_path = path.with_suffix(".manifest.json")
        if not manifest_path.is_file():
            parser.error(f"找不到執行紀錄：{manifest_path.name}")
        if path.parent.resolve() == args.out_dir.resolve():
            parser.error("公開結果不能覆寫完整結果")
        for source in (path, manifest_path):
            full = json.loads(source.read_text(encoding="utf-8"))
            public = _without_single_person_numbers(_without_people(full))
            public["full_result_sha256"] = sha256_file(source)
            out = args.out_dir / source.name
            write_json_atomic(out, public)
            print(f"wrote {display_path(out, args.repo_root)}")
    return 0


def _without_people(value: Any) -> Any:
    """清單只要有一筆提到參與者，就整份移除；字典則保留其中沒有提到參與者的欄位。"""

    if not _mentions_person(value):
        return value
    if isinstance(value, dict) and not any(PARTICIPANT_ID.search(key) for key in value):
        return {key: _without_people(item) for key, item in value.items()}
    if isinstance(value, dict | list):
        text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        return {
            "withheld_rows": len(value),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
        }
    # 單一編號的雜湊很容易反查，所以不附雜湊。
    return {"withheld_rows": 1, "sha256": None}


def _without_single_person_numbers(value: Any) -> Any:
    """只來自一個人的平均就是那個人的數值，不是彙總；人數與趟數保留。"""

    if isinstance(value, list):
        return [_without_single_person_numbers(item) for item in value]
    if not isinstance(value, dict):
        return value
    public = {key: _without_single_person_numbers(item) for key, item in value.items()}
    if not any(value.get(key) == 1 for key in COUNTS_OF_PEOPLE):
        return public
    for key, item in value.items():
        if isinstance(item, float) and key != "confidence":
            public[key] = None
    return {**public, "withheld_reason": "only_one_participant"}


def _mentions_person(value: Any) -> bool:
    return PARTICIPANT_ID.search(json.dumps(value, ensure_ascii=False)) is not None


if __name__ == "__main__":
    sys.exit(main())
