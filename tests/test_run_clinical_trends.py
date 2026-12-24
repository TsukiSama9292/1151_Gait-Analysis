"""步態特徵與量表的趨勢：由指令進入點檢查彙整方式與相關係數。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from openpyxl import Workbook

from gait_analysis import cli
from gait_analysis.errors import StageError

SCALES = ["POMA-Gait", "BBS", "TUG (s) "]


def explore(
    tmp_path: Path,
    walks: dict[str, list[float | None]],
    scales: dict[str, tuple],
    references: dict[str, float],
    *,
    n_frozen: int | None = None,
) -> dict:
    """``walks`` 是每人各趟的光流步頻；每人只有一個參考值。``scales`` 依 ``SCALES`` 排列。"""

    flow = tmp_path / "flow.json"
    rows = [
        {
            "clip_key": f"{who}|top|front|{index}",
            "cadence_steps_min": cadence,
            "reference_cadence_steps_min": references[who],
        }
        for who, own in walks.items()
        for index, cadence in enumerate(own, start=1)
    ]
    flow.write_text(
        json.dumps(
            {
                "run_id": "flow-run",
                "clips": rows,
                "chosen_for_participant": dict.fromkeys(walks, "raft"),
                "n_participants_scored_with_frozen_choice": len(walks)
                if n_frozen is None
                else n_frozen,
            }
        )
    )
    table = Workbook()
    sheet = table.active
    sheet.append(["Participant No.", *SCALES])
    for who, values in scales.items():
        sheet.append([str(int(who.removeprefix("OAW"))), *values])
    # 原始檔案在參與者下方還有統計列與說明文字。
    sheet.append(["mean", 1.0, 1.0, 1.0])
    sheet.append(["BBS = Berg balance test"])
    table.save(tmp_path / "scales.xlsx")
    out = tmp_path / "trends.json"
    argv = ["clinical-trends", "--flow", str(flow), "--scales", str(tmp_path / "scales.xlsx")]
    assert cli.main([*argv, "--out", str(out)]) == 0
    assert (tmp_path / "trends.manifest.json").is_file()
    return json.loads(out.read_text())


def test_trends_are_rank_correlations_between_people(tmp_path: Path) -> None:
    walks = {f"OAW0{i}": [80.0 + 10 * i] * 3 for i in range(1, 6)}
    # 參考值只有前兩人的順序和光流相反。
    references = {"OAW01": 100.0, "OAW02": 90.0, "OAW03": 110.0, "OAW04": 120.0, "OAW05": 130.0}
    scales = {
        "OAW01": (1, 40, 20),
        "OAW02": (2, 50, 15),
        "OAW03": (4, 45, 12),
        "OAW04": (3, 55, 9),
        "OAW05": (5, 56, 8),
    }

    result = explore(tmp_path, walks, scales, references)

    trends = {row["scale"]: row for row in result["trends"]}
    assert list(trends) == ["poma_gait", "bbs", "tug_s"]
    # rho = 1 - 6 * sum(d^2) / (5 * 24)。光流：兩人差一名，1 - 12/120；參考值再多兩人差一名。
    assert trends["poma_gait"]["flow_rho"] == pytest.approx(0.9)
    assert trends["poma_gait"]["reference_rho"] == pytest.approx(0.8)
    assert trends["poma_gait"]["difference"] == pytest.approx(0.1)
    assert trends["tug_s"]["flow_rho"] == pytest.approx(-1.0)
    # 手算：arctanh(0.9) = 1.4722；1.96 * sqrt(1.405 / 2) = 1.6428；tanh 後為 -0.169 與 0.996。
    assert trends["poma_gait"]["flow_interval"] == pytest.approx([-0.169, 0.996], abs=0.002)
    assert result["n_participants"] == 5
    # 重抽參與者的差距區間要包含點估計，而且有寬度。
    low, high = trends["poma_gait"]["difference_interval"]
    assert low < 0.1 < high


def test_a_scale_without_differences_has_no_trend(tmp_path: Path) -> None:
    walks = {f"OAW0{i}": [90.0 + i] * 3 for i in range(1, 5)}
    scales = {who: (12, i, 10 - i) for i, who in enumerate(walks)}

    result = explore(tmp_path, walks, scales, dict.fromkeys(walks, 100.0))

    first, second, _ = result["trends"]
    assert (first["flow_rho"], first["flow_interval"], first["difference"]) == (None, None, None)
    # 參考值全部相同時也沒有趨勢可比。
    assert (second["flow_rho"], second["reference_rho"]) == (pytest.approx(1.0), None)


def test_people_with_fewer_than_three_measured_walks_are_left_out(tmp_path: Path) -> None:
    walks = {who: [100.0 + i, 101.0 + 2 * i, 99.0] for i, who in enumerate(["OAW01", "OAW02"])}
    walks |= {"OAW03": [95.0, 97.0, 90.0], "OAW05": [80.0, None, 81.0]}
    scales = {who: (index, index, index) for index, who in enumerate(walks, start=1)}

    result = explore(tmp_path, walks, scales, dict.fromkeys(walks, 100.0))

    assert (result["n_participants"], result["n_people_with_too_few_walks"]) == (3, 1)
    # 用到 3 人各 3 趟；另一人量到的 2 趟不列入。
    assert (result["n_walks"], result["n_walks_rejected"]) == (9, 1)
    assert "OAW" not in json.dumps(result)


@pytest.mark.parametrize("score", [None, "N/A", "14*"])
def test_a_missing_score_stops_the_run(tmp_path: Path, score: str | None) -> None:
    walks = {f"OAW0{i}": [90.0 + i] * 3 for i in range(1, 5)}
    scales: dict[str, tuple] = {who: (i, i, i) for i, who in enumerate(walks)}
    scales["OAW02"] = (3, score, 3)

    with pytest.raises(StageError, match="1 participants lack clinical scores"):
        explore(tmp_path, walks, scales, dict.fromkeys(walks, 100.0))


def test_too_few_people_stops_the_run(tmp_path: Path) -> None:
    walks = {"OAW01": [90.0] * 3, "OAW02": [95.0] * 3}

    with pytest.raises(StageError, match="fewer than three"):
        explore(tmp_path, walks, {who: (1, 2, 3) for who in walks}, dict.fromkeys(walks, 100.0))


def test_walks_not_measured_with_the_frozen_method_are_refused(tmp_path: Path) -> None:
    walks = {f"OAW0{i}": [90.0 + i] * 3 for i in range(1, 5)}
    scales = {who: (i, i, i) for i, who in enumerate(walks)}

    with pytest.raises(SystemExit):
        explore(tmp_path, walks, scales, dict.fromkeys(walks, 100.0), n_frozen=3)
