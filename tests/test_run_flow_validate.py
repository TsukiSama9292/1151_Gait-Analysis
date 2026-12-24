"""光流驗證：由指令進入點檢查選擇規則、留一參與者評估與 S1 判定。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gait_analysis import cli

REFERENCE = 100.0


def validate(
    tmp_path: Path,
    methods: dict[str, dict[str, float | None]],
    *,
    changed: dict[str, dict] | None = None,
) -> dict:
    """結果檔依 ``methods`` 的順序傳入；只給一種方法時，另一種每趟都差 19 步/分。

    ``methods`` 是方法對應每趟的步頻；None 表示拒絕，缺少的走路表示沒對上影片。
    ``changed`` 用來改寫某個方法的結果檔欄位。
    """

    keys = sorted({key for cadences in methods.values() for key in cadences})
    for method in {"dis", "raft"} - methods.keys():
        methods = methods | {method: dict.fromkeys(keys, REFERENCE + 19)}
    paths = []
    for method, cadences in methods.items():
        rows = [
            {
                "clip_key": key,
                "settings": {
                    "only": {
                        "cadence_steps_min": value,
                        "reason": "no_periodicity" if value is None else None,
                        "flags": [],
                    }
                },
            }
            for key, value in cadences.items()
        ]
        paths.append(tmp_path / f"{method}.json")
        paths[-1].write_text(
            json.dumps(
                {
                    "run_id": f"run-{method}",
                    "method": method,
                    "method_settings": {},
                    "settings": {"only": {"leg_top_frac": 0.55}},
                    "alignment_run_id": "one",
                    "decode": {},
                    "git_commit": "abc",
                    "git_dirty": False,
                    "not_aligned": [key for key in keys if key not in cadences],
                    "clips": rows,
                }
                | (changed or {}).get(method, {})
            )
        )
    references = tmp_path / "references.json"
    references.write_text(
        json.dumps(
            {
                "predictions": [
                    {"clip_key": key, "reference_cadence_steps_min": REFERENCE} for key in keys
                ]
            }
        )
    )
    out = tmp_path / "out.json"
    argv = ["flow-validate", "--flow", *map(str, paths), "--references", str(references)]
    assert cli.main([*argv, "--out", str(out)]) == 0
    assert (tmp_path / "out.manifest.json").is_file()
    return json.loads(out.read_text(encoding="utf-8"))


def walks(errors: dict[str, tuple[float | None, float | None]]) -> dict[str, float | None]:
    """每人一趟正面、一趟背面，數值是和參考步頻的差。"""

    return {
        f"{person}|top|{direction}|1": None if error is None else REFERENCE + error
        for person, pair in errors.items()
        for direction, error in zip(("front", "back"), pair, strict=True)
    }


def test_each_person_is_scored_with_the_choice_made_by_the_others(tmp_path: Path) -> None:
    result = validate(
        tmp_path,
        {
            "dis": walks({"OAW01": (0, 0), "OAW02": (0, 0), "OAW03": (30, 30)}),
            "raft": walks({"OAW01": (15, 15), "OAW02": (15, 15), "OAW03": (15, 15)}),
        },
    )

    # OAW01 看其他兩人：嚴重錯誤算 40，dis 是 (0 + 40) / 2 = 20，
    # raft 是 15，所以選 raft；OAW03 則選 dis。
    assert result["chosen_for_participant"] == {
        "OAW01": "raft:only",
        "OAW02": "raft:only",
        "OAW03": "dis:only",
    }
    # 全部人一起選：dis 是 40 / 3，raft 是 15。
    assert result["frozen_choice"]["name"] == "dis:only"
    assert result["candidate_loss_steps_min"] == pytest.approx(
        {"dis:only": 40 / 3, "raft:only": 15.0}
    )
    assert result["held_out"]["mae_steps_min"] == pytest.approx((4 * 15 + 2 * 30) / 6)
    assert result["held_out"]["n_severe"] == 2
    assert result["s1"]["verdict"] == "failed"
    assert result["n_participants_scored_with_frozen_choice"] == 1


def test_rejecting_hard_walks_does_not_help_a_method(tmp_path: Path) -> None:
    result = validate(
        tmp_path,
        {
            "dis": walks({"OAW01": (0, None), "OAW02": (0, None), "OAW03": (0, None)}),
            "raft": walks({"OAW01": (9, 9), "OAW02": (9, 9), "OAW03": (9, 9)}),
        },
    )

    # dis 量得到的都很準，但一半被拒絕：平均損失 10，比 raft 的 9 差。
    assert result["frozen_choice"]["name"] == "raft:only"
    assert result["candidates"]["dis:only"]["rejected"] == {"no_periodicity": 3}


def test_rejecting_a_wrong_cadence_beats_reporting_it(tmp_path: Path) -> None:
    result = validate(
        tmp_path,
        {
            "dis": walks({"OAW01": (0, 25), "OAW02": (0, 25)}),
            "raft": walks({"OAW01": (0, None), "OAW02": (0, None)}),
        },
    )

    # 每人平均：dis 是 (0 + 40) / 2，raft 是 (0 + 20) / 2。
    assert result["frozen_choice"]["name"] == "raft:only"


def test_a_tie_goes_to_the_traditional_method_whatever_the_order(tmp_path: Path) -> None:
    same = walks({"OAW01": (2, 2), "OAW02": (2, 2)})

    assert validate(tmp_path, {"raft": same, "dis": same})["frozen_choice"]["name"] == "dis:only"


def test_cadence_near_half_or_double_is_counted(tmp_path: Path) -> None:
    result = validate(
        tmp_path,
        {
            "dis": walks({"OAW01": (-48, 2), "OAW02": (95, 30)}),
            "raft": walks({"OAW01": (50, 50), "OAW02": (50, 50)}),
        },
    )

    assert result["half_or_double"] == {"half": 1, "double": 1}


def test_s1_passes_with_small_errors_and_reports_an_interval_over_people(tmp_path: Path) -> None:
    result = validate(tmp_path, {"dis": walks({"OAW01": (4, -4), "OAW02": (4.5, -5.5)})})

    s1 = result["s1"]
    assert s1["verdict"] == "passed"
    assert s1["mae_steps_min"] == pytest.approx(4.5)
    # 兩人的平均誤差是 4 與 5：標準誤 0.5，t(1) 的 97.5% 分位數是 12.706。
    interval = result["held_out"]["participant_mae_interval"]
    assert interval["n_participants"] == 2
    assert interval["low"] == pytest.approx(4.5 - 12.706 * 0.5, abs=0.001)
    assert interval["high"] == pytest.approx(4.5 + 12.706 * 0.5, abs=0.001)


def test_s1_fails_when_exactly_one_in_twenty_walks_is_severe(tmp_path: Path) -> None:
    cadences = {f"OAW0{p}|top|front|{n}": REFERENCE for p in (1, 2) for n in range(1, 11)}
    cadences["OAW01|top|front|1"] = REFERENCE + 21

    s1 = validate(tmp_path, {"dis": cadences})["s1"]

    # 標準是「不到 5%」，剛好 5% 不算通過。
    assert s1["mae_steps_min"] == pytest.approx(21 / 20)
    assert s1["severe_frac_of_measured"] == pytest.approx(0.05)
    assert s1["verdict"] == "failed"


def test_s1_cannot_be_passed_by_rejecting_walks(tmp_path: Path) -> None:
    cadences = {f"OAW0{p}|top|front|{n}": REFERENCE for p in (1, 2) for n in range(1, 11)}
    cadences["OAW01|top|front|1"] = None

    s1 = validate(tmp_path, {"dis": cadences})["s1"]

    # 量到的都準，但被拒絕的一趟若其實算錯，就會達到 5%。
    assert s1["severe_or_rejected_frac_of_all"] == pytest.approx(0.05)
    assert s1["verdict"] == "depends_on_rejected_walks"


def test_walks_without_a_video_position_count_as_rejected(tmp_path: Path) -> None:
    complete = walks({"OAW01": (1, 1), "OAW02": (1, 1)})
    partial = {key: value for key, value in complete.items() if key != "OAW02|top|back|1"}

    result = validate(tmp_path, {"dis": complete, "raft": partial})

    assert result["candidates"]["raft:only"]["rejected"] == {"clip_not_aligned_to_video": 1}
    assert result["held_out_by_group"]["front"]["n_clips"] == 2
    assert result["held_out_by_group"]["bottom"]["n_clips"] == 0


def test_flow_results_without_any_referenced_walk_are_refused(tmp_path: Path) -> None:
    flow = {"run_id": "a", "method": "dis", "alignment_run_id": "one", "settings": {}, "clips": []}
    (tmp_path / "flow.json").write_text(json.dumps(flow))
    row = {"clip_key": "OAW01|top|front|1", "reference_cadence_steps_min": 100.0}
    (tmp_path / "references.json").write_text(json.dumps({"predictions": [row]}))

    with pytest.raises(SystemExit):
        cli.main(
            [
                "flow-validate",
                *("--flow", str(tmp_path / "flow.json")),
                *("--references", str(tmp_path / "references.json")),
                *("--out", str(tmp_path / "out.json")),
            ]
        )


@pytest.mark.parametrize(
    "different",
    [
        {"decode": {"analysis_height_px": 480}},
        {"settings": {"other": {}}},
        {"alignment_run_id": "two"},
        {"git_commit": "def"},
        {"git_dirty": True},
        {"clips": []},
        {"method": "dis"},
    ],
)
def test_results_made_under_different_conditions_are_refused(
    tmp_path: Path, different: dict
) -> None:
    complete = walks({"OAW01": (1, 1), "OAW02": (1, 1)})

    with pytest.raises(SystemExit):
        validate(tmp_path, {"dis": complete}, changed={"raft": different})
