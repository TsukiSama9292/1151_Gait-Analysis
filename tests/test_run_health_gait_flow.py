"""Health&Gait 側面光流：由兩個指令進入點檢查排除規則、讀圖與單次測試的保護。"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from health_gait_fixtures import clean_git_repo

from gait_analysis import cli

FPS = 30.0
SINGLE_S, DOUBLE_S = 0.40, 0.20  # 一步 = 0.40 + 0.20 / 2 = 0.5 秒，也就是 120 步/分。


def write_metadata(root: Path, people: dict[str, dict[str, float | None]]) -> Path:
    """``people`` 只列出和「120 步/分且支撐時間相符」不同的欄位。"""

    root.mkdir(parents=True, exist_ok=True)
    usual = {
        f"{name}_{speed}": value
        for speed in ("UGS", "FGS")
        for name, value in (("Cadence", 120.0), ("MonoSP", SINGLE_S), ("BiSP", DOUBLE_S))
    }
    pd.DataFrame([{"ID": who, **usual, **own} for who, own in people.items()]).to_csv(
        root / "gait_parameters.csv", index=False
    )
    pd.DataFrame([{"ID": who, "Sex": 0, "Age": 30} for who in people]).to_csv(
        root / "patients_measures.csv", index=False
    )
    return root


def write_seen(path: Path, people: list[str]) -> Path:
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["participant_id", "speed"])
        writer.writerows([who, speed] for who in people for speed in ("UGS", "FGS"))
    return path


def write_walk(folder: Path, cadence_steps_min: float | None, *, seconds: float = 3.0) -> None:
    """側面走路的光流圖：身體往右，兩腿張合；步頻為 None 時整個人滑過畫面。"""

    folder.mkdir(parents=True)
    for index in range(int(seconds * FPS)):
        phase = 0.0 if cadence_steps_min is None else math.pi * cadence_steps_min / 60 * index / FPS
        centre = 60 + index * 3
        forward, vertical = np.zeros((270, 480)), np.zeros((270, 480))
        forward[60:150, centre - 15 : centre + 15] = 1.0
        for side in (-1, 1):
            foot = centre + round(side * 18 * math.sin(phase))
            forward[140:200, foot - 6 : foot + 6] = 1.0 + 0.8 * side * math.cos(phase)
            vertical[140:200, foot - 6 : foot + 6] = 0.3 * math.cos(phase)
        speed = np.hypot(forward, vertical)
        hsv = np.zeros((270, 480, 3), np.uint8)
        hsv[..., 0] = np.degrees(np.arctan2(vertical, forward)) % 360 / 2
        hsv[..., 1] = 255
        # 資料集的亮度在每格各自拉滿。
        hsv[..., 2] = speed / speed.max() * 255
        cv2.imwrite(str(folder / f"{index:03d}.png"), cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))


def write_pose(
    path: Path, cadence_steps_min: float, *, seconds: float = 3.0, lift_px: float = 0.0
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frames = []
    for index in range(int(seconds * FPS)):
        half = 18 * math.sin(math.pi * cadence_steps_min / 60 * index / FPS)
        lift = lift_px * math.cos(math.pi * cadence_steps_min / 60 * index / FPS)
        x = 60 + index * 3
        frames.append(
            {
                "frame": index,
                "joints": {
                    "l_ankle": {"x": x - half, "y": 195.0 - lift},
                    "r_ankle": {"x": x + half, "y": 195.0 + lift},
                },
            }
        )
    path.write_text(json.dumps(frames))


def make_plan(tmp_path: Path, metadata: Path, seen: list[str]) -> dict:
    out = tmp_path / "plan.json"
    if not (tmp_path / "repo").exists():
        clean_git_repo(tmp_path / "repo")
    argv = ["health-gait-plan", "--metadata-dir", str(metadata), "--out", str(out)]
    argv += ["--repo-root", str(tmp_path / "repo")]
    assert cli.main([*argv, "--seen", str(write_seen(tmp_path / "seen.csv", seen))]) == 0
    assert (tmp_path / "plan.manifest.json").is_file()
    return json.loads(out.read_text())


def run_flow(
    tmp_path: Path, metadata: Path, *, people: str = "unseen", name: str = "result"
) -> dict:
    out = tmp_path / f"{name}.json"
    argv = ["health-gait-flow", "--plan", str(tmp_path / "plan.json"), "--people", people]
    argv += ["--flow-root", str(tmp_path / "flow"), "--pose-root", str(tmp_path / "pose")]
    argv += ["--repo-root", str(tmp_path / "repo")]
    assert cli.main([*argv, "--metadata-dir", str(metadata), "--out", str(out)]) == 0
    assert (tmp_path / f"{name}.manifest.json").is_file()
    return json.loads(out.read_text())


def test_references_that_contradict_their_own_support_times_are_excluded(tmp_path: Path) -> None:
    metadata = write_metadata(
        tmp_path / "meta",
        {
            "PA000": {},
            "PA001": {"Cadence_UGS": 109.0},  # 支撐時間推得 120，差 10.1%。
            "PA002": {"Cadence_UGS": 110.0},  # 差 9.1%，保留。
            "PA003": {"MonoSP_UGS": None},
            "PA004": {"Cadence_UGS": None},
        },
    )

    plan = make_plan(tmp_path, metadata, ["PA000"])

    reasons = {
        row["participant_id"]: row["excluded_reason"]
        for row in plan["references"]
        if row["speed"] == "UGS"
    }
    assert reasons == {
        "PA000": None,
        "PA001": "reference_inconsistent",
        "PA002": None,
        "PA003": "support_times_missing",
        "PA004": "reference_missing",
    }
    assert plan["seen_participant_ids"] == ["PA000"]


def test_the_split_keeps_every_unseen_person_in_exactly_one_group(tmp_path: Path) -> None:
    people = [f"PA{index:03d}" for index in range(12)]
    metadata = write_metadata(tmp_path / "meta", {who: {} for who in people})

    split = make_plan(tmp_path, metadata, people[:2])["split"]

    # 10 位沒看過的人依 221：148 的比例分成 6 與 4。
    assert (len(split["train"]), len(split["test"])) == (6, 4)
    assert sorted(split["train"] + split["test"]) == people[2:]


def test_flow_images_give_the_cadence_of_people_not_seen_before(tmp_path: Path) -> None:
    metadata = write_metadata(tmp_path / "meta", {"PA000": {}, "PA001": {}, "PA002": {}})
    make_plan(tmp_path, metadata, ["PA000"])
    for who, cadence in (("PA001", 120.0), ("PA002", 104.0)):
        write_walk(tmp_path / "flow" / who / "UGS" / "TVL1" / "WoJ_1", cadence)
        write_walk(tmp_path / "flow" / who / "UGS" / "TVL1" / "WoJ_2", None)
        for clip in ("WoJ_1", "WoJ_2"):
            write_pose(tmp_path / "pose" / who / "UGS" / f"{clip}_AlphaPose.json", cadence)

    result = run_flow(tmp_path, metadata)

    clips = {(row["participant_id"], row["clip"]): row for row in result["clips"]}
    assert clips["PA001", "WoJ_1"]["flow_steps_min"] == pytest.approx(120.0, abs=2.0)
    assert clips["PA002", "WoJ_1"]["flow_steps_min"] == pytest.approx(104.0, abs=2.0)
    assert clips["PA002", "WoJ_1"]["ankle_distance_steps_min"] == pytest.approx(104.0, abs=2.0)
    # 整個人滑過畫面，沒有步伐可量。
    assert clips["PA001", "WoJ_2"]["flow_reason"] == "no_periodicity"
    # 每人每種速度取通過片段的中位數，再和參考值 120 比；沒有片段的快走不列入。
    against = result["against_references"]["primary"]["all"]
    main = against["methods"]["flow"]
    assert (main["n_units"], main["n_measured"], main["n_participants"]) == (2, 2, 2)
    assert main["mae_steps_min"] == pytest.approx(8.0, abs=2.0)
    # 每人都猜另一人的 120，誤差是 0；光流的誤差是 0 與 16，平均多 8。
    assert against["flow_minus"]["constant_guess"]["n_units"] == 2
    assert against["flow_minus"]["constant_guess"]["participant_mean"]["mean"] == pytest.approx(
        main["mae_steps_min"]
    )
    agreement = result["agreement_with_ankle_distance"]["all"]["flow"]
    # 四段中兩段光流拒絕。
    assert (agreement["n_clips"], agreement["n_measured_by_both"]) == (4, 2)
    assert agreement["mean_absolute_difference_steps_min"] < 2.0
    assert result["agreement_with_ankle_distance"]["under_2_s"]["flow"]["n_clips"] == 0


def test_excluded_references_only_appear_in_the_sensitivity_result(tmp_path: Path) -> None:
    metadata = write_metadata(
        tmp_path / "meta", {"PA000": {}, "PA001": {}, "PA002": {"Cadence_UGS": 60.0}}
    )
    make_plan(tmp_path, metadata, ["PA000"])
    for who in ("PA001", "PA002"):
        write_walk(tmp_path / "flow" / who / "UGS" / "TVL1" / "WoJ_1", 120.0)
        write_pose(tmp_path / "pose" / who / "UGS" / "WoJ_1_AlphaPose.json", 120.0)

    against = run_flow(tmp_path, metadata)["against_references"]

    severe = {name: own["all"]["methods"]["flow"]["n_severe"] for name, own in against.items()}
    # 支撐時間推得的步頻是 120，和光流相同，錯的是記錄的 60。
    assert severe == {
        "primary": 0,
        "within_5%": 0,
        "within_15%": 0,
        "every_reference": 1,
        "support_time_cadence": 0,
    }


def test_the_sensitivity_limits_keep_more_or_fewer_references(tmp_path: Path) -> None:
    # 支撐時間推得 120；參考值 112 差 7.1%，106 差 13.2%。
    people = {"PA000": {}, "PA001": {"Cadence_UGS": 112.0}, "PA002": {"Cadence_UGS": 106.0}}
    metadata = write_metadata(tmp_path / "meta", people)
    make_plan(tmp_path, metadata, ["PA000"])
    for who in ("PA001", "PA002"):
        write_walk(tmp_path / "flow" / who / "UGS" / "TVL1" / "WoJ_1", 120.0)

    against = run_flow(tmp_path, metadata)["against_references"]

    kept = {name: own["UGS"]["methods"]["flow"]["n_units"] for name, own in against.items()}
    assert [kept[name] for name in ("within_5%", "primary", "within_15%")] == [0, 1, 2]


def test_the_unseen_people_are_measured_only_once(tmp_path: Path) -> None:
    metadata = write_metadata(tmp_path / "meta", {"PA000": {}, "PA001": {}, "PA002": {}})
    make_plan(tmp_path, metadata, ["PA000"])
    for who in ("PA001", "PA002"):
        write_walk(tmp_path / "flow" / who / "UGS" / "TVL1" / "WoJ_1", 120.0)
    run_flow(tmp_path, metadata)

    # 換一個輸出檔名也不行。
    with pytest.raises(SystemExit):
        run_flow(tmp_path, metadata, name="again")


def test_the_unseen_people_need_committed_code(tmp_path: Path) -> None:
    metadata = write_metadata(tmp_path / "meta", {"PA000": {}, "PA001": {}, "PA002": {}})
    make_plan(tmp_path, metadata, ["PA000"])
    for who in ("PA000", "PA001", "PA002"):
        write_walk(tmp_path / "flow" / who / "UGS" / "TVL1" / "WoJ_1", 120.0)
    (tmp_path / "repo" / "README.md").write_text("changed")

    with pytest.raises(SystemExit):
        run_flow(tmp_path, metadata)
    # 已看過的人用來調整讀法，不受限制。
    assert run_flow(tmp_path, metadata, people="seen")["n_clips"] == 1


def test_people_already_seen_stay_out_of_the_test(tmp_path: Path) -> None:
    metadata = write_metadata(tmp_path / "meta", {"PA000": {}, "PA001": {}, "PA002": {}})
    make_plan(tmp_path, metadata, ["PA000"])
    for who in ("PA000", "PA001"):
        write_walk(tmp_path / "flow" / who / "UGS" / "TVL1" / "WoJ_1", 120.0)

    result = run_flow(tmp_path, metadata)

    assert {row["participant_id"] for row in result["clips"]} == {"PA001"}
    assert result["n_people_without_flow_images"] == {"UGS": 1, "FGS": 2}


def test_frames_without_a_person_keep_their_place_in_time(tmp_path: Path) -> None:
    metadata = write_metadata(tmp_path / "meta", {"PA000": {}, "PA001": {}})
    make_plan(tmp_path, metadata, ["PA000"])
    folder = tmp_path / "flow" / "PA001" / "UGS" / "TVL1" / "WoJ_1"
    write_walk(folder, 120.0)
    # 中間 12 格全黑；如果把剩下的影格擠在一起，時間變短，步頻會偏高。
    for index in range(40, 52):
        cv2.imwrite(str(folder / f"{index:03d}.png"), np.zeros((270, 480, 3), np.uint8))

    clip = run_flow(tmp_path, metadata)["clips"][0]

    assert clip["flow_steps_min"] == pytest.approx(120.0, abs=2.0)
    assert (clip["n_person_frames"], clip["flow_flags"]) == (78, ["person_partly_missing"])


def test_each_person_counts_by_the_median_clip(tmp_path: Path) -> None:
    metadata = write_metadata(tmp_path / "meta", {"PA000": {}, "PA001": {}})
    make_plan(tmp_path, metadata, ["PA000"])
    for clip, cadence in (("WoJ_1", 90.0), ("WoJ_2", 100.0), ("WJ_1", 160.0)):
        write_walk(tmp_path / "flow" / "PA001" / "UGS" / "TVL1" / clip, cadence)

    against = run_flow(tmp_path, metadata)["against_references"]["primary"]["UGS"]["methods"]

    # 三段的中位數是 100，參考值是 120：低 20 步/分；取平均或最大值都不會是 -20。
    assert against["flow"]["median_signed_error_steps_min"] == pytest.approx(-20.0, abs=2.0)


def test_references_changed_after_the_plan_are_refused(tmp_path: Path) -> None:
    metadata = write_metadata(tmp_path / "meta", {"PA000": {}, "PA001": {}})
    make_plan(tmp_path, metadata, ["PA000"])
    write_metadata(tmp_path / "meta", {"PA000": {}, "PA001": {"Cadence_UGS": 118.0}})
    write_walk(tmp_path / "flow" / "PA001" / "UGS" / "TVL1" / "WoJ_1", 120.0)

    with pytest.raises(SystemExit):
        run_flow(tmp_path, metadata)


def test_a_missing_or_broken_flow_image_rejects_the_clip(tmp_path: Path) -> None:
    metadata = write_metadata(tmp_path / "meta", {"PA000": {}, "PA001": {}, "PA002": {}})
    make_plan(tmp_path, metadata, ["PA000"])
    folder = tmp_path / "flow" / "PA001" / "UGS" / "TVL1"
    for clip in ("WoJ_1", "WoJ_2", "WJ_1"):
        write_walk(folder / clip, 120.0)
    (folder / "WoJ_1" / "040.png").unlink()
    (folder / "WoJ_2" / "040.png").write_bytes(b"broken")
    # 只是從 1 開始編號，仍然連續。
    (folder / "WJ_1" / "000.png").unlink()

    reasons = {row["clip"]: row["flow_reason"] for row in run_flow(tmp_path, metadata)["clips"]}

    assert reasons == {
        "WoJ_1": "flow_images_not_consecutive",
        "WoJ_2": "flow_image_unreadable",
        "WJ_1": None,
    }
