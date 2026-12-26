"""模型比較：由指令進入點檢查區間換算、誤差、拒絕與共同片段。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from gait_analysis import cli

LEGACY = ("Alphapose", "Detectron", "OpenPose")
# 每趟的參考步頻；兩位參與者，各有正面與背面。
REFERENCES = {
    "OAW01|top|front|1": 100.0,
    "OAW01|top|back|1": 100.0,
    "OAW02|top|front|1": 90.0,
    "OAW02|top|back|1": 90.0,
}
# 影片標示速率和真實時間差一成；骨架時間比影片晚 3 秒開始。
REAL_S_PER_VIDEO_S = 1.1
OFFSET_S = 3.0


def write_skeleton(directory: Path, key: str, model: str, cadence: float) -> None:
    """真實時間第 0 到 20 秒：對上的 5 到 15 秒用 ``cadence``，其餘用 150 步/分。"""

    participant, camera, direction, trial = key.split("|")
    path = directory / f"{participant}-{model}-{camera}-{direction}-{trial}.csv"
    times = np.arange(0.0, 20.0, 1 / 30)
    rate = np.where((times >= 5.0) & (times <= 15.0), cadence, 150.0)
    phase = np.cumsum(2 * np.pi * rate / 120.0 / 30)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["time", *(f"{side}Ankle_{c}" for side in "LR" for c in ("x", "y", "conf"))]
        )
        for t, p in zip(times, phase, strict=True):
            left, right = 500 + 20 * np.sin(p), 500 - 20 * np.sin(p)
            writer.writerow([t, 200, left, 0.9, 240, right, 0.9])


def compare(
    tmp_path: Path,
    *,
    legacy: dict,
    new: dict,
    unplaced: tuple = (),
    flagged: tuple = (),
    alignment_run_id: str = "one",
    git_dirty: bool = False,
) -> dict:
    """``legacy``、``new``：(模型, 走路) 或模型對應的步頻；None 表示拒絕。"""

    csv_dir = tmp_path / "csv"
    csv_dir.mkdir()
    clips = []
    for key, reference in REFERENCES.items():
        for model in LEGACY:
            write_skeleton(csv_dir, key, model, legacy.get((model, key), reference))
        placed = {
            model: {
                "offset_s": OFFSET_S,
                "reason": "no_matching_position" if (model, key) in unplaced else None,
            }
            for model in LEGACY
        }
        clips.append(
            {
                "clip_key": key,
                "aligned": True,
                "start_s": (5.0 + OFFSET_S) / REAL_S_PER_VIDEO_S,
                "end_s": (15.0 + OFFSET_S) / REAL_S_PER_VIDEO_S,
                "clock": {"video_s": [0.0, 1.0], "real_s": [0.0, REAL_S_PER_VIDEO_S]},
                "models": placed,
            }
        )
    rows = [
        {
            "model": "RTMPose",
            "clip_key": key,
            "signal": signal,
            "cadence_steps_min": new.get((signal, key), reference),
            "flags": ["ambiguous_walker"] if (signal, key) in flagged else [],
            "reason": "no_periodicity" if new.get((signal, key), reference) is None else None,
        }
        for signal in ("ankle", "heel")
        for key, reference in REFERENCES.items()
    ]
    files = {
        "alignment": {"run_id": "one", "clips": clips},
        "cadence": {
            "alignment_run_id": alignment_run_id,
            "git_dirty": git_dirty,
            "clips": rows,
        },
        "references": {
            "predictions": [
                {"clip_key": key, "reference_cadence_steps_min": value}
                for key, value in REFERENCES.items()
            ]
        },
    }
    argv = ["compare-models", "--pose-csv-dir", str(csv_dir), "--out", str(tmp_path / "out.json")]
    for name, payload in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(payload))
        argv += [f"--{name}", str(tmp_path / f"{name}.json")]
    assert cli.main(argv) == 0
    assert (tmp_path / "out.manifest.json").is_file()
    return json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))


def test_released_skeletons_are_measured_on_the_shared_span(tmp_path: Path) -> None:
    result = compare(tmp_path, legacy={}, new={})

    # 區間外是 150 步/分；區間或時間換算一旦錯了，誤差會很大。
    for model in LEGACY:
        assert result["all_clips"][model]["mae_steps_min"] < 1.5
        assert result["all_clips"][model]["n_severe"] == 0
    assert result["n_common_clips"] == 4


def test_errors_are_counted_by_clip_by_person_and_by_direction(tmp_path: Path) -> None:
    result = compare(
        tmp_path,
        legacy={},
        new={
            ("ankle", "OAW01|top|front|1"): 130.0,
            ("ankle", "OAW01|top|back|1"): 120.0,
            ("ankle", "OAW02|top|front|1"): 114.0,
            ("ankle", "OAW02|top|back|1"): None,
        },
    )

    # 誤差 30、20、24：剛好 20 不算嚴重；每人平均是 (25 + 24) / 2。
    row = result["all_clips"]["RTMPose"]
    assert (row["n_clips"], row["n_measured"], row["n_severe"]) == (4, 3, 2)
    assert row["n_severe_or_rejected"] == 3
    assert row["mae_steps_min"] == pytest.approx(74 / 3)
    assert row["participant_mae_steps_min"] == pytest.approx(24.5)
    assert row["median_signed_error_steps_min"] == pytest.approx(24.0)
    assert row["rejected"] == {"no_periodicity": 1}
    assert result["n_common_clips"] == 3
    groups = result["common_clips_by_group"]
    assert groups["front"]["RTMPose"]["mae_steps_min"] == pytest.approx(27.0)
    assert groups["back"]["RTMPose"]["n_clips"] == 1
    assert result["all_clips_by_group"]["back"]["RTMPose"]["n_severe_or_rejected"] == 1
    assert groups["bottom"]["RTMPose"]["mae_steps_min"] is None


def test_skeleton_that_was_not_placed_is_excluded_with_its_reason(tmp_path: Path) -> None:
    result = compare(tmp_path, legacy={}, new={}, unplaced=(("OpenPose", "OAW01|top|front|1"),))

    assert result["all_clips"]["OpenPose"]["rejected"] == {"no_matching_position": 1}
    assert result["all_clips"]["Detectron"]["n_measured"] == 4
    assert result["n_common_clips"] == 3


def test_foot_joints_and_constant_guess_are_kept_apart(tmp_path: Path) -> None:
    result = compare(tmp_path, legacy={}, new={("heel", "OAW01|top|front|1"): 104.0})

    assert "RTMPose heel" not in result["all_clips"]
    assert result["foot_joints"]["RTMPose heel"]["mae_steps_min"] == pytest.approx(1.0)
    # 猜另一位參與者的步頻：每趟都差 10。
    guess = result["constant_guess"]["common_clips"]["constant guess"]
    assert guess["mae_steps_min"] == pytest.approx(10.0)


def test_results_from_another_alignment_are_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        compare(tmp_path, legacy={}, new={}, alignment_run_id="two")


def test_results_of_uncommitted_code_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        compare(tmp_path, legacy={}, new={}, git_dirty=True)
    assert "尚未提交" in capsys.readouterr().err


def test_warnings_stay_visible_in_the_comparison(tmp_path: Path) -> None:
    key = "OAW01|top|front|1"
    result = compare(tmp_path, legacy={}, new={}, flagged=(("ankle", key),))

    assert result["all_clips"]["RTMPose"]["flags"] == {"ambiguous_walker": 1}
    row = next(r for r in result["clips"] if (r["model"], r["clip_key"]) == ("RTMPose", key))
    assert row["flags"] == ["ambiguous_walker"]
