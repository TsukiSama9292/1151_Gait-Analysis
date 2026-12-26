"""縮小影格有沒有改變步頻：由指令進入點檢查彙總與拒絕條件。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gait_analysis import cli


def cadence_file(path: Path, height_px: int, cadences: dict[str, float | None], **changes) -> Path:
    clips = [
        {"clip_key": key, "signal": "ankle", "in_report_analysis": True, "cadence_steps_min": value}
        for key, value in cadences.items()
    ]
    # 不是主要訊號、或不在期末報告的走路，都不能算進來。
    clips.append({**clips[0], "signal": "heel", "cadence_steps_min": 10.0})
    clips.append({**clips[0], "clip_key": "OAW09|top|back|1", "in_report_analysis": False})
    payload = {
        "run_id": path.stem,
        "git_dirty": False,
        "pose_model": "RTMPose",
        "alignment_run_id": "same",
        "primary_signal": "ankle",
        "frame_height_px": height_px,
        "clips": clips,
    }
    path.write_text(json.dumps({**payload, **changes}), encoding="utf-8")
    return path


def compare(tmp_path: Path, small: Path, original: Path) -> dict:
    out = tmp_path / "frame_size_check.json"
    argv = ["compare-frame-sizes", "--small", str(small), "--original", str(original)]
    assert cli.main([*argv, "--out", str(out)]) == 0
    assert out.with_suffix(".manifest.json").is_file()
    return json.loads(out.read_text(encoding="utf-8"))


SMALL = {
    "OAW01|top|front|1": 100.0,
    "OAW01|top|front|2": 104.0,
    "OAW02|top|front|1": 90.0,
    "OAW02|top|back|1": None,
    "OAW03|top|back|1": 95.0,
}


def test_differences_are_averaged_by_person_and_lost_walks_are_counted(tmp_path: Path) -> None:
    original = {**SMALL, "OAW01|top|front|1": 102.0, "OAW02|top|front|1": 102.0}
    original |= {"OAW02|top|back|1": 88.0, "OAW03|top|back|1": None}

    result = compare(
        tmp_path,
        cadence_file(tmp_path / "small.json", 960, SMALL),
        cadence_file(tmp_path / "original.json", 1920, original),
    )

    assert result["frame_height_px"] == {"small": 960, "original": 1920}
    agreement = result["small_minus_original"]
    assert agreement["n_clips"] == 5
    assert agreement["n_measured_by_both"] == 3
    # 第一人差 2 與 0，平均 1；第二人差 12；兩人平均 6.5。
    assert agreement["participant_mean_absolute_difference"]["mean"] == pytest.approx(6.5)
    assert agreement["n_differ_over_10_steps_min"] == 1
    assert result["n_measured_only_at"] == {"small": 1, "original": 1}
    assert "OAW" not in json.dumps(result)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"pose_model": "ViTPose"}, "姿態模型"),
        ({"alignment_run_id": "other"}, "對時結果"),
        ({"frame_height_px": 960}, "影格高度"),
        ({"clips": []}, "走路"),
    ],
)
def test_runs_that_differ_in_more_than_frame_size_are_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changes: dict, message: str
) -> None:
    small = cadence_file(tmp_path / "small.json", 960, SMALL)
    original = cadence_file(tmp_path / "original.json", 1920, SMALL, **changes)

    argv = ["compare-frame-sizes", "--small", str(small), "--original", str(original)]
    with pytest.raises(SystemExit):
        cli.main([*argv, "--out", str(tmp_path / "out.json")])
    assert message in capsys.readouterr().err
