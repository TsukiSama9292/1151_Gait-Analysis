"""從影片姿態檔到步頻：由指令進入點檢查選人、缺值、左右腳與足跟。"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from gait_analysis import cli
from gait_analysis.events import EventConfig
from gait_analysis.pose_cadence import PoseCadenceConfig
from gait_analysis.preprocessing import PreprocessConfig
from gait_analysis.video_poses import (
    COCO_KEYPOINTS,
    HALPE26_KEYPOINTS,
    VideoPoses,
    save_video_poses,
)

FPS = 25.0
CLIP_S = (2.0, 12.0)


def person(
    time_s: float, cadence_steps_min: float, *, names: tuple[str, ...] = COCO_KEYPOINTS
) -> np.ndarray:
    """走近鏡頭的人；左右腳相差半個跨步。"""

    height = 160.0 + 20.0 * time_s
    x, hip_y = 270.0, 380.0 + 15.0 * time_s
    phase = 2 * np.pi * cadence_steps_min / 120.0 * time_s
    points = np.full((len(names), 2), (x, hip_y - 0.7 * height))
    levels = {"Shoulder": -0.5, "Hip": 0.0, "Knee": 0.25, "Ankle": 0.5, "Heel": 0.53}
    for joint, level in levels.items():
        for side, sign in (("L", -1.0), ("R", 1.0)):
            if f"{side}{joint}" in names:
                lift = 0.05 * height * np.sin(phase + (0.0 if side == "L" else np.pi))
                moves = joint in ("Knee", "Ankle", "Heel")
                points[names.index(f"{side}{joint}")] = (
                    x + sign * 0.1 * height,
                    hip_y + level * height - (lift if moves else 0.0),
                )
    return points


def standing(time_s: float) -> np.ndarray:
    """站著的工作人員，腳以另一種節奏輕輕晃動。"""

    points = person(0.0, 100.0) + (-190.0, -120.0)
    points[COCO_KEYPOINTS.index("LAnkle"), 1] += 4.0 * np.sin(2 * np.pi * 1.3 * time_s)
    return points


def measure(
    tmp_path: Path,
    people_at: Callable[[float], list[np.ndarray]],
    *,
    names: tuple[str, ...] = COCO_KEYPOINTS,
    confidence: float = 0.9,
    clock: tuple[list[float], list[float]] = ([0.0, 1.0], [0.0, 1.0]),
) -> list[dict]:
    """``people_at`` 用影片時間；回傳對上的那趟走路的結果。"""

    times = np.arange(int(14 * FPS)) / FPS
    found = [(index, p) for index, t in enumerate(times) for p in people_at(t)]
    (tmp_path / "poses").mkdir()
    save_video_poses(
        tmp_path / "poses" / "OAW01-top.npz",
        VideoPoses(
            model="RTMPose",
            keypoint_names=names,
            frame_time_s=times,
            frame_width_px=540,
            frame_height_px=960,
            source_height_px=1920,
            person_frame=np.array([index for index, _ in found], dtype=int),
            keypoints_px=np.array([p for _, p in found]).reshape(-1, len(names), 2),
            confidence=np.full((len(found), len(names)), confidence),
        ),
    )
    clip = {
        "clip_key": "OAW01|top|front|1",
        "video": "OAW01-top",
        "view": "frontal",
        "in_report_analysis": True,
        "aligned": True,
        "start_s": CLIP_S[0],
        "end_s": CLIP_S[1],
        "clock": {"video_s": clock[0], "real_s": clock[1]},
    }
    skipped = {**clip, "clip_key": "OAW01|top|front|2", "aligned": False, "start_s": None}
    alignment = tmp_path / "alignment.json"
    alignment.write_text(json.dumps({"run_id": "one", "clips": [clip, skipped]}))
    out = tmp_path / "cadence.json"
    argv = ["pose-cadence", "--poses-dir", str(tmp_path / "poses")]
    assert cli.main([*argv, "--alignment", str(alignment), "--out", str(out)]) == 0
    assert out.with_suffix(".manifest.json").is_file()
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["frame_height_px"] == 960
    rows = result["clips"]
    assert [row["reason"] for row in rows if row["clip_key"] == skipped["clip_key"]] == [
        "clip_not_aligned_to_video"
    ]
    return [row for row in rows if row["clip_key"] == clip["clip_key"]]


@pytest.mark.parametrize("cadence", [80.0, 110.0])
def test_cadence_of_the_walker_not_the_bystander(tmp_path: Path, cadence: float) -> None:
    rows = measure(tmp_path, lambda t: [standing(t), person(t, cadence)])

    assert len(rows) == 1
    assert rows[0]["reason"] is None
    assert rows[0]["signal"] == "ankle"
    assert rows[0]["cadence_steps_min"] == pytest.approx(cadence, abs=1.5)
    assert rows[0]["flags"] == []


def test_order_of_people_in_a_frame_does_not_matter(tmp_path: Path) -> None:
    def people(t: float) -> list[np.ndarray]:
        pair = [standing(t), person(t, 96.0)]
        return pair if round(t * FPS) % 2 else pair[::-1]

    assert measure(tmp_path, people)[0]["cadence_steps_min"] == pytest.approx(96.0, abs=1.5)


def test_missing_walker_frames_stay_missing_and_are_flagged(tmp_path: Path) -> None:
    def people(t: float) -> list[np.ndarray]:
        hidden = 6.0 <= t < 6.3
        return [standing(t)] if hidden else [standing(t), person(t, 100.0)]

    row = measure(tmp_path, people)[0]

    assert row["flags"] == ["walker_partly_missing"]
    assert row["cadence_steps_min"] == pytest.approx(100.0, abs=2.0)
    # 251 格中少了 8 格（0.3 秒 × 25 格）。
    missing = row["diagnostics"]["features"]["left_nan_source_frac"]
    assert missing == pytest.approx(8 / 251, abs=0.002)


def test_walker_seen_too_rarely_is_rejected_with_a_reason(tmp_path: Path) -> None:
    row = measure(tmp_path, lambda t: [person(t, 100.0)] if t < 6.0 else [])[0]

    assert row["rejected_stage"] == "track"
    assert row["reason"] == "nobody_present_long_enough"
    assert row["cadence_steps_min"] is None


def test_two_people_walking_is_flagged_as_ambiguous(tmp_path: Path) -> None:
    row = measure(tmp_path, lambda t: [person(t, 100.0), person(t, 90.0) + (-200.0, 0.0)])[0]

    assert "ambiguous_walker" in row["flags"]


def test_left_and_right_feet_keep_their_own_side(tmp_path: Path) -> None:
    def left_foot_only(t: float) -> list[np.ndarray]:
        points = person(t, 100.0)
        points[COCO_KEYPOINTS.index("RAnkle")] = np.nan if t < 11.0 else (300.0, 500.0)
        return [points]

    row = measure(tmp_path, left_foot_only)[0]
    features = row["diagnostics"]["features"]

    assert features["left_nan_source_frac"] == 0.0
    assert features["right_nan_source_frac"] > 0.8


def test_foot_joints_are_listed_separately_after_the_ankle(tmp_path: Path) -> None:
    def walker(t: float) -> list[np.ndarray]:
        # 足跟、腳趾各用不同步頻，才看得出有沒有取錯關節點。
        points = person(t, 104.0, names=HALPE26_KEYPOINTS)
        for joint, cadence in (("Heel", 80.0), ("BigToe", 120.0)):
            other = person(t, cadence, names=HALPE26_KEYPOINTS)
            for side in "LR":
                target = HALPE26_KEYPOINTS.index(f"{side}{joint}")
                points[target] = other[HALPE26_KEYPOINTS.index(f"{side}Ankle")]
        return [points]

    rows = measure(tmp_path, walker, names=HALPE26_KEYPOINTS)

    assert [row["signal"] for row in rows] == ["ankle", "heel", "toe"]
    cadences = [row["cadence_steps_min"] for row in rows]
    assert cadences == pytest.approx([104.0, 80.0, 120.0], abs=2.0)


def test_cadence_uses_real_seconds_not_the_video_clock(tmp_path: Path) -> None:
    # 影片播 10 秒，真實是 12 秒：影片上看似 108，實際是 90。
    row = measure(tmp_path, lambda t: [person(t, 108.0)], clock=([0, 1], [0, 1.2]))[0]

    assert row["cadence_steps_min"] == pytest.approx(90.0, abs=1.5)
    assert row["diagnostics"]["features"]["duration_s"] == pytest.approx(12.0, abs=0.06)


def test_cadence_follows_a_clock_that_changes_midway(tmp_path: Path) -> None:
    # 前 7 秒影片時間和真實相同；之後影片 1 秒是真實 1.25 秒。人始終走 100 步/分。
    clock = ([0.0, 7.0, 14.0], [0.0, 7.0, 15.75])

    def people(t: float) -> list[np.ndarray]:
        real = t if t < 7.0 else 7.0 + 1.25 * (t - 7.0)
        return [person(real, 100.0)]

    row = measure(tmp_path, people, clock=clock)[0]

    assert row["cadence_steps_min"] == pytest.approx(100.0, abs=1.5)
    assert row["diagnostics"]["features"]["duration_s"] == pytest.approx(11.25, abs=0.06)


def test_low_confidence_joints_are_flagged(tmp_path: Path) -> None:
    row = measure(tmp_path, lambda t: [person(t, 100.0)], confidence=0.1)[0]

    assert row["cadence_steps_min"] == pytest.approx(100.0, abs=1.5)
    assert row["flags"] == ["low_confidence_joints"]


def test_walker_lost_for_over_a_second_is_still_one_person(tmp_path: Path) -> None:
    def people(t: float) -> list[np.ndarray]:
        return [standing(t)] if 6.0 <= t < 7.2 else [standing(t), person(t, 100.0)]

    row = measure(tmp_path, people)[0]

    features = row["diagnostics"]["features"]
    assert features["left_nan_source_frac"] == pytest.approx(30 / 251, abs=0.005)
    assert row["flags"] == ["walker_partly_missing"]


def test_someone_crossing_briefly_is_not_the_walker(tmp_path: Path) -> None:
    def people(t: float) -> list[np.ndarray]:
        passer_by = [standing(t) + (150.0 * (t - 5.0), -60.0)] if 5.0 <= t < 7.0 else []
        return [*passer_by, person(t, 100.0)]

    row = measure(tmp_path, people)[0]

    assert row["cadence_steps_min"] == pytest.approx(100.0, abs=1.5)
    assert "ambiguous_walker" not in row["flags"]


def test_someone_passing_close_is_flagged(tmp_path: Path) -> None:
    def people(t: float) -> list[np.ndarray]:
        beside = person(6.0, 100.0) + (60.0, 0.0)
        return [person(t, 100.0), beside] if 5.0 <= t < 7.0 else [person(t, 100.0)]

    assert "another_person_close" in measure(tmp_path, people)[0]["flags"]


def test_standing_people_are_never_measured(tmp_path: Path) -> None:
    row = measure(tmp_path, lambda t: [standing(t)])[0]

    assert row["reason"] == "nobody_walking"
    assert row["cadence_steps_min"] is None


def test_algorithm_settings_are_the_ones_in_the_report() -> None:
    config = PoseCadenceConfig()

    assert config.preprocess == PreprocessConfig(
        target_hz=30.0,
        band_low_hz=0.5,
        band_high_hz=4.0,
        filter_order=2,
        low_confidence_threshold=0.30,
        min_source_hz=10.0,
    )
    assert config.events == EventConfig(
        peak_min_separation_s=0.5,
        peak_prominence_sd=0.30,
        min_events_per_side=3,
        min_stride_intervals=4,
        stride_min_s=0.5,
        stride_max_s=2.5,
        acf_min_lag_s=0.4,
        acf_max_lag_s=2.0,
        acf_min_peak=0.20,
    )
