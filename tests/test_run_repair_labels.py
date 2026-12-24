"""左右腳修正：以人工對調的骨架，由指令進入點檢查能找回，而且不改壞正確的走路。"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")
pytest.importorskip("av", reason="需要影像套件：uv run --group vision pytest")

import numpy as np  # noqa: E402
from walking_video_fixtures import HEIGHT_PX, WIDTH_PX, write_walking_video  # noqa: E402

from gait_analysis import cli  # noqa: E402
from gait_analysis.video_poses import COCO_KEYPOINTS, VideoPoses, save_video_poses  # noqa: E402

CADENCE, FPS, SECONDS = 100.0, 30.0, 8.0
# 對調的影格區間；每段約 0.4 秒，會多出或少掉假的步伐。
SWAPPED = [(45, 57), (80, 92), (130, 142), (170, 182)]
LONG = [(40, 85), (120, 170)]


def skeleton(time_s: float) -> np.ndarray:
    """和 ``walker_frame`` 相同的走路方式；腳踝在小腿紋理的下緣上方一點。"""

    progress, phase = time_s / SECONDS, 2 * np.pi * CADENCE / 120.0 * time_s
    scale = 0.75 + 0.5 * progress
    centre, ground = WIDTH_PX / 2 + 4 * scale * np.sin(phase), HEIGHT_PX * (0.72 + 0.22 * progress)
    points = np.full((len(COCO_KEYPOINTS), 2), (centre, ground - 285 * scale))
    levels = {"Shoulder": 190, "Hip": 130, "Knee": 65, "Ankle": 12}
    for index, name in enumerate(COCO_KEYPOINTS):
        if name[1:] in levels:
            side, offset = (-1, 0.0) if name[0] == "L" else (1, np.pi)
            lift = 16 * scale * max(0.0, np.sin(phase + offset))
            moving = lift if name[1:] in ("Knee", "Ankle") else 0.0
            points[index] = (centre + side * 17 * scale, ground - levels[name[1:]] * scale - moving)
    return points


def repair(
    tmp_path: Path,
    swapped: dict[str, list[tuple[int, int]]],
    *,
    collapsed: Sequence[tuple[int, int]] = (),
    broken_video: str | None = None,
) -> dict:
    """每位參與者一趟相同的走路；``swapped`` 是人工對調左右腳踝的影格區間。"""

    (tmp_path / "videos").mkdir()
    (tmp_path / "poses" / "rtmpose").mkdir(parents=True)
    times = np.arange(int(SECONDS * FPS)) / FPS
    ankles = [COCO_KEYPOINTS.index("LAnkle"), COCO_KEYPOINTS.index("RAnkle")]
    clips = []
    for person, blocks in swapped.items():
        video = f"{person}-top"
        write_walking_video(tmp_path / "videos" / f"{video}.mp4", CADENCE, duration_s=SECONDS)
        points = np.array([skeleton(t) for t in times])
        for start, stop in blocks:
            points[start:stop, ankles] = points[start:stop, ankles[::-1]]
        for start, stop in collapsed:
            points[start:stop, ankles[1]] = points[start:stop, ankles[0]]
        if video == broken_video:
            (tmp_path / "videos" / f"{video}.mp4").write_bytes(b"not a video")
        save_video_poses(
            tmp_path / "poses" / "rtmpose" / f"{video}.npz",
            VideoPoses(
                model="RTMPose",
                keypoint_names=COCO_KEYPOINTS,
                frame_time_s=times,
                frame_width_px=WIDTH_PX,
                frame_height_px=HEIGHT_PX,
                source_height_px=HEIGHT_PX,
                person_frame=np.arange(times.size),
                keypoints_px=points,
                confidence=np.full(points.shape[:2], 0.9),
            ),
        )
        clips.append(
            {
                "clip_key": f"{person}|top|front|1",
                "video": video,
                "in_report_analysis": True,
                "aligned": True,
                "start_s": 0.0,
                "end_s": float(times[-1]),
                "clock": {"video_s": [0.0, 1.0], "real_s": [0.0, 1.0]},
            }
        )
    alignment, references = tmp_path / "alignment.json", tmp_path / "references.json"
    alignment.write_text(json.dumps({"run_id": "one", "clips": clips}))
    references.write_text(
        json.dumps(
            {
                "predictions": [
                    {"clip_key": clip["clip_key"], "reference_cadence_steps_min": CADENCE}
                    for clip in clips
                ]
            }
        )
    )
    out = tmp_path / "repair.json"
    argv = ["repair-labels", "--alignment", str(alignment), "--references", str(references)]
    argv += ["--videos-dir", str(tmp_path / "videos"), "--out", str(out)]
    assert cli.main([*argv, "--poses-dir", str(tmp_path / "poses" / "rtmpose")]) == 0
    assert out.with_suffix(".manifest.json").is_file()
    return json.loads(out.read_text(encoding="utf-8"))["models"]["RTMPose"]


def test_swapped_feet_are_found_and_the_cadence_comes_back(tmp_path: Path) -> None:
    result = repair(tmp_path, {"OAW01": SWAPPED, "OAW02": SWAPPED[:2]})

    rows = {row["clip_key"]: row for row in result["clips"]}
    first = rows["OAW01|top|front|1"]
    assert first["original_steps_min"] > CADENCE + 20.0
    assert first["flow_steps_min"] == pytest.approx(CADENCE, abs=2.0)
    # 人工對調 48 格與 24 格；邊界各容許差一格。
    assert first["flow_n_frames_swapped"] == pytest.approx(48, abs=8)
    assert rows["OAW02|top|front|1"]["flow_n_frames_swapped"] == pytest.approx(24, abs=4)
    assert result["flow"]["errors"]["mae_steps_min"] < 2.0
    assert result["flow"]["loss_change"]["mean"] < 0.0
    assert (result["flow"]["n_rescued"], result["flow"]["n_broken"]) == (1, 0)


def test_long_swaps_are_found_too(tmp_path: Path) -> None:
    result = repair(tmp_path, {"OAW01": LONG, "OAW02": []})

    row = result["clips"][0]
    # 對調 45 與 50 格。
    assert row["flow_n_frames_swapped"] == pytest.approx(95, abs=4)
    assert row["flow_steps_min"] == pytest.approx(CADENCE, abs=2.0)


def test_both_ankles_on_one_leg_do_not_change_the_labels(tmp_path: Path) -> None:
    """模型把兩隻腳踝都放在同一條腿上時，沒有證據說標記換了邊。"""

    result = repair(tmp_path, {"OAW01": [], "OAW02": []}, collapsed=[(60, 66), (150, 156)])

    assert [row["flow_n_frames_swapped"] for row in result["clips"]] == [0, 0]


def test_unusable_video_keeps_the_original_result_and_the_reason(tmp_path: Path) -> None:
    result = repair(tmp_path, {"OAW01": [], "OAW02": []}, broken_video="OAW02-top")

    assert result["not_repaired"] == {"unreadable_video": 1}
    assert result["clips"][1]["flow_steps_min"] == result["clips"][1]["original_steps_min"]


def test_correct_labels_stay_as_they_are(tmp_path: Path) -> None:
    result = repair(tmp_path, {"OAW01": [], "OAW02": []})

    for row in result["clips"]:
        assert row["flow_n_frames_swapped"] == 0
        assert row["original_steps_min"] == pytest.approx(CADENCE, abs=2.0)
        assert row["flow_steps_min"] == row["original_steps_min"]
    assert result["flow"]["n_broken"] == 0
    assert result["flow"]["loss_change"]["mean"] == 0.0
    # 240 格有 239 對相鄰影格，兩趟共 478 對；沒有誤判，換邊時大多找得到。
    rates = result["flow"]["accurate_walks"]
    assert (rates["n_walks"], rates["n_frame_pairs"], rates["switched_frac"]) == (2, 478, 0.0)
    assert rates["detectable_frac"] > 0.95
