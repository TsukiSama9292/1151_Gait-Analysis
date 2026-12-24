"""對時：從已知起點剪出片段，檢查能不能找回來。"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from gait_analysis import cli
from gait_analysis.video_poses import COCO_KEYPOINTS, VideoPoses, save_video_poses

# 影片檔標示的速率、實際的錄影速率（每趟可能不同）、資料集骨架的速率。
LABEL_HZ = 28.0
FPS = 30.0
VIDEO_S = 40.0


def skeleton(time_s: float, *, cadence_hz: float = 0.9) -> np.ndarray:
    """走近鏡頭的人：身高慢慢變大，左右腳輪流抬起。"""

    height = 200.0 + 6.0 * time_s
    x, hip_y = 270.0 + 25.0 * np.sin(0.21 * time_s), 420.0 + 5.0 * time_s
    swing = 0.12 * height * np.sin(2 * np.pi * cadence_hz * time_s)
    points = np.zeros((17, 2))
    points[:5] = (x, hip_y - 0.75 * height)
    for left, y in ((5, -0.5), (7, -0.3), (9, -0.1), (11, 0.0), (13, 0.25), (15, 0.5)):
        points[left] = (x - 0.1 * height, hip_y + y * height)
        points[left + 1] = (x + 0.1 * height, hip_y + y * height)
    points[[13, 15], 1] -= max(0.0, swing)
    points[[14, 16], 1] -= max(0.0, -swing)
    return points


BYSTANDER = skeleton(0.0) + (-180.0, -150.0)


def video_walker(time_s: float) -> np.ndarray:
    """影片中的兩趟走路：0–20 秒一趟；20 秒後沿同一條路線再走一次，步頻不同。"""

    return skeleton(time_s) if time_s < 20.0 else skeleton(time_s - 20.0, cadence_hz=0.75)


def capture_times(capture_hz: float = 30.0, slow_s: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """每格真正的錄影時間（秒）。"""

    times = [0.0]
    while times[-1] < VIDEO_S:
        slow = slow_s[0] <= times[-1] < slow_s[1]
        times.append(times[-1] + 1 / (24.25 if slow else capture_hz))
    return np.array(times[:-1])


def real_seconds(clip: dict, video_s: float) -> float:
    """依輸出的對照點換算；測試自己的內插，不用程式的換算函式。"""

    x, y = clip["clock"]["video_s"], clip["clock"]["real_s"]
    part = max(0, min(len(x) - 2, sum(video_s >= knot for knot in x) - 1))
    return y[part] + (video_s - x[part]) * (y[part + 1] - y[part]) / (x[part + 1] - x[part])


def write_video_poses(
    directory: Path,
    *,
    hidden_s: tuple[float, float] = (0.0, 0.0),
    capture_hz: float = 30.0,
    slow_s: tuple[float, float] = (0.0, 0.0),
) -> Path:
    """走路的人，加上一位一直站著的旁人；``hidden_s`` 期間找不到走路的人。

    影格依 ``capture_hz`` 錄下（``slow_s`` 期間改為 24.25），檔案卻標示成 ``LABEL_HZ``，
    和資料集的影片一樣。
    """

    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(4)
    times = capture_times(capture_hz, slow_s)
    people, owner = [], []
    for index, t in enumerate(times):
        found = [BYSTANDER]
        if not hidden_s[0] <= t < hidden_s[1]:
            found.append(video_walker(t) + rng.normal(0, 1.5, (17, 2)))
        people += found
        owner += [index] * len(found)
    path = directory / "OAW01-top.npz"
    save_video_poses(
        path,
        VideoPoses(
            model="RTMPose",
            keypoint_names=COCO_KEYPOINTS,
            frame_time_s=np.arange(times.size) / LABEL_HZ,
            frame_width_px=540,
            frame_height_px=960,
            source_height_px=1920,
            person_frame=np.array(owner),
            keypoints_px=np.array(people),
            confidence=np.ones((len(people), 17)),
        ),
    )
    return path


def write_clip(
    directory: Path,
    model: str,
    walk,
    *,
    trial: int = 1,
    duration_s: float = 9.5,
    clock: float = 1.0,
    joints: tuple[str, ...] = COCO_KEYPOINTS,
) -> None:
    """``walk(t)`` 給出片段第 t 秒的骨架；``clock`` 是片段時鐘的快慢。"""

    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(9)
    columns = [COCO_KEYPOINTS.index(name) for name in joints]
    with (directory / f"OAW01-{model}-top-front-{trial}.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", *(f"{j}_{c}" for j in joints for c in ("x", "y", "conf"))])
        for t in np.arange(0.0, duration_s, 1 / FPS):
            # 資料集的座標是原始尺寸，影片姿態檔則已縮小一半。
            points = 2.0 * (walk(t) + rng.normal(0, 1.5, (17, 2)))
            row = np.column_stack((points, np.ones(17)))[columns]
            writer.writerow([0.5 + t * clock, *row.ravel()])


def from_video(start_s: float):
    return lambda t: video_walker(start_s + t)


def align_all(tmp_path: Path, *extra: str) -> dict:
    out = tmp_path / "alignment.json"
    argv = ["align-clips", "--poses-dir", str(tmp_path / "poses")]
    argv += ["--pose-csv-dir", str(tmp_path / "csv"), "--out", str(out), *extra]
    assert cli.main(argv) == 0
    assert out.with_suffix(".manifest.json").is_file()
    return json.loads(out.read_text(encoding="utf-8"))


def align(tmp_path: Path) -> dict:
    return align_all(tmp_path)["clips"][0]


def test_known_start_is_found_beside_a_standing_person(tmp_path: Path) -> None:
    write_video_poses(tmp_path / "poses")
    write_clip(tmp_path / "csv", "OpenPose", from_video(7.0))

    clip = align(tmp_path)

    assert clip["aligned"] is True
    assert clip["clip_key"] == "OAW01|top|front|1"
    assert clip["start_s"] * LABEL_HZ / FPS == pytest.approx(7.0, abs=1.5 / FPS)
    assert clip["end_s"] * LABEL_HZ / FPS == pytest.approx(16.5, abs=2.5 / FPS)
    assert clip["models"]["OpenPose"]["clock_error_frac"] < 0.02


@pytest.mark.parametrize("capture_hz", [24.25, 30.0])
def test_real_seconds_are_recovered_from_a_mislabelled_video(
    tmp_path: Path, capture_hz: float
) -> None:
    write_video_poses(tmp_path / "poses", capture_hz=capture_hz)
    write_clip(tmp_path / "csv", "OpenPose", from_video(7.0))

    clip = align(tmp_path)

    assert clip["aligned"] is True
    assert clip["flags"] == []
    (x0, x1), (y0, y1) = clip["clock"]["video_s"], clip["clock"]["real_s"]
    assert (y1 - y0) / (x1 - x0) == pytest.approx(LABEL_HZ / capture_hz)
    # 影片檔中的起點：第 7 秒錄下的那一格，除以標示的速率。
    assert clip["start_s"] == pytest.approx(7.0 * capture_hz / LABEL_HZ, abs=1.5 / FPS)


def test_person_who_does_not_move_cannot_reveal_the_capture_rate(tmp_path: Path) -> None:
    write_video_poses(tmp_path / "poses")
    write_clip(tmp_path / "csv", "OpenPose", lambda t: BYSTANDER)

    clip = align(tmp_path)

    assert clip["aligned"] is False
    assert clip["clock"] is None


@pytest.mark.parametrize("slow_s", [(0.0, 9.5), (13.0, 40.0)])
def test_capture_rate_that_changes_during_the_walk_is_followed(
    tmp_path: Path, slow_s: tuple[float, float]
) -> None:
    # 片段是第 7 到 16.5 秒；錄影速率在走路途中改變一次。
    write_video_poses(tmp_path / "poses", slow_s=slow_s)
    write_clip(tmp_path / "csv", "OpenPose", from_video(7.0))
    captured = capture_times(slow_s=slow_s)

    clip = align(tmp_path)

    assert clip["aligned"] is True
    assert clip["flags"] == ["capture_rate_changed"]
    first, last = (round(clip[name] * LABEL_HZ) for name in ("start_s", "end_s"))
    assert captured[first] == pytest.approx(7.0, abs=0.1)
    # 走路途中每一格經過的真實時間都要對，不只頭尾。
    errors = [
        (real_seconds(clip, index / LABEL_HZ) - real_seconds(clip, first / LABEL_HZ))
        - (captured[index] - captured[first])
        for index in range(first, last + 1)
    ]
    assert max(map(abs, errors)) < 0.1


@pytest.mark.parametrize(("duration_s", "slow_until_s"), [(18.0, 17.0), (20.0, 16.5)])
def test_long_walk_whose_rate_changes_midway_is_followed(
    tmp_path: Path, duration_s: float, slow_until_s: float
) -> None:
    # 走路愈長，固定速率找到的起點偏得愈多，搜尋範圍要跟著放大。
    slow_s = (0.0, slow_until_s)
    write_video_poses(tmp_path / "poses", slow_s=slow_s)
    write_clip(tmp_path / "csv", "OpenPose", from_video(10.0), duration_s=duration_s)
    captured = capture_times(slow_s=slow_s)

    clip = align(tmp_path)

    assert clip["aligned"] is True
    assert captured[round(clip["start_s"] * LABEL_HZ)] == pytest.approx(10.0, abs=0.1)
    end_s = captured[round(clip["end_s"] * LABEL_HZ)]
    assert end_s == pytest.approx(10.0 + duration_s, abs=0.1)


def test_rate_that_changes_more_than_once_is_rejected(tmp_path: Path) -> None:
    # 多次切換可以拼湊出任何中間速率；真實影片沒有這種情形，所以不接受。
    write_video_poses(tmp_path / "poses", slow_s=(9.0, 14.0))
    write_clip(tmp_path / "csv", "OpenPose", from_video(7.0))

    clip = align(tmp_path)

    assert clip["aligned"] is False
    assert clip["reason"] == "capture_rate_unclear"


def test_models_with_their_own_clocks_share_the_span_they_all_saw(tmp_path: Path) -> None:
    write_video_poses(tmp_path / "poses")
    # 同一趟走路，但第二個模型晚 1.5 秒才開始追蹤，也從那時開始計時。
    write_clip(tmp_path / "csv", "Alphapose", from_video(5.0))
    write_clip(tmp_path / "csv", "OpenPose", from_video(6.5), duration_s=6.0)

    clip = align(tmp_path)

    assert clip["aligned"] is True
    assert clip["flags"] == []
    assert clip["start_s"] * LABEL_HZ / FPS == pytest.approx(6.5, abs=1.5 / FPS)
    assert clip["end_s"] * LABEL_HZ / FPS == pytest.approx(12.5, abs=2.5 / FPS)
    assert clip["models"]["Alphapose"]["start_s"] == pytest.approx(5.0, abs=1.5 / FPS)


def test_same_person_on_the_same_path_at_another_cadence_is_rejected(tmp_path: Path) -> None:
    write_video_poses(tmp_path / "poses")
    write_clip(tmp_path / "csv", "OpenPose", lambda t: skeleton(5.0 + t, cadence_hz=1.05))

    clip = align(tmp_path)

    assert clip["aligned"] is False
    assert clip["start_s"] is None


def test_clip_that_repeats_in_the_video_is_ambiguous(tmp_path: Path) -> None:
    write_video_poses(tmp_path / "poses")
    write_clip(tmp_path / "csv", "OpenPose", lambda t: BYSTANDER)

    assert align(tmp_path)["reason"] == "several_matching_positions"


def test_walker_missing_from_much_of_the_video_is_rejected(tmp_path: Path) -> None:
    # 9.5 秒的片段有 4 秒找不到走路的人；旁人不能拿來湊數。
    write_video_poses(tmp_path / "poses", hidden_s=(8.0, 12.0))
    write_clip(tmp_path / "csv", "OpenPose", from_video(5.0))

    assert align(tmp_path)["reason"] == "no_matching_position"


def test_clip_running_past_the_end_of_the_video_is_not_invented(tmp_path: Path) -> None:
    write_video_poses(tmp_path / "poses")
    # 真正的位置會超出影片 3 秒，不能回報影片裡不存在的時間。
    write_clip(tmp_path / "csv", "OpenPose", lambda t: skeleton(13.5 + t, cadence_hz=0.75))

    assert align(tmp_path)["aligned"] is False


def test_clip_with_a_compressed_clock_is_rejected(tmp_path: Path) -> None:
    # 時鐘快 5%：錄影速率最高只有 30，不可能是錄影造成的。
    write_video_poses(tmp_path / "poses")
    write_clip(tmp_path / "csv", "OpenPose", from_video(5.0), clock=0.95)

    assert align(tmp_path)["reason"] == "clip_clock_differs_from_video"


def test_models_that_saw_different_walks_are_rejected(tmp_path: Path) -> None:
    write_video_poses(tmp_path / "poses")
    write_clip(tmp_path / "csv", "OpenPose", from_video(5.0))
    write_clip(tmp_path / "csv", "Detectron", from_video(25.0))

    assert align(tmp_path)["reason"] == "models_disagree"


def test_two_trials_cannot_claim_the_same_footage(tmp_path: Path) -> None:
    write_video_poses(tmp_path / "poses")
    write_clip(tmp_path / "csv", "OpenPose", from_video(5.0), trial=1)
    write_clip(tmp_path / "csv", "OpenPose", from_video(8.0), trial=2)

    clips = align_all(tmp_path)["clips"]

    assert [c["reason"] for c in clips] == ["span_claimed_by_another_trial"] * 2


def test_model_without_the_needed_joints_is_excluded_and_flagged(tmp_path: Path) -> None:
    write_video_poses(tmp_path / "poses")
    write_clip(tmp_path / "csv", "OpenPose", from_video(5.0))
    write_clip(tmp_path / "csv", "Alphapose", from_video(5.0), joints=("LAnkle", "RAnkle"))

    clip = align(tmp_path)

    assert clip["aligned"] is True
    assert clip["flags"] == ["some_models_not_aligned"]
    assert clip["models"]["Alphapose"]["reason"] == "required_joints_missing"


@pytest.mark.parametrize("damage", ["missing", "truncated", "empty"])
def test_unusable_pose_file_is_a_listed_reason_not_a_crash(tmp_path: Path, damage: str) -> None:
    path = write_video_poses(tmp_path / "poses")
    write_clip(tmp_path / "csv", "OpenPose", from_video(5.0))
    if damage == "missing":
        path.unlink()
    else:
        path.write_bytes(path.read_bytes()[: 500 if damage == "truncated" else 0])

    clip = align(tmp_path)

    assert clip["aligned"] is False
    assert ("unreadable pose file" if damage != "missing" else "unavailable") in clip["reason"]


def test_report_clips_are_marked_and_counted(tmp_path: Path) -> None:
    write_video_poses(tmp_path / "poses")
    write_clip(tmp_path / "csv", "OpenPose", from_video(3.0), trial=1)
    write_clip(tmp_path / "csv", "OpenPose", from_video(24.0), trial=2)
    used = tmp_path / "reliability.json"
    used.write_text(json.dumps({"predictions": [{"clip_key": "OAW01|top|front|2"}]}))

    payload = align_all(tmp_path, "--analysis-clips", str(used))

    assert [c["in_report_analysis"] for c in payload["clips"]] == [False, True]
    assert payload["all_trials"]["n_clips"] == 2
    assert payload["report_analysis"]["n_clips"] == 1
