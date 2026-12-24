"""對時後的走路算光流步頻：由指令進入點檢查區間、時鐘與輸出。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")
pytest.importorskip("av", reason="需要影像套件：uv run --group vision pytest")

from walking_video_fixtures import (  # noqa: E402
    walker_frame,
    write_standing_video,
    write_video,
)

from gait_analysis import cli  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
RAFT_WEIGHTS = REPO_ROOT / "data/derived/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
DEFAULT = "leg0.55-per0.25"
KEY = "OAW01|top|front|1"
CAPTURE_HZ, LABEL_HZ = 24.25, 30.0


def write_mislabelled_walk(directory: Path) -> None:
    """真實時間：前 4 秒 150 步/分，之後 8 秒 100 步/分；檔案卻標成 30 fps。"""

    directory.mkdir(parents=True, exist_ok=True)
    real_s = np.arange(int(12.0 * CAPTURE_HZ)) / CAPTURE_HZ
    frames = [walker_frame(t, 150.0 if t < 4.0 else 100.0, duration_s=12.0) for t in real_s]
    write_video(directory / "walk.mp4", list(np.arange(real_s.size) / LABEL_HZ), frames)


def clip_row(key: str = KEY, video: str = "walk", aligned: bool = True) -> dict:
    scale = CAPTURE_HZ / LABEL_HZ
    return {
        "clip_key": key,
        "video": video,
        "in_report_analysis": True,
        "aligned": aligned,
        "start_s": 4.0 * scale if aligned else None,
        "end_s": 11.9 * scale if aligned else None,
        "clock": {"video_s": [0.0, scale], "real_s": [0.0, 1.0]} if aligned else None,
    }


def run(tmp_path: Path, clips: list[dict], *extra: str) -> dict:
    alignment = tmp_path / "alignment.json"
    alignment.write_text(json.dumps({"run_id": "align", "clips": clips}))
    out = tmp_path / "flow.json"
    argv = ["flow-clips", "--alignment", str(alignment), "--videos-dir", str(tmp_path / "videos")]
    assert cli.main([*argv, "--out", str(out), *extra]) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_cadence_uses_the_aligned_span_and_real_seconds(tmp_path: Path) -> None:
    write_mislabelled_walk(tmp_path / "videos")

    result = run(tmp_path, [clip_row()], "--method", "dis")

    row = result["clips"][0]["settings"][DEFAULT]
    # 用檔案標示的時間會得到約 124 步/分；混入前 4 秒也會偏離 100。
    assert row["cadence_steps_min"] == pytest.approx(100.0, abs=3.0)
    assert row["duration_s"] == pytest.approx(7.9, abs=0.1)
    # 24.25 格/秒走 7.9 秒，兩端都含：193 格上下。
    assert row["n_expected_frames"] == row["n_decoded_frames"] == pytest.approx(193, abs=1)
    assert row["flags"] == []
    # 人從頭到腳約是腿 130、軀幹 120、頭 36 的合計，走近時由 0.75 倍放大到 1.25 倍。
    assert row["person_height_px"] == pytest.approx(286 * 1.08, rel=0.12)
    assert row["view"] == "frontal"
    assert result["alignment_run_id"] == "align"


def test_every_setting_is_reported_and_unaligned_clips_are_listed(tmp_path: Path) -> None:
    write_mislabelled_walk(tmp_path / "videos")

    result = run(
        tmp_path, [clip_row(), clip_row("OAW01|top|back|1", aligned=False)], "--method", "dis"
    )

    assert [row["clip_key"] for row in result["clips"]] == [KEY]
    assert result["not_aligned"] == ["OAW01|top|back|1"]
    assert len(result["clips"][0]["settings"]) == 9
    assert next(iter(result["clips"][0]["settings"])) == DEFAULT


def test_a_person_standing_still_is_rejected_by_every_setting(tmp_path: Path) -> None:
    (tmp_path / "videos").mkdir()
    write_standing_video(tmp_path / "videos" / "still.mp4", duration_s=8.0)
    clip = clip_row(video="still") | {
        "start_s": 0.0,
        "end_s": 7.5,
        "clock": {"video_s": [0.0, 1.0], "real_s": [0.0, 1.0]},
    }

    settings = run(tmp_path, [clip], "--method", "dis")["clips"][0]["settings"]

    assert {row["status"] for row in settings.values()} == {"rejected"}
    assert all(row["cadence_steps_min"] is None and row["reason"] for row in settings.values())


@pytest.mark.skipif(not RAFT_WEIGHTS.is_file(), reason="需要 RAFT 權重")
def test_deep_flow_measures_the_same_walk(tmp_path: Path) -> None:
    pytest.importorskip("torchvision", reason="需要光流套件：uv run --group flow pytest")
    write_mislabelled_walk(tmp_path / "videos")

    result = run(
        tmp_path,
        [clip_row()],
        *("--method", "raft", "--device", "cpu", "--repo-root", str(REPO_ROOT)),
    )

    row = result["clips"][0]["settings"][DEFAULT]
    assert row["cadence_steps_min"] == pytest.approx(100.0, abs=3.0)
