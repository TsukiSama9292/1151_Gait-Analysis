"""姿態檔指令：以替身模型檢查執行、略過、失敗與紀錄。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")
pytest.importorskip("av", reason="需要影像套件：uv run --group vision pytest")

import numpy as np  # noqa: E402
from walking_video_fixtures import HEIGHT_PX, write_walking_video  # noqa: E402

from gait_analysis import cli, rtmpose  # noqa: E402
from gait_analysis.errors import StageError  # noqa: E402
from gait_analysis.video_poses import HALPE26_KEYPOINTS, load_video_poses  # noqa: E402


class StandInModels:
    """代替偵測器與姿態模型：每格回報一個固定的人，並記錄載入次數。"""

    loads = 0

    def __init__(self, config, weights_dir) -> None:
        type(self).loads += 1

    def detect(self, image):
        return np.array([[10.0, 10.0, 50.0, 100.0]])

    def estimate(self, image, boxes):
        n = len(HALPE26_KEYPOINTS)
        return np.tile(np.arange(n)[:, None], (1, 1, 2)).astype(float), np.full((1, n), 0.9)


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> type[StandInModels]:
    StandInModels.loads = 0
    monkeypatch.setattr(rtmpose, "OnnxModels", StandInModels)
    return StandInModels


def run(out_dir: Path, *videos: Path) -> int:
    return cli.main(["video-poses", "--video", *map(str, videos), "--out-dir", str(out_dir)])


def test_many_videos_load_the_models_once_and_record_their_source(
    tmp_path: Path, stand_in: type[StandInModels]
) -> None:
    videos = [write_walking_video(tmp_path / f"{name}.mp4", 100.0, duration_s=0.5) for name in "ab"]

    assert run(tmp_path / "poses", *videos) == 0

    poses = load_video_poses(tmp_path / "poses" / "a.npz")
    manifest = json.loads((tmp_path / "poses" / "a.manifest.json").read_text(encoding="utf-8"))
    assert stand_in.loads == 1
    assert poses.n_frames == 15
    assert poses.source_height_px == HEIGHT_PX
    assert poses.keypoint_names[15:17] == ("LAnkle", "RAnkle")
    assert poses.keypoints_px[0, 15].tolist() == [15.0, 15.0]
    assert manifest["notes"]["frames"] == {"expected": 15, "decoded": 15, "with_person": 15}
    assert manifest["notes"]["calibration_status"] == "pixels_only"
    assert len(manifest["config"]["pose"]["sha256"]) == 64


def test_rerun_skips_finished_videos_but_redoes_changed_or_damaged_ones(
    tmp_path: Path, stand_in: type[StandInModels]
) -> None:
    out = tmp_path / "poses"
    video = write_walking_video(tmp_path / "a.mp4", 100.0, duration_s=0.5)
    run(out, video)
    run(out, video)
    assert stand_in.loads == 1

    (out / "a.npz").write_bytes(b"damaged")
    run(out, video)
    assert stand_in.loads == 2
    assert load_video_poses(out / "a.npz").n_frames == 15

    write_walking_video(video, 100.0, duration_s=0.6)
    run(out, video)
    assert load_video_poses(out / "a.npz").n_frames == 18


def test_one_unusable_video_does_not_stop_the_others(
    tmp_path: Path, stand_in: type[StandInModels], capsys: pytest.CaptureFixture[str]
) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")
    slow = write_walking_video(tmp_path / "slow.mp4", 100.0, times_s=[0.0, 0.5, 1.0])
    good = write_walking_video(tmp_path / "good.mp4", 100.0, duration_s=0.5)

    assert run(tmp_path / "poses", broken, slow, good) == 1

    assert [p.name for p in sorted((tmp_path / "poses").glob("*.npz"))] == ["good.npz"]
    errors = capsys.readouterr().err
    assert "broken.mp4: [decode]" in errors
    assert "slow.mp4: [pose] frame rate" in errors


def test_wrong_weights_are_refused(tmp_path: Path) -> None:
    config = rtmpose.RtmPoseConfig(device="cpu")
    (tmp_path / f"{config.detector.name}.onnx").write_bytes(b"something else")

    with pytest.raises(StageError, match="does not match the recorded sha256"):
        rtmpose.verified_weights(config.detector, tmp_path)
