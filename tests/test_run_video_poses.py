"""姿態檔指令：以替身模型檢查執行、略過、失敗與紀錄。"""

from __future__ import annotations

import json
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")
pytest.importorskip("av", reason="需要影像套件：uv run --group vision pytest")

import numpy as np  # noqa: E402
from walking_video_fixtures import HEIGHT_PX, write_walking_video  # noqa: E402

from gait_analysis import cli, pose_models  # noqa: E402
from gait_analysis.errors import StageError  # noqa: E402
from gait_analysis.manifest import package_versions  # noqa: E402
from gait_analysis.video_poses import HALPE26_KEYPOINTS, load_video_poses  # noqa: E402


class StandInModels:
    """代替偵測器與姿態模型：每格回報一個固定的人，並記錄載入次數。"""

    loads = 0
    packages = {**package_versions(pose_models.TOP_DOWN_PACKAGES), "stand-in": "1.0"}

    def __init__(self, config, weights_dir) -> None:
        type(self).loads += 1

    def people(self, image):
        n = len(HALPE26_KEYPOINTS)
        return np.tile(np.arange(n)[:, None], (1, 1, 2)).astype(float), np.full((1, n), 0.9)

    def close(self) -> None:
        pass


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> type[StandInModels]:
    StandInModels.loads = 0
    rtmpose = replace(pose_models.POSE_MODELS["rtmpose"], load=StandInModels)
    monkeypatch.setitem(pose_models.POSE_MODELS, "rtmpose", rtmpose)
    return StandInModels


def run(out_dir: Path, *videos: Path, model: str = "rtmpose") -> int:
    return cli.main(
        ["video-poses", "--model", model, "--video", *map(str, videos), "--out-dir", str(out_dir)]
    )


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
    assert manifest["packages"]["stand-in"] == "1.0"
    assert len(manifest["config"]["pose"]["sha256"]) == 64


def test_frame_height_can_be_chosen_and_is_recorded(
    tmp_path: Path, stand_in: type[StandInModels]
) -> None:
    video = write_walking_video(tmp_path / "a.mp4", 100.0, duration_s=0.5)
    out = tmp_path / "poses"
    argv = ["video-poses", "--video", str(video), "--out-dir", str(out)]

    assert cli.main([*argv, "--frame-height-px", str(HEIGHT_PX // 2)]) == 0

    manifest = json.loads((out / "a.manifest.json").read_text(encoding="utf-8"))
    assert load_video_poses(out / "a.npz").frame_height_px == HEIGHT_PX // 2
    assert manifest["config"]["frame_height_px"] == HEIGHT_PX // 2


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
    detector = pose_models.TopDownConfig().detector
    (tmp_path / f"{detector.name}.onnx").write_bytes(b"something else")

    with pytest.raises(StageError, match="does not match the recorded sha256"):
        pose_models.verified_weights(detector, tmp_path)


class FakeRtmlib(types.ModuleType):
    """代替 rtmlib：只記錄姿態模型收到的影像與外框。"""

    seen: list[tuple[str, np.ndarray, np.ndarray]] = []

    class RTMPose:
        session = types.SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"])

        def __init__(self, path, **options) -> None: ...

        def __call__(self, image, boxes):
            FakeRtmlib.seen.append((type(self).__name__, image, boxes))
            return np.zeros((len(boxes), 17, 2)), np.ones((len(boxes), 17))

    class ViTPose(RTMPose): ...


class FakeDetector:
    """代替人物偵測器：每次回報一個人，並記下看過的影像。"""

    session = FakeRtmlib.RTMPose.session

    def __init__(self, path, input_size_px, *, min_score, device) -> None:
        self.seen: list[np.ndarray] = []

    def boxes(self, image: np.ndarray) -> np.ndarray:
        self.seen.append(image)
        return np.array([[20.0, 40.0, 60.0, 80.0]])


@pytest.fixture
def fake_rtmlib(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "rtmlib", FakeRtmlib("rtmlib"))
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))
    monkeypatch.setattr(pose_models, "PersonDetector", FakeDetector)
    monkeypatch.setattr(pose_models, "verified_weights", lambda weights, directory: directory)


@pytest.mark.usefixtures("fake_rtmlib")
@pytest.mark.parametrize(("key", "estimator"), [("rtmpose", "RTMPose"), ("vitpose", "ViTPose")])
def test_pose_model_gets_rgb_and_boxes_in_image_pixels(
    tmp_path: Path, key: str, estimator: str
) -> None:
    chosen = pose_models.pose_model(key, device="cpu")
    blue = np.zeros((8, 8, 3), dtype=np.uint8)
    blue[..., 0] = 255

    points, _ = chosen.load(chosen.config, tmp_path).people(blue)

    name, image, boxes = FakeRtmlib.seen.pop()
    assert name == estimator
    assert image[0, 0].tolist() == [0, 0, 255]
    assert boxes.tolist() == [[20.0, 40.0, 60.0, 80.0]]
    assert len(points) == 1


@pytest.mark.usefixtures("fake_rtmlib")
def test_models_with_the_same_detector_share_it(tmp_path: Path) -> None:
    models = [pose_models.pose_model(key, device="cpu") for key in ("rtmpose", "vitpose")]
    # 分數門檻不同的偵測器會找到不同的人，不能共用。
    stricter = replace(models[0], config=replace(models[0].config, min_person_score=0.5))
    runners = [pose_models.PoseRunner(model, tmp_path) for model in (*models, stricter)]

    pose_models.share_detectors(runners)

    detectors = [runner._estimator._detector for runner in runners]
    assert detectors[0] is detectors[1]
    assert detectors[2] is not detectors[0]


# 代替 YOLO 的獨立行程：第 n 張影像回報 n 個人，座標是影像的寬與高。
STAND_IN_WORKER = """
import json, sys
import numpy as np
print(json.dumps({"ultralytics": "stand-in"}), flush=True)
n = 0
while header := sys.stdin.buffer.readline():
    height, width, channels = json.loads(header)
    sys.stdin.buffer.read(height * width * channels)
    if n == {stop_after}:
        sys.exit(1)
    people = np.zeros((min(n, 2), 17, 3), dtype=np.float32) + [width, height, 0.5]
    sys.stdout.buffer.write(json.dumps(people.shape).encode() + b"\\n")
    sys.stdout.buffer.write(people.astype(np.float32).tobytes())
    sys.stdout.buffer.flush()
    n += 1
"""


def use_worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stop_after: int = -1) -> None:
    worker = tmp_path / "worker.py"
    worker.write_text(STAND_IN_WORKER.replace("{stop_after}", str(stop_after)))
    monkeypatch.setattr(pose_models, "YOLO_COMMAND", (sys.executable, str(worker)))
    monkeypatch.setattr(pose_models, "verified_weights", lambda weights, directory: directory)


def test_separate_process_returns_people_for_the_right_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_worker(monkeypatch, tmp_path)
    video = write_walking_video(tmp_path / "a.mp4", 100.0, duration_s=0.5)

    assert run(tmp_path / "poses", video, model="yolo26") == 0

    poses = load_video_poses(tmp_path / "poses" / "a.npz")
    manifest = json.loads((tmp_path / "poses" / "a.manifest.json").read_text(encoding="utf-8"))
    assert poses.model == "YOLO26"
    assert poses.person_frame.tolist()[:5] == [1, 2, 2, 3, 3]
    assert poses.keypoints_px[0, 0].tolist() == [poses.frame_width_px, poses.frame_height_px]
    assert poses.confidence[0, 0] == 0.5
    assert manifest["packages"]["ultralytics"] == "stand-in"


def test_separate_process_that_stops_is_reported_without_a_pose_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_worker(monkeypatch, tmp_path, stop_after=3)
    video = write_walking_video(tmp_path / "a.mp4", 100.0, duration_s=0.5)

    assert run(tmp_path / "poses", video, model="yolov8") == 1

    assert not (tmp_path / "poses" / "a.npz").exists()
    assert "the YOLO process stopped" in capsys.readouterr().err


def test_failed_rerun_does_not_leave_a_pose_file_from_other_settings(
    tmp_path: Path, stand_in: type[StandInModels], monkeypatch: pytest.MonkeyPatch
) -> None:
    video = write_walking_video(tmp_path / "a.mp4", 100.0, duration_s=0.5)
    run(tmp_path / "poses", video)
    use_worker(monkeypatch, tmp_path, stop_after=3)

    assert run(tmp_path / "poses", video, model="yolov8") == 1

    assert list((tmp_path / "poses").iterdir()) == []


def test_missing_separate_environment_is_an_error_not_a_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_worker(monkeypatch, tmp_path)
    monkeypatch.setattr(pose_models, "YOLO_COMMAND", (str(tmp_path / "no-such-program"),))
    video = write_walking_video(tmp_path / "a.mp4", 100.0, duration_s=0.5)

    assert run(tmp_path / "poses", video, model="yolov8") == 1
    assert "cannot start the YOLO process" in capsys.readouterr().err


def test_every_model_sees_the_same_frames_and_confidence_cut() -> None:
    configs = [model.config for model in pose_models.POSE_MODELS.values()]

    assert {config.frame_height_px for config in configs} == {960}
    assert {config.min_person_score for config in configs} == {0.3}
    assert configs[0].detector == configs[1].detector
