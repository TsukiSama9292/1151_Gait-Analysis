"""RTMPose 執行器：來源影片進，每格所有人的關節點出。

偵測器與姿態模型每次執行只載入一次。權重由網址下載，載入前核對雜湊值，因此同一份
設定一定用到同一份權重。
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config_checks import require_open_fraction, require_positive
from .errors import StageError
from .manifest import sha256_file
from .video import read_frames
from .video_poses import COCO_KEYPOINTS, VideoPoses

# Halpe26 的前 17 點和 COCO 相同，後 9 點包含足部。
HALPE26_KEYPOINTS = (
    *COCO_KEYPOINTS,
    "Head",
    "Neck",
    "Hip",
    "LBigToe",
    "RBigToe",
    "LSmallToe",
    "RSmallToe",
    "LHeel",
    "RHeel",
)

_BASE_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk"


@dataclass(frozen=True)
class ModelWeights:
    """一份權重：檔名、解壓後 ONNX 的 sha256、輸入尺寸（寬, 高）。"""

    name: str
    sha256: str
    input_size_px: tuple[int, int]


@dataclass(frozen=True)
class RtmPoseConfig:
    detector: ModelWeights = ModelWeights(
        "yolox_m_8xb8-300e_humanart-c2c7a14a",
        "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
        (640, 640),
    )
    pose: ModelWeights = ModelWeights(
        "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605",
        "26f3a19e61304a600dfb82d1001d41d24343b89fc70a33ffc84657e0b0bf2ecf",
        (192, 256),
    )
    frame_height_px: int = 960
    min_fps: float = 10.0
    min_person_score: float = 0.7
    max_box_overlap: float = 0.45
    device: str = "cuda"

    def __post_init__(self) -> None:
        require_positive(self, "frame_height_px", "min_fps")
        require_open_fraction(self, "min_person_score", "max_box_overlap")


class OnnxModels:
    """偵測器與姿態模型；建立時載入一次。"""

    def __init__(self, config: RtmPoseConfig, weights_dir: Path) -> None:
        import onnxruntime

        if config.device == "cuda":
            onnxruntime.preload_dlls()
        from rtmlib import YOLOX, RTMPose

        self._detector = YOLOX(
            str(verified_weights(config.detector, weights_dir)),
            model_input_size=config.detector.input_size_px,
            nms_thr=config.max_box_overlap,
            score_thr=config.min_person_score,
            backend="onnxruntime",
            device=config.device,
        )
        self._pose = RTMPose(
            str(verified_weights(config.pose, weights_dir)),
            model_input_size=config.pose.input_size_px,
            backend="onnxruntime",
            device=config.device,
        )
        for tool in (self._detector, self._pose):
            used = tool.session.get_providers()[0]
            if config.device == "cuda" and used != "CUDAExecutionProvider":
                raise StageError("pose", f"GPU requested but the model runs on {used}")

    def detect(self, image: np.ndarray) -> np.ndarray:
        """每個人的外框（左, 上, 右, 下）。"""

        return self._detector(image)

    def estimate(self, image: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self._pose(image, boxes)


class RtmPoseRunner:
    """載入一次後，可依序處理多支影片。"""

    model = "RTMPose"

    def __init__(self, config: RtmPoseConfig, weights_dir: Path) -> None:
        self._config = config
        self._models = OnnxModels(config, weights_dir)

    def run(self, video: str | Path) -> VideoPoses:
        times_s: list[float] = []
        person_frame: list[int] = []
        keypoints: list[np.ndarray] = []
        confidence: list[np.ndarray] = []
        size, source_height_px = (0, 0), 0
        for index, frame in enumerate(read_frames(video, height_px=self._config.frame_height_px)):
            times_s.append(frame.time_s)
            size = (frame.image.shape[1], frame.image.shape[0])
            source_height_px = frame.source_size_px[1]
            boxes = self._models.detect(frame.image)
            if len(boxes) == 0:
                continue
            points, scores = self._models.estimate(frame.image, boxes)
            person_frame += [index] * len(points)
            keypoints.append(points)
            confidence.append(scores)
        if len(times_s) < 2 or (len(times_s) - 1) / times_s[-1] < self._config.min_fps:
            raise StageError("pose", f"frame rate below {self._config.min_fps} fps")
        n_joints = len(HALPE26_KEYPOINTS)
        return VideoPoses(
            model=self.model,
            keypoint_names=HALPE26_KEYPOINTS,
            frame_time_s=np.array(times_s),
            frame_width_px=size[0],
            frame_height_px=size[1],
            source_height_px=source_height_px,
            person_frame=np.array(person_frame, dtype=int),
            keypoints_px=np.concatenate([np.empty((0, n_joints, 2)), *keypoints]),
            confidence=np.concatenate([np.empty((0, n_joints)), *confidence]),
        )


def verified_weights(weights: ModelWeights, directory: Path) -> Path:
    path = directory / f"{weights.name}.onnx"
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        _download(weights, path)
    elif sha256_file(path) != weights.sha256:
        raise StageError("pose", f"{path.name} does not match the recorded sha256; delete it")
    return path


def _download(weights: ModelWeights, target: Path) -> None:
    """下載並核對；不符合時不留下檔案，下次可以重新下載。"""

    archive = target.with_suffix(".zip.partial")
    partial = target.with_suffix(".onnx.partial")
    try:
        with urllib.request.urlopen(f"{_BASE_URL}/{weights.name}.zip", timeout=60) as response:
            archive.write_bytes(response.read())
        with zipfile.ZipFile(archive) as bundle:
            member = next(m for m in bundle.namelist() if m.endswith(".onnx"))
            partial.write_bytes(bundle.read(member))
        if sha256_file(partial) != weights.sha256:
            raise StageError("pose", f"downloaded {target.name} does not match its sha256")
        os.replace(partial, target)
    except (OSError, StopIteration, zipfile.BadZipFile) as exc:
        raise StageError("pose", f"cannot download {weights.name}: {exc}") from exc
    finally:
        archive.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
