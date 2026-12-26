"""姿態模型執行器：來源影片進，每格所有人的關節點出。

RTMPose 與 ViTPose 共用同一個人物偵測器，差別只在姿態模型；兩個 YOLO 自己找人，在
獨立行程中執行。所有模型看到的影格完全相同，每次執行只載入一次。權重由網址下載，載入
前核對雜湊值，因此同一份設定一定用到同一份權重。
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from .config_checks import require_open_fraction, require_positive
from .errors import StageError
from .manifest import package_versions, sha256_file
from .person_detector import PersonDetector
from .video import TimedFrame, read_frames
from .video_poses import COCO_KEYPOINTS, HALPE26_KEYPOINTS, VideoPoses
from .weights_files import WeightsFile, fetch_weights

_MMPOSE = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk"
_VITPOSE = (
    "https://huggingface.co/JunkyByte/easy_ViTPose/resolve/"
    "e83805274e89428969355ec4afffcbc413e79188/onnx/coco"
)
_YOLO = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
_SOURCES = {
    "yolox_m_8xb8-300e_humanart-c2c7a14a": f"{_MMPOSE}/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
    "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605": (
        f"{_MMPOSE}/rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-4d3e73dd_20230605.zip"
    ),
    "vitpose-b-coco": f"{_VITPOSE}/vitpose-b-coco.onnx",
    "yolov8m-pose": f"{_YOLO}/yolov8m-pose.pt",
    "yolo26m-pose": f"{_YOLO}/yolo26m-pose.pt",
}
YOLO_WORKER = Path(__file__).resolve().parents[2] / "scripts" / "yolo_pose_worker.py"
# 獨立環境：YOLO 是 AGPL-3.0，不加入本專案的相依套件，只和它交換影格與關節點陣列。
YOLO_COMMAND: tuple[str, ...] = ("uv", "run", "--isolated", "--script", str(YOLO_WORKER))


@dataclass(frozen=True)
class ModelWeights:
    """一份權重：檔名、（解壓後）檔案的 sha256、輸入尺寸（寬, 高）。"""

    name: str
    sha256: str
    input_size_px: tuple[int, int]


@dataclass(frozen=True)
class TopDownConfig:
    """先找人、再估每個人的關節點。"""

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
    min_person_score: float = 0.3
    pose_colour_order: Literal["rgb"] = "rgb"
    device: str = "cuda"

    def __post_init__(self) -> None:
        require_positive(self, "frame_height_px", "min_fps")
        require_open_fraction(self, "min_person_score")


@dataclass(frozen=True)
class YoloConfig:
    """一次找出所有人與關節點；重疊外框的門檻只對需要後處理的 YOLOv8 有作用。"""

    pose: ModelWeights
    frame_height_px: int = 960
    min_fps: float = 10.0
    min_person_score: float = 0.3
    max_box_overlap: float = 0.7
    device: str = "cuda"

    def __post_init__(self) -> None:
        require_positive(self, "frame_height_px", "min_fps")
        require_open_fraction(self, "min_person_score", "max_box_overlap")


TOP_DOWN_PACKAGES = ("rtmlib", "onnxruntime-gpu", "onnx")
PoseModelConfig = TopDownConfig | YoloConfig


class PeopleEstimator(Protocol):
    """載入好的模型。"""

    packages: dict[str, str]

    def people(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """影像（BGR）中每個人的關節點 (人, 關節, 2) 與信心 (人, 關節)。"""
        ...

    def close(self) -> None: ...


class TopDownModels:
    """偵測器與姿態模型；建立時載入一次。"""

    def __init__(self, config: TopDownConfig, weights_dir: Path) -> None:
        import onnxruntime

        if config.device == "cuda":
            onnxruntime.preload_dlls()
        from rtmlib import RTMPose, ViTPose

        self._detector = PersonDetector(
            verified_weights(config.detector, weights_dir),
            config.detector.input_size_px,
            min_score=config.min_person_score,
            device=config.device,
        )
        self._shared_as = (config.detector, config.min_person_score, config.device)
        estimator = ViTPose if config.pose.name.startswith("vitpose") else RTMPose
        self._pose = estimator(
            str(verified_weights(config.pose, weights_dir)),
            model_input_size=config.pose.input_size_px,
            backend="onnxruntime",
            device=config.device,
        )
        for tool in (self._detector, self._pose):
            used = tool.session.get_providers()[0]
            if config.device == "cuda" and used != "CUDAExecutionProvider":
                raise StageError("pose", f"GPU requested but the model runs on {used}")
        self.packages = package_versions(TOP_DOWN_PACKAGES)

    def people(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        boxes = self._detector.boxes(image)
        if len(boxes) == 0:
            return np.empty((0, 0, 2)), np.empty((0, 0))
        # 官方設定中，偵測器吃 BGR，姿態模型吃 RGB；rtmlib 不會自己轉換。
        return self._pose(np.ascontiguousarray(image[..., ::-1]), boxes)

    def share_detector(self, detectors: dict[tuple, PersonDetector]) -> None:
        """設定相同的偵測器只留第一個，同一格影像就不必重複找人。"""

        self._detector = detectors.setdefault(self._shared_as, self._detector)

    def close(self) -> None:
        """模型跟著物件釋放，不需要額外處理。"""


class YoloProcess:
    """獨立環境中的 YOLO；影格由標準輸入送出，關節點由標準輸出收回。"""

    def __init__(self, config: YoloConfig, weights_dir: Path) -> None:
        weights = verified_weights(config.pose, weights_dir)
        settings = {
            "weights": str(weights.resolve()),
            "image_size_px": config.pose.input_size_px[0],
            "min_person_score": config.min_person_score,
            "max_box_overlap": config.max_box_overlap,
            "device": config.device,
        }
        try:
            self._process = subprocess.Popen(
                [*YOLO_COMMAND, json.dumps(settings)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
        except OSError as exc:
            raise StageError("pose", f"cannot start the YOLO process: {exc}") from exc
        ready = self._process.stdout.readline()
        if not ready:
            self.close()
            raise StageError("pose", "the YOLO process stopped while loading")
        self.packages = json.loads(ready)

    def people(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        try:
            self._process.stdin.write(json.dumps(image.shape).encode() + b"\n" + image.tobytes())
            self._process.stdin.flush()
            shape = json.loads(self._process.stdout.readline())
            content = self._process.stdout.read(4 * int(np.prod(shape)))
            found = np.frombuffer(content, dtype=np.float32).reshape(shape)
        except (OSError, ValueError) as exc:
            raise StageError("pose", f"the YOLO process stopped: {exc}") from exc
        return found[..., :2], found[..., 2]

    def close(self) -> None:
        self._process.stdin.close()
        self._process.stdout.close()
        self._process.wait()


@dataclass(frozen=True)
class PoseModel:
    """一個可選用的模型：顯示名稱、關節點順序、設定、載入方式。"""

    name: str
    keypoint_names: tuple[str, ...]
    config: PoseModelConfig
    load: Callable[[PoseModelConfig, Path], PeopleEstimator]

    def record(self) -> dict[str, object]:
        """寫進執行紀錄的設定；YOLO 的套件版本固定在獨立行程的檔案裡，所以記它的雜湊。"""

        if isinstance(self.config, YoloConfig):
            return {**asdict(self.config), "worker_sha256": sha256_file(YOLO_WORKER)}
        return asdict(self.config)

    def installed_packages(self) -> dict[str, str]:
        """影響結果、而且不必載入模型就能查到的套件版本。"""

        if isinstance(self.config, YoloConfig):
            return {}
        return package_versions(TOP_DOWN_PACKAGES)


POSE_MODELS = {
    "rtmpose": PoseModel("RTMPose", HALPE26_KEYPOINTS, TopDownConfig(), TopDownModels),
    "vitpose": PoseModel(
        "ViTPose",
        COCO_KEYPOINTS,
        TopDownConfig(
            pose=ModelWeights(
                "vitpose-b-coco",
                "26e215fd6e27305824f13db0a0d0b597c3c4adf030dd66cbadf2228256f4af25",
                (192, 256),
            )
        ),
        TopDownModels,
    ),
    "yolov8": PoseModel(
        "YOLOv8",
        COCO_KEYPOINTS,
        YoloConfig(
            ModelWeights(
                "yolov8m-pose",
                "dbe539ea268db2534390942cfdf206e521f376f19e5415967a57f6a2ddfa3c90",
                (640, 640),
            )
        ),
        YoloProcess,
    ),
    "yolo26": PoseModel(
        "YOLO26",
        COCO_KEYPOINTS,
        YoloConfig(
            ModelWeights(
                "yolo26m-pose",
                "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4",
                (640, 640),
            )
        ),
        YoloProcess,
    ),
}


def pose_model(key: str, *, device: str, frame_height_px: int | None = None) -> PoseModel:
    """``frame_height_px`` 不指定時，用所有模型共同的高度。"""

    chosen = POSE_MODELS[key]
    height_px = chosen.config.frame_height_px if frame_height_px is None else frame_height_px
    return replace(chosen, config=replace(chosen.config, device=device, frame_height_px=height_px))


class PoseRunner:
    """載入一次後，可依序處理多支影片；用完要 ``close``。"""

    def __init__(self, model: PoseModel, weights_dir: Path) -> None:
        self._model = model
        self._estimator = model.load(model.config, weights_dir)
        self.packages = self._estimator.packages

    def close(self) -> None:
        self._estimator.close()

    def share_detector(self, detectors: dict[tuple, PersonDetector]) -> None:
        if isinstance(self._estimator, TopDownModels):
            self._estimator.share_detector(detectors)

    def run(self, video: str | Path) -> VideoPoses:
        """整支影片的每一格。"""

        collector = self.collector()
        for frame in read_frames(video, height_px=self._model.config.frame_height_px):
            collector.add(frame)
        poses = collector.finish()
        min_fps = self._model.config.min_fps
        if poses.n_frames < 2 or (poses.n_frames - 1) / poses.frame_time_s[-1] < min_fps:
            raise StageError("pose", f"frame rate below {min_fps} fps")
        return poses

    def collector(self) -> PoseCollector:
        """影格由呼叫端逐格提供；用於劣化或修復後的影格。"""

        return PoseCollector(self._model, self._estimator)


def share_detectors(runners: Iterable[PoseRunner]) -> None:
    """讓設定相同的模型共用一個人物偵測器；輸出不變，只是不重複計算。"""

    detectors: dict[tuple, PersonDetector] = {}
    for runner in runners:
        runner.share_detector(detectors)


class PoseCollector:
    """逐格找出所有人，最後合成一份姿態檔。影格時間從影片第一格起算，可以有空檔，
    影格率由呼叫端檢查。"""

    def __init__(self, model: PoseModel, estimator: PeopleEstimator) -> None:
        self._model, self._estimator = model, estimator
        self._times_s: list[float] = []
        self._person_frame: list[int] = []
        self._keypoints: list[np.ndarray] = []
        self._confidence: list[np.ndarray] = []
        self._last: TimedFrame | None = None

    def add(self, frame: TimedFrame) -> None:
        index = len(self._times_s)
        self._times_s.append(frame.source_time_s)
        self._last = frame
        points, scores = self._estimator.people(frame.image)
        if len(points):
            self._person_frame += [index] * len(points)
            self._keypoints.append(points)
            self._confidence.append(scores)

    def finish(self) -> VideoPoses:
        if self._last is None:
            raise StageError("pose", "no frames were provided")
        n_joints = len(self._model.keypoint_names)
        height, width = self._last.image.shape[:2]
        return VideoPoses(
            model=self._model.name,
            keypoint_names=self._model.keypoint_names,
            frame_time_s=np.array(self._times_s),
            frame_width_px=width,
            frame_height_px=height,
            source_height_px=self._last.source_size_px[1],
            person_frame=np.array(self._person_frame, dtype=int),
            keypoints_px=np.concatenate([np.empty((0, n_joints, 2)), *self._keypoints]),
            confidence=np.concatenate([np.empty((0, n_joints)), *self._confidence]),
        )


def verified_weights(weights: ModelWeights, directory: Path) -> Path:
    url = _SOURCES[weights.name]
    suffix = ".pt" if url.endswith(".pt") else ".onnx"
    return fetch_weights(
        WeightsFile(f"{weights.name}{suffix}", url, weights.sha256), directory, stage="pose"
    )
