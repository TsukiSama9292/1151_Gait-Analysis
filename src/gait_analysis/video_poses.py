"""整段影片的姿態檔：每格所有人的關節點，供各姿態模型共用。

座標是分析影格（已轉正、已縮小）的像素，原點在左上角，沒有換算成公尺。時間從影片
第一格起算。
姿態檔屬於參與者資料，只能放在不進版控的位置。
"""

from __future__ import annotations

import os
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .errors import StageError

COCO_KEYPOINTS = (
    "Nose",
    "LEye",
    "REye",
    "LEar",
    "REar",
    "LShoulder",
    "RShoulder",
    "LElbow",
    "RElbow",
    "LWrist",
    "RWrist",
    "LHip",
    "RHip",
    "LKnee",
    "RKnee",
    "LAnkle",
    "RAnkle",
)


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


@dataclass(frozen=True, eq=False)
class VideoPoses:
    """每列是一格中的一個人；``person_frame`` 指出它屬於第幾格。

    ``source_height_px`` 是縮小前的影格高度，用來和原始尺寸的座標互相換算。
    """

    model: str
    keypoint_names: tuple[str, ...]
    frame_time_s: np.ndarray
    frame_width_px: int
    frame_height_px: int
    source_height_px: int
    person_frame: np.ndarray
    keypoints_px: np.ndarray
    confidence: np.ndarray

    def __post_init__(self) -> None:
        n_people, n_joints = len(self.person_frame), len(self.keypoint_names)
        if self.keypoints_px.shape != (n_people, n_joints, 2):
            raise StageError("pose", "keypoints_px must be (people, joints, 2)")
        if self.confidence.shape != (n_people, n_joints):
            raise StageError("pose", "confidence must be (people, joints)")
        if np.any(np.diff(self.frame_time_s) <= 0.0):
            raise StageError("pose", "frame times must be strictly increasing")
        if n_people and not (
            self.person_frame.min() >= 0 and self.person_frame.max() < len(self.frame_time_s)
        ):
            raise StageError("pose", "person_frame is outside the video")

    @property
    def source_scale(self) -> float:
        """分析影格的像素乘上這個值，就是原始影片的像素。"""

        return self.source_height_px / self.frame_height_px

    @property
    def n_frames(self) -> int:
        return len(self.frame_time_s)

    def by_frame(self, joints: Sequence[str]) -> np.ndarray:
        """（影格, 人, 關節, 2）的座標；人數不足的位置填 NaN。"""

        columns = [self.keypoint_names.index(name) for name in joints]
        counts = np.bincount(self.person_frame, minlength=self.n_frames)
        dense = np.full((self.n_frames, max(1, counts.max()), len(columns), 2), np.nan)
        order = np.argsort(self.person_frame, kind="stable")
        frames = self.person_frame[order]
        slots = np.arange(len(frames)) - np.searchsorted(frames, frames)
        dense[frames, slots] = self.keypoints_px[order][:, columns]
        return dense


def save_video_poses(path: str | Path, poses: VideoPoses) -> None:
    """先寫暫存檔再換名，中斷時不會留下壞檔。"""

    target = Path(path)
    partial = target.with_name(f".{target.stem}.partial.npz")
    try:
        _write(partial, poses)
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)


def _write(path: Path, poses: VideoPoses) -> None:
    np.savez_compressed(
        path,
        model=poses.model,
        keypoint_names=np.array(poses.keypoint_names),
        frame_time_s=poses.frame_time_s,
        frame_size_px=np.array([poses.frame_width_px, poses.frame_height_px]),
        source_height_px=poses.source_height_px,
        person_frame=poses.person_frame,
        keypoints_px=poses.keypoints_px.astype(np.float32),
        confidence=poses.confidence.astype(np.float32),
    )


def load_video_poses(path: str | Path) -> VideoPoses:
    try:
        with np.load(path, allow_pickle=False) as data:
            width_px, height_px = (int(value) for value in data["frame_size_px"])
            return VideoPoses(
                model=str(data["model"]),
                keypoint_names=tuple(str(name) for name in data["keypoint_names"]),
                frame_time_s=data["frame_time_s"],
                frame_width_px=width_px,
                frame_height_px=height_px,
                source_height_px=int(data["source_height_px"]),
                person_frame=data["person_frame"],
                keypoints_px=data["keypoints_px"].astype(float),
                confidence=data["confidence"].astype(float),
            )
    except (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile) as exc:
        raise StageError("pose", f"unreadable pose file {Path(path).name}: {exc}") from exc
