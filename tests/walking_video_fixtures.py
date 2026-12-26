"""以程式畫出的正面走路影片；標準步頻來自設定值，不來自被測程式。"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path

import av
import cv2
import numpy as np

WIDTH_PX = 288
HEIGHT_PX = 512
TIME_BASE = Fraction(1, 90_000)


def frame_times(duration_s: float, fps: float) -> list[float]:
    return [index / fps for index in range(int(round(duration_s * fps)))]


def write_video(
    path: Path,
    times_s: Sequence[float],
    frames: Sequence[np.ndarray],
    *,
    rotation_tag_deg: int = 0,
) -> Path:
    """寫出保留每格實際時間的影片，允許影格間隔不固定。"""

    height_px, width_px = frames[0].shape[:2]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=30, options={"crf": "12"})
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = width_px, height_px, "yuv420p"
        if rotation_tag_deg:
            stream.set_display_rotation(rotation_tag_deg)
        stream.time_base = TIME_BASE
        codec.time_base = TIME_BASE
        for time_s, image in zip(times_s, frames, strict=True):
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = round(time_s / TIME_BASE)
            frame.time_base = TIME_BASE
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return path


def background(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = rng.integers(60, 200, size=(HEIGHT_PX // 16, WIDTH_PX // 16, 3), dtype=np.uint8)
    return cv2.resize(coarse, (WIDTH_PX, HEIGHT_PX), interpolation=cv2.INTER_CUBIC)


def _textured(image: np.ndarray, top_left: tuple[int, int], size: tuple[int, int], seed: int):
    """貼上一塊跟著肢體移動的紋理，讓光流有東西可以追。"""

    width, height = size
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 90, size=(max(2, height // 5), max(2, width // 5), 3), dtype=np.uint8)
    patch = cv2.resize(coarse, (width, height), interpolation=cv2.INTER_LINEAR)
    x, y = top_left
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + width, WIDTH_PX), min(y + height, HEIGHT_PX)
    if x1 > x0 and y1 > y0:
        image[y0:y1, x0:x1] = patch[y0 - y : y1 - y, x0 - x : x1 - x]


def walker_frame(
    time_s: float,
    cadence_steps_min: float | None,
    *,
    duration_s: float,
    approaching: bool = True,
    alternate_legs: bool = True,
) -> np.ndarray:
    """一格走路畫面。``cadence_steps_min`` 為 None 時人站著不動。

    ``alternate_legs`` 為 False 時雙腳同時抬起，是有週期但不是走路的動作。
    """

    image = background()
    progress = time_s / duration_s if approaching else 1.0 - time_s / duration_s
    stride_hz = 0.0 if cadence_steps_min is None else cadence_steps_min / 120.0
    phase = 2.0 * np.pi * stride_hz * time_s
    scale = 0.75 + 0.5 * progress if cadence_steps_min is not None else 1.0
    centre_x = WIDTH_PX / 2 + 4.0 * scale * np.sin(phase)
    ground_y = HEIGHT_PX * (0.72 + 0.22 * progress)
    leg, torso, head = 130 * scale, 120 * scale, 36 * scale
    hip_y = ground_y - leg
    for side, offset, seed in ((-1, 0.0, 11), (1, np.pi if alternate_legs else 0.0, 12)):
        lift = 16.0 * scale * max(0.0, np.sin(phase + offset)) if stride_hz else 0.0
        left = int(round(centre_x + side * 17 * scale - 12 * scale))
        _textured(
            image,
            (left, int(round(hip_y - lift))),
            (int(round(24 * scale)), int(round(leg))),
            seed,
        )
    _textured(
        image,
        (int(round(centre_x - 32 * scale)), int(round(hip_y - torso))),
        (int(round(64 * scale)), int(round(torso + 18 * scale))),
        13,
    )
    _textured(
        image,
        (int(round(centre_x - head / 2)), int(round(hip_y - torso - head))),
        (int(round(head)), int(round(head))),
        14,
    )
    return image


def write_walking_video(
    path: Path,
    cadence_steps_min: float,
    *,
    fps: float = 30.0,
    duration_s: float = 8.0,
    times_s: Sequence[float] | None = None,
    approaching: bool = True,
) -> Path:
    times = list(times_s) if times_s is not None else frame_times(duration_s, fps)
    frames = [
        walker_frame(t, cadence_steps_min, duration_s=duration_s, approaching=approaching)
        for t in times
    ]
    return write_video(path, times, frames)


def write_standing_video(path: Path, *, duration_s: float = 6.0, fps: float = 30.0) -> Path:
    """人站在原地不動。"""

    times = frame_times(duration_s, fps)
    return write_video(path, times, [walker_frame(0.0, None, duration_s=duration_s)] * len(times))


def write_empty_scene_video(path: Path, *, duration_s: float = 6.0, fps: float = 30.0) -> Path:
    """沒有人，只有相機雜訊。"""

    times = frame_times(duration_s, fps)
    rng = np.random.default_rng(3)
    scene = background().astype(float)
    frames = [
        np.clip(scene + rng.normal(0, 6, scene.shape), 0, 255).astype(np.uint8) for _ in times
    ]
    return write_video(path, times, frames)


def write_gliding_video(path: Path, *, duration_s: float = 8.0, fps: float = 30.0) -> Path:
    """人形平順地靠近相機，但雙腿沒有交替動作。"""

    times = frame_times(duration_s, fps)
    frames = [walker_frame(t, 1e-6, duration_s=duration_s) for t in times]
    return write_video(path, times, frames)


def write_bouncing_video(path: Path, *, duration_s: float = 8.0, fps: float = 30.0) -> Path:
    """雙腳同時上下，沒有左右交替。"""

    times = frame_times(duration_s, fps)
    frames = [walker_frame(t, 180.0, duration_s=duration_s, alternate_legs=False) for t in times]
    return write_video(path, times, frames)


def write_partly_visible_video(
    path: Path, *, visible_until_s: float, duration_s: float = 8.0, fps: float = 30.0
) -> Path:
    """人走到一半就離開畫面，之後只剩背景。"""

    times = frame_times(duration_s, fps)
    frames = [
        walker_frame(t, 100.0, duration_s=duration_s) if t < visible_until_s else background()
        for t in times
    ]
    return write_video(path, times, frames)


def write_two_walkers_video(path: Path, *, duration_s: float = 8.0, fps: float = 30.0) -> Path:
    """兩個人並排走，步頻不同。"""

    times = frame_times(duration_s, fps)
    frames = [
        np.hstack([walker_frame(t, cadence, duration_s=duration_s) for cadence in (100.0, 130.0)])
        for t in times
    ]
    return write_video(path, times, frames)


def write_resolution_change_video(path: Path) -> Path:
    """前後兩段尺寸不同的 MPEG-TS；``path`` 的副檔名須為 .ts。"""

    first = write_walking_video(path.with_name("first.ts"), 100.0, duration_s=4.0)
    times = frame_times(4.0, 30.0)
    small = [cv2.resize(walker_frame(t, 100.0, duration_s=4.0), (320, 240)) for t in times]
    second = write_video(path.with_name("second.ts"), times, small)
    path.write_bytes(first.read_bytes() + second.read_bytes())
    return path


def write_sideways_walking_video(path: Path, cadence_steps_min: float) -> Path:
    """躺著存、用旋轉標記轉正的走路影片，和手機直拍相同。"""

    times = frame_times(8.0, 30.0)
    frames = [
        np.ascontiguousarray(np.rot90(walker_frame(t, cadence_steps_min, duration_s=8.0), -1))
        for t in times
    ]
    return write_video(path, times, frames, rotation_tag_deg=90)
