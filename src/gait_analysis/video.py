"""影片解碼階段：來源影片進，灰階影格與實際時間戳記出。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np

from .config_checks import require_positive
from .errors import StageError


@dataclass(frozen=True)
class VideoDecodeConfig:
    """解碼設定。

    ``analysis_height_px`` 是分析用的影格高度；較大的影格會等比例縮小，較小的
    影格維持原尺寸，不放大。
    """

    analysis_height_px: int = 640
    min_fps: float = 10.0
    min_duration_s: float = 3.0

    def __post_init__(self) -> None:
        require_positive(self, "analysis_height_px", "min_fps", "min_duration_s")


class VideoDecodeError(StageError):
    """影片無法使用；``code`` 供程式判斷，影格數在讀得到時一併保留。"""

    def __init__(
        self,
        code: str,
        detail: str,
        *,
        n_expected_frames: int | None = None,
        n_decoded_frames: int = 0,
    ) -> None:
        super().__init__("decode", f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.n_expected_frames = n_expected_frames
        self.n_decoded_frames = n_decoded_frames


@dataclass(frozen=True, eq=False)
class DecodedVideo:
    """依顯示方向轉正的灰階影格。

    ``time_s`` 從第一格起算，來自影片的顯示時間戳記，不假設間隔固定。
    ``n_expected_frames`` 是容器宣告的影格數；容器沒有宣告時為 None。
    """

    source_path: Path
    frames: np.ndarray
    time_s: np.ndarray
    source_width_px: int
    source_height_px: int
    n_expected_frames: int | None

    @property
    def n_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def duration_s(self) -> float:
        return float(self.time_s[-1])

    @property
    def fps_effective(self) -> float:
        return (self.n_frames - 1) / self.duration_s

    @property
    def max_gap_s(self) -> float:
        return float(np.max(np.diff(self.time_s)))


def decode_video(path: str | Path, config: VideoDecodeConfig) -> DecodedVideo:
    """讀取整段影片；無法使用時丟出 ``VideoDecodeError``。"""

    source = Path(path)
    if not source.is_file():
        raise VideoDecodeError("video_not_found", source.name)
    frames: list[np.ndarray] = []
    times: list[float] = []
    source_size: tuple[int, int] | None = None
    expected: int | None = None

    def rejected(code: str, detail: str) -> VideoDecodeError:
        return VideoDecodeError(
            code, detail, n_expected_frames=expected, n_decoded_frames=len(frames)
        )

    try:
        with av.open(str(source)) as container:
            if not container.streams.video:
                raise rejected("no_video_stream", source.name)
            stream = container.streams.video[0]
            expected = int(stream.frames) or None
            for frame in container.decode(stream):
                if frame.time is None:
                    raise rejected("missing_timestamp", source.name)
                gray = _upright_gray(frame)
                size = (gray.shape[1], gray.shape[0])
                if source_size is None:
                    source_size = size
                elif size != source_size:
                    raise rejected("frame_size_changed", f"{source_size} -> {size}")
                frames.append(_fit_height(gray, config.analysis_height_px))
                times.append(float(frame.time))
    except av.FFmpegError as exc:
        raise rejected("unreadable_video", f"{source.name}: {exc.strerror}") from exc

    if source_size is None or len(frames) < 2:
        raise rejected("too_few_frames", source.name)
    time_s = np.asarray(times, dtype=float)
    time_s -= time_s[0]
    if np.any(np.diff(time_s) <= 0.0):
        raise rejected("timestamps_not_increasing", source.name)
    video = DecodedVideo(
        source_path=source,
        frames=np.stack(frames),
        time_s=time_s,
        source_width_px=source_size[0],
        source_height_px=source_size[1],
        n_expected_frames=expected,
    )
    if video.duration_s < config.min_duration_s:
        raise rejected("too_short", f"{video.duration_s:.2f} s < {config.min_duration_s:.2f} s")
    if video.fps_effective < config.min_fps:
        raise rejected(
            "frame_rate_too_low", f"{video.fps_effective:.2f} fps < {config.min_fps:.2f} fps"
        )
    return video


def _upright_gray(frame: av.VideoFrame) -> np.ndarray:
    gray = frame.to_ndarray(format="gray")
    quarter_turns = round(frame.rotation / 90) % 4
    return np.ascontiguousarray(np.rot90(gray, quarter_turns)) if quarter_turns else gray


def _fit_height(gray: np.ndarray, height_px: int) -> np.ndarray:
    height, width = gray.shape
    if height <= height_px:
        return gray
    size = (max(1, round(width * height_px / height)), height_px)
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
