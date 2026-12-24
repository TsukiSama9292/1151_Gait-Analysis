"""影片讀寫：來源影片進，影格與實際時間戳記出；不假設影格間隔固定。"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Literal

import av
import cv2
import numpy as np

from .capture_clock import RealTimeMap
from .config_checks import require_positive
from .degradation import WORKING_HEIGHT_PX
from .errors import StageError

PixelFormat = Literal["bgr24", "gray"]

_TIME_TOLERANCE_S = 1e-6
# 片段的結束時間加上它，才會包含正好在結束時間的那一格；所有流程都要用同一個值。
SPAN_END_MARGIN_S = 10 * _TIME_TOLERANCE_S
_WRITE_TIME_BASE = Fraction(1, 90_000)


@dataclass(frozen=True)
class VideoDecodeConfig:
    """解碼設定。

    影格先縮到 ``working_height_px``（所有模型、劣化與修復共用的尺寸），再縮到
    ``analysis_height_px``，這樣原始影片和劣化影片經過相同的縮放。較小的影格維持原尺寸，
    不放大。``keep_colour`` 會另外保留彩色影格（BGR）。
    """

    working_height_px: int = WORKING_HEIGHT_PX
    analysis_height_px: int = 640
    min_fps: float = 10.0
    min_duration_s: float = 3.0
    keep_colour: bool = False

    def __post_init__(self) -> None:
        require_positive(
            self, "working_height_px", "analysis_height_px", "min_fps", "min_duration_s"
        )


class VideoDecodeError(StageError):
    """影片無法使用；``code`` 供程式判斷，影格數在讀得到時一併保留。"""

    def __init__(
        self,
        code: str,
        detail: str,
        n_decoded_frames: int = 0,
        n_expected_frames: int | None = None,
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
    ``n_expected_frames`` 是容器宣告的影格數；只讀一段時，是該段的封包數；
    沒有宣告時為 None。
    """

    source_path: Path
    frames: np.ndarray
    time_s: np.ndarray
    source_width_px: int
    source_height_px: int
    n_expected_frames: int | None
    colour: np.ndarray | None = None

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


@dataclass(frozen=True, eq=False)
class TimedFrame:
    """一格影像與它的時間。

    ``time_s`` 從讀取範圍的第一格起算；``source_time_s`` 從影片第一格起算。
    ``source_size_px`` 是轉正後、縮小前的（寬, 高）。
    """

    time_s: float
    source_time_s: float
    image: np.ndarray
    source_size_px: tuple[int, int]


def read_frames(
    path: str | Path,
    *,
    pixel_format: PixelFormat = "bgr24",
    height_px: int | None = None,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Iterator[TimedFrame]:
    """依序讀出 [start_s, end_s) 的影格；時間範圍以影片第一格為 0 秒。

    超過 ``height_px`` 的影格會等比例縮小，較小的維持原尺寸。無法讀取時丟出
    ``VideoDecodeError``。
    """

    source = Path(path)
    if not source.is_file():
        raise VideoDecodeError("video_not_found", source.name)
    if start_s < 0.0 or (end_s is not None and end_s <= start_s):
        raise ValueError("time range must satisfy 0 <= start_s < end_s")
    stop_s = math.inf if end_s is None else end_s
    size: tuple[int, int] | None = None
    origin_s: float | None = None
    offset_s: float | None = None
    previous_s = -math.inf
    count = 0
    try:
        with av.open(str(source)) as container:
            if not container.streams.video:
                raise VideoDecodeError("no_video_stream", source.name)
            stream = container.streams.video[0]
            stream.codec_context.thread_type = "AUTO"
            for frame in container.decode(stream):
                if frame.time is None:
                    raise VideoDecodeError("missing_timestamp", source.name, count)
                # 先查尺寸：接起來的片段常同時重設時間，尺寸改變才是根本原因。
                if size is None:
                    size = (frame.height, frame.width)
                elif (frame.height, frame.width) != size:
                    raise VideoDecodeError(
                        "frame_size_changed", f"{size} -> {(frame.height, frame.width)}", count
                    )
                origin_s = float(frame.time) if origin_s is None else origin_s
                time_s = float(frame.time) - origin_s
                if time_s <= previous_s:
                    raise VideoDecodeError("timestamps_not_increasing", source.name, count)
                previous_s = time_s
                if time_s < start_s - _TIME_TOLERANCE_S:
                    continue
                if time_s >= stop_s - _TIME_TOLERANCE_S:
                    break
                image = _upright(frame, pixel_format)
                offset_s = time_s if offset_s is None else offset_s
                count += 1
                yield TimedFrame(
                    time_s=time_s - offset_s,
                    source_time_s=time_s,
                    image=_fit_height(image, height_px),
                    source_size_px=(image.shape[1], image.shape[0]),
                )
    except av.FFmpegError as exc:
        raise VideoDecodeError("unreadable_video", f"{source.name}: {exc.strerror}", count) from exc
    if count == 0:
        raise VideoDecodeError("no_frames_in_range", source.name)


def write_lossless_video(path: str | Path, frames: Iterable[tuple[float, np.ndarray]]) -> None:
    """依（時間, BGR 影格）寫出無損影片，保留每格時間；不改變像素值。"""

    source = iter(frames)
    first = next(source, None)
    if first is None:
        raise ValueError("cannot write a video without frames")
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264rgb", rate=30, options={"qp": "0"})
        codec = stream.codec_context
        stream.time_base = codec.time_base = _WRITE_TIME_BASE
        codec.height, codec.width, codec.pix_fmt = *first[1].shape[:2], "bgr24"
        for time_s, image in itertools.chain([first], source):
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts = round(time_s / _WRITE_TIME_BASE)
            frame.time_base = _WRITE_TIME_BASE
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def decode_video(
    path: str | Path,
    config: VideoDecodeConfig,
    *,
    start_s: float = 0.0,
    end_s: float | None = None,
    clock: RealTimeMap | None = None,
) -> DecodedVideo:
    """讀取影片的灰階影格；無法使用時丟出 ``VideoDecodeError``。

    ``start_s``、``end_s`` 是影片時間，兩端的影格都包含。有 ``clock`` 時，影格時間換成
    真實秒數，長度與影格率的檢查也以真實秒數為準。
    """

    source = Path(path)
    stop_s = None if end_s is None else end_s + SPAN_END_MARGIN_S
    whole = start_s == 0.0 and end_s is None
    expected = (
        declared_frame_count(source) if whole else expected_frames_in_range(source, start_s, stop_s)
    )
    try:
        frames = list(
            read_frames(
                source,
                pixel_format="bgr24" if config.keep_colour else "gray",
                height_px=config.working_height_px,
                start_s=start_s,
                end_s=stop_s,
            )
        )
        video = assemble_video(source, frames, config, clock=clock, n_expected_frames=expected)
    except VideoDecodeError as exc:
        exc.n_expected_frames = expected
        raise
    return video


def assemble_video(
    source: Path,
    frames: Sequence[TimedFrame],
    config: VideoDecodeConfig,
    *,
    clock: RealTimeMap | None = None,
    n_expected_frames: int | None = None,
) -> DecodedVideo:
    """由影格組成分析用的影片；影格可以先經過劣化或修復。太短或太慢時丟出錯誤。"""

    if len(frames) < 2:
        raise VideoDecodeError("too_few_frames", source.name, len(frames))
    images = np.stack([_fit_height(frame.image, config.analysis_height_px) for frame in frames])
    time_s = np.array([frame.source_time_s for frame in frames])
    time_s = time_s if clock is None else clock.to_real(time_s)
    video = DecodedVideo(
        source_path=source,
        frames=(
            np.stack([cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in images])
            if images.ndim == 4
            else images
        ),
        colour=images if config.keep_colour else None,
        time_s=time_s - time_s[0],
        source_width_px=frames[0].source_size_px[0],
        source_height_px=frames[0].source_size_px[1],
        n_expected_frames=n_expected_frames,
    )
    if video.duration_s < config.min_duration_s:
        raise VideoDecodeError(
            "too_short",
            f"{video.duration_s:.2f} s < {config.min_duration_s:.2f} s",
            video.n_frames,
        )
    if video.fps_effective < config.min_fps:
        raise VideoDecodeError(
            "frame_rate_too_low",
            f"{video.fps_effective:.2f} fps < {config.min_fps:.2f} fps",
            video.n_frames,
        )
    return video


def declared_frame_count(path: str | Path) -> int | None:
    """容器宣告的影格數；沒有宣告或讀不到時為 None，原因由 ``read_frames`` 回報。"""

    try:
        with av.open(str(path)) as container:
            return int(container.streams.video[0].frames) or None
    except (av.FFmpegError, IndexError, OSError):
        return None


def expected_frames_in_range(path: Path, start_s: float, stop_s: float | None) -> int | None:
    """時間範圍 [start_s, stop_s) 內應有的影格數（封包數，不解碼）；讀不到時為 None。"""

    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            times = [
                float(p.pts * p.time_base) for p in container.demux(stream) if p.pts is not None
            ]
    except (av.FFmpegError, IndexError, OSError):
        return None
    if not times:
        return None
    first = min(times)
    stop_s = math.inf if stop_s is None else stop_s
    return sum(start_s - _TIME_TOLERANCE_S <= t - first < stop_s - _TIME_TOLERANCE_S for t in times)


def _upright(frame: av.VideoFrame, pixel_format: PixelFormat) -> np.ndarray:
    image = frame.to_ndarray(format=pixel_format)
    quarter_turns = round(frame.rotation / 90) % 4
    return np.ascontiguousarray(np.rot90(image, quarter_turns)) if quarter_turns else image


def _fit_height(image: np.ndarray, height_px: int | None) -> np.ndarray:
    height, width = image.shape[:2]
    if height_px is None or height <= height_px:
        return image
    size = (max(1, round(width * height_px / height)), height_px)
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)
