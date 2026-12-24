"""把走路影格依指定條件劣化，交給所有姿態模型與光流量步頻。

同一趟走路、同一種條件，不論由哪個模型讀取或之後怎麼修復，拿到的劣化影格都相同。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import tee
from pathlib import Path
from typing import Any

import numpy as np

from .conditions import CLEAN, CONDITIONS, DEGRADATION_SEED
from .config_checks import require_positive
from .degradation import FROZEN_CONDITIONS, WORKING_HEIGHT_PX, clip_seed, degrade_frames
from .errors import StageError
from .flow_cadence import (
    FlowCadence,
    FlowCadenceConfig,
    measure_flow_cadences,
    rejected_decode,
)
from .flow_methods import FlowMethod
from .image_quality import QualitySummary
from .pose_cadence import PRIMARY_SIGNAL, PoseCadence, PoseCadenceConfig, measure_clip, rejected
from .pose_models import PoseRunner
from .video import (
    SPAN_END_MARGIN_S,
    TimedFrame,
    VideoDecodeConfig,
    VideoDecodeError,
    assemble_video,
    expected_frames_in_range,
    read_frames,
)
from .video_poses import VideoPoses
from .walker import ClipSpan, WalkerConfig, select_walker

# 依序讀入劣化影格，輸出相同數量與尺寸的修復影格。
Restorer = Callable[[Iterable[np.ndarray]], Iterator[np.ndarray]]

_LEG_JOINTS = ("LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle")
# SSIM 的視窗是 11 像素，更小的範圍沒有意義。
_MIN_BOX_PX = 11


@dataclass(frozen=True)
class TreatmentConfig:
    """``seed`` 和影片名稱、條件、起點一起決定雜訊。``quality_every`` 是每幾格算一次品質。

    ``walker`` 用來在原始影片的姿態檔中找走路的人，只為了決定腿部範圍。
    """

    condition: str
    seed: int = DEGRADATION_SEED
    height_px: int = WORKING_HEIGHT_PX
    quality_every: int = 10
    leg_margin_frac: float = 0.15
    walker: WalkerConfig = WalkerConfig()

    def __post_init__(self) -> None:
        if self.condition not in CONDITIONS:
            raise ValueError(f"unknown condition: {self.condition}")
        require_positive(self, "height_px", "quality_every", "leg_margin_frac")


@dataclass(frozen=True)
class MeasurementConfig:
    """量步頻的設定；所有條件必須相同才能比較。"""

    flow: FlowCadenceConfig
    decode: VideoDecodeConfig = VideoDecodeConfig(keep_colour=True)
    pose_cadence: PoseCadenceConfig = PoseCadenceConfig()


@dataclass(frozen=True)
class ClipQuality:
    """和原始影格比較的影像品質；沒有量時附原因。"""

    full_frame: Mapping[str, Any] | None = None
    legs: Mapping[str, Any] | None = None
    reason: str | None = None


@dataclass(frozen=True)
class TreatedClip:
    """``pose`` 是各姿態模型的腳踝步頻。

    ``n_frames_not_restored`` 是修復方法原樣輸出的格數，例如看不出模糊；沒有修復時為 None。
    """

    span: ClipSpan
    n_frames: int
    n_frames_not_restored: int | None
    quality: ClipQuality
    flow: FlowCadence
    pose: Mapping[str, PoseCadence]


def treated_frames(
    video: Path, span: ClipSpan, config: TreatmentConfig, restore: Restorer | None = None
) -> Iterator[tuple[TimedFrame, TimedFrame, bool]]:
    """逐格輸出（原始影格, 劣化並修復後的影格, 修復是否改變了影格）。

    時間與尺寸相同，兩端的影格都包含；沒有修復時第三項為 False。
    """

    source = read_frames(
        video,
        height_px=config.height_px,
        start_s=span.start_s,
        end_s=span.end_s + SPAN_END_MARGIN_S,
    )
    kept, inputs = tee(source)
    images = (frame.image for frame in inputs)
    if config.condition != CLEAN:
        images = degrade_frames(
            images,
            FROZEN_CONDITIONS[config.condition],
            seed=clip_seed(config.seed, config.condition, video.name, span.start_s),
        )
    if restore is None:
        for frame, image in zip(kept, images, strict=True):
            yield frame, replace(frame, image=image), False
        return
    unrestored, images = tee(images)
    for frame, before, image in zip(kept, unrestored, restore(images), strict=True):
        yield frame, replace(frame, image=image), not np.array_equal(before, image)


def measure_treated_video(
    video: Path,
    spans: Sequence[ClipSpan],
    clean_poses: VideoPoses,
    treatment: TreatmentConfig,
    measurement: MeasurementConfig,
    runners: Mapping[str, PoseRunner],
    flow: FlowMethod,
    restore: Restorer | None = None,
) -> tuple[list[TreatedClip], dict[str, VideoPoses]]:
    """量一支影片的每趟走路；回傳結果與各模型的姿態檔。

    讀不到的走路算被拒絕；整支都讀不到時沒有姿態檔。
    """

    collectors = {name: runner.collector() for name, runner in runners.items()}
    partial = []
    for span in spans:
        meter = _QualityMeter(clean_poses, span, treatment)
        frames: list[TimedFrame] = []
        failure, n_restored = None, 0
        expected = expected_frames_in_range(video, span.start_s, span.end_s + SPAN_END_MARGIN_S)
        try:
            for index, (before, after, restored) in enumerate(
                treated_frames(video, span, treatment, restore)
            ):
                meter.add(index, before.image, after.image)
                for collector in collectors.values():
                    collector.add(after)
                frames.append(after)
                n_restored += restored
            decoded = assemble_video(
                video, frames, measurement.decode, clock=span.clock, n_expected_frames=expected
            )
            (result,) = measure_flow_cadences(decoded, (measurement.flow,), flow, view="frontal")
        except VideoDecodeError as exc:
            exc.n_expected_frames, failure = expected, exc
            result = rejected_decode(exc, "frontal")
        n_kept = None if restore is None else len(frames) - n_restored
        partial.append((span, len(frames), n_kept, meter.summary(), result, failure))
    any_frames = any(n_frames for _, n_frames, *_ in partial)
    poses = {name: c.finish() for name, c in collectors.items()} if any_frames else {}
    clips = [
        TreatedClip(
            span,
            n_frames,
            n_kept,
            quality,
            result,
            {
                # 第一個結果是主要的關節點（腳踝）。
                name: measure_clip(poses[name], span, measurement.pose_cadence)[0]
                if failure is None
                else rejected(PRIMARY_SIGNAL, failure)
                for name in runners
            },
        )
        for span, n_frames, n_kept, quality, result, failure in partial
    ]
    return clips, poses


class _QualityMeter:
    """整張影格與腿部範圍的品質；腿部位置來自原始影片的骨架，和劣化無關。"""

    def __init__(self, clean_poses: VideoPoses, span: ClipSpan, config: TreatmentConfig) -> None:
        self._config = config
        self._full, self._leg = QualitySummary(), QualitySummary()
        self._legs: np.ndarray | None = None
        self._reason: str | None = None
        try:
            walker = select_walker(
                clean_poses,
                config.walker,
                start_s=span.start_s,
                end_s=span.end_s,
                clock=span.clock,
            )
        except StageError as exc:
            self._reason = exc.reason
            return
        columns = [walker.keypoint_names.index(name) for name in _LEG_JOINTS]
        self._legs = walker.keypoints_px[:, columns] / clean_poses.frame_height_px

    def add(self, index: int, clean: np.ndarray, treated: np.ndarray) -> None:
        if index % self._config.quality_every:
            return
        self._full.add(clean, treated)
        box = self._leg_box(index, clean.shape)
        if box is not None:
            self._leg.add(clean[box], treated[box])

    def summary(self) -> ClipQuality:
        legs = None if self._legs is None else self._leg.as_dict()
        return ClipQuality(self._full.as_dict(), legs, self._reason)

    def _leg_box(self, index: int, shape: tuple[int, ...]) -> tuple[slice, slice] | None:
        if self._legs is None:
            return None
        if index >= len(self._legs):
            raise StageError("quality", "video and clean poses have different frames")
        points = self._legs[index] * shape[0]
        if not np.isfinite(points).all():
            return None
        low, high = points.min(axis=0), points.max(axis=0)
        margin = self._config.leg_margin_frac * (high[1] - low[1])
        x0, y0 = np.maximum(low - margin, 0).astype(int)
        x1, y1 = np.minimum(high + margin + 1, shape[1::-1]).astype(int)
        return (slice(y0, y1), slice(x0, x1)) if min(x1 - x0, y1 - y0) >= _MIN_BOX_PX else None
