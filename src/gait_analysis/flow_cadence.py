"""光流步頻：從腿部像素的移動量步頻，完全不使用關節點。

正面或背面走路時，左右腳輪流在畫面中上下移動。因此：

- 左半邊與右半邊的垂直移動差，每跨一步（同一腳到同一腳）重複一次；
- 腿部整體的移動量，每走一步（左腳到右腳）重複一次。

同一個步頻必須分別解釋這兩個訊號，用來避免把步頻算成一半或兩倍，也排除雙腳
同時上下這類有週期但不是走路的動作。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np
from scipy.signal import lombscargle

from .config_checks import require_open_fraction, require_positive
from .errors import StageName
from .person_region import PersonRegionConfig, PersonRegions, find_moving_person
from .video import DecodedVideo, VideoDecodeError

FlowStatus = Literal["ok", "rejected"]
DisPreset = Literal["ultrafast", "fast", "medium"]

REASON_NO_MOVING_PERSON = "no_moving_person"
REASON_NO_PERIODICITY = "no_periodicity"
REASON_SEARCH_LIMIT = "cadence_at_search_limit"

FLAG_FRAMES_DROPPED = "frames_dropped"
FLAG_FRAME_COUNT_UNKNOWN = "expected_frame_count_unknown"
FLAG_TIMESTAMP_GAP = "timestamp_gap"
FLAG_PERSON_PARTLY_MISSING = "person_partly_missing"
FLAG_MULTIPLE_REGIONS = "multiple_moving_regions"
FLAG_VIEW_UNKNOWN = "view_unknown"
FLAG_VIEW_OUT_OF_SCOPE = "view_outside_validated_scope"

_DIS_PRESETS = {
    "ultrafast": cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST,
    "fast": cv2.DISOPTICAL_FLOW_PRESET_FAST,
    "medium": cv2.DISOPTICAL_FLOW_PRESET_MEDIUM,
}


@dataclass(frozen=True)
class FlowCadenceConfig:
    """光流步頻的全部參數。

    ``min_periodicity`` 是兩個訊號可解釋變異比例的平均下限；
    ``min_signal_periodicity`` 是每個訊號各自的下限，避免只靠其中一個就通過。
    """

    person: PersonRegionConfig = field(default_factory=PersonRegionConfig)
    dis_preset: DisPreset = "medium"
    window_margin_frac: float = 0.15
    leg_top_frac: float = 0.55
    trend_degree: int = 2
    min_person_frac: float = 0.6
    max_rival_frac: float = 0.2
    max_gap_s: float = 0.25
    min_cadence_steps_min: float = 48.0
    max_cadence_steps_min: float = 240.0
    cadence_resolution_steps_min: float = 0.25
    min_periodicity: float = 0.25
    min_signal_periodicity: float = 0.10

    def __post_init__(self) -> None:
        if self.dis_preset not in _DIS_PRESETS:
            raise ValueError(f"unknown dis_preset: {self.dis_preset}")
        require_open_fraction(
            self,
            "window_margin_frac",
            "leg_top_frac",
            "min_person_frac",
            "max_rival_frac",
            "min_periodicity",
            "min_signal_periodicity",
        )
        require_positive(
            self,
            "max_gap_s",
            "min_cadence_steps_min",
            "max_cadence_steps_min",
            "cadence_resolution_steps_min",
        )
        if self.trend_degree < 0:
            raise ValueError("trend_degree must not be negative")
        if self.min_cadence_steps_min >= self.max_cadence_steps_min:
            raise ValueError("min_cadence_steps_min must be below max_cadence_steps_min")


@dataclass(frozen=True)
class FlowCadence:
    """光流步頻結果；拒絕時 ``cadence_steps_min`` 為 None，並附階段與原因。

    ``periodicity`` 是最佳步頻可解釋的訊號變異比例（0 到 1）。步頻只和時間有關，
    不需要像素與公尺的換算，所以 ``calibration_status`` 固定為 ``not_applicable``。
    """

    status: FlowStatus
    cadence_steps_min: float | None = None
    rejected_stage: StageName | None = None
    reason: str | None = None
    detail: str | None = None
    periodicity: float | None = None
    view: str = "unknown"
    n_expected_frames: int | None = None
    n_decoded_frames: int = 0
    n_person_frames: int | None = None
    n_flow_pairs: int | None = None
    duration_s: float | None = None
    fps_effective: float | None = None
    max_gap_s: float | None = None
    source_width_px: int | None = None
    source_height_px: int | None = None
    flags: tuple[str, ...] = ()
    calibration_status: str = "not_applicable"


@dataclass(frozen=True, eq=False)
class _LegMotion:
    """每對相鄰影格的左右腿垂直速度差與腿部移動量，單位為身高／秒。"""

    time_s: np.ndarray
    alternating: np.ndarray
    activity: np.ndarray


@dataclass(frozen=True)
class _CadenceFit:
    cadence_steps_min: float
    stride_periodicity: float
    step_periodicity: float
    at_search_limit: bool

    @property
    def periodicity(self) -> float:
        return (self.stride_periodicity + self.step_periodicity) / 2.0


def rejected_decode(error: VideoDecodeError, view: str) -> FlowCadence:
    """把解碼階段的拒絕轉成同一種結果格式。"""

    return FlowCadence(
        status="rejected",
        rejected_stage=error.stage,
        reason=error.code,
        detail=error.detail,
        view=view,
        n_expected_frames=error.n_expected_frames,
        n_decoded_frames=error.n_decoded_frames,
    )


def measure_flow_cadence(
    video: DecodedVideo, config: FlowCadenceConfig, *, view: str = "unknown"
) -> FlowCadence:
    regions = find_moving_person(video.frames, config.person)
    motion = None
    fit = None
    if regions is None or regions.n_found < config.min_person_frac * video.n_frames:
        reason = REASON_NO_MOVING_PERSON
    else:
        motion = _leg_motion(video, regions, config)
        fit = _best_cadence(motion, config) if motion.time_s.size > config.trend_degree else None
        reason = _rejection_reason(fit, config)
    return FlowCadence(
        status="ok" if reason is None else "rejected",
        cadence_steps_min=fit.cadence_steps_min if fit and reason is None else None,
        rejected_stage=None if reason is None else "flow",
        reason=reason,
        periodicity=None if fit is None else fit.periodicity,
        view=view,
        n_expected_frames=video.n_expected_frames,
        n_decoded_frames=video.n_frames,
        n_person_frames=0 if regions is None else regions.n_found,
        n_flow_pairs=0 if motion is None else int(motion.time_s.size),
        duration_s=video.duration_s,
        fps_effective=video.fps_effective,
        max_gap_s=video.max_gap_s,
        source_width_px=video.source_width_px,
        source_height_px=video.source_height_px,
        flags=_flags(video, regions, view, config),
    )


def _rejection_reason(fit: _CadenceFit | None, config: FlowCadenceConfig) -> str | None:
    if fit is None:
        return REASON_NO_MOVING_PERSON
    if fit.at_search_limit:
        return REASON_SEARCH_LIMIT
    weakest = min(fit.stride_periodicity, fit.step_periodicity)
    if fit.periodicity < config.min_periodicity or weakest < config.min_signal_periodicity:
        return REASON_NO_PERIODICITY
    return None


def _leg_motion(
    video: DecodedVideo, regions: PersonRegions, config: FlowCadenceConfig
) -> _LegMotion:
    flow_method = cv2.DISOpticalFlow_create(_DIS_PRESETS[config.dis_preset])
    columns = np.arange(video.frames.shape[2])
    samples: list[tuple[float, float, float]] = []
    for index in range(video.n_frames - 1):
        if not (regions.found[index] and regions.found[index + 1]):
            continue
        height = regions.height_px[index]
        window = _person_window(
            regions.masks[index], margin_px=int(config.window_margin_frac * height)
        )
        first, second = (np.ascontiguousarray(video.frames[i][window]) for i in (index, index + 1))
        flow = flow_method.calc(first, second, None)
        legs = regions.masks[index][window].copy()
        leg_top = regions.top_px[index] + config.leg_top_frac * height
        legs[: max(0, int(leg_top) - window[0].start)] = False
        on_left = columns[window[1]] < regions.centre_x_px[index]
        left, right = legs & on_left, legs & ~on_left
        if not left.any() or not right.any():
            continue
        dt = video.time_s[index + 1] - video.time_s[index]
        speed = flow / (height * dt)
        vertical = speed[..., 1]
        relative = speed[legs] - speed[legs].mean(axis=0)
        samples.append(
            (
                float(video.time_s[index] + dt / 2.0),
                float(vertical[left].mean() - vertical[right].mean()),
                float(np.linalg.norm(relative, axis=1).mean()),
            )
        )
    time_s, alternating, activity = np.asarray(samples, dtype=float).reshape(-1, 3).T
    return _LegMotion(time_s=time_s, alternating=alternating, activity=activity)


def _person_window(mask: np.ndarray, *, margin_px: int) -> tuple[slice, slice]:
    """只在人的附近算光流：背景與結果無關，也省下大部分時間。"""

    margin = max(16, margin_px)  # DIS 需要足夠大的影像才能建立金字塔。
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return (
        slice(max(0, int(rows[0]) - margin), int(rows[-1]) + margin + 1),
        slice(max(0, int(columns[0]) - margin), int(columns[-1]) + margin + 1),
    )


def _best_cadence(motion: _LegMotion, config: FlowCadenceConfig) -> _CadenceFit:
    cadences = np.arange(
        config.min_cadence_steps_min,
        config.max_cadence_steps_min + config.cadence_resolution_steps_min / 2.0,
        config.cadence_resolution_steps_min,
    )
    step_rad_s = 2.0 * np.pi * cadences / 60.0
    stride = _explained_fraction(
        motion.time_s, motion.alternating, step_rad_s / 2.0, config.trend_degree
    )
    step = _explained_fraction(motion.time_s, motion.activity, step_rad_s, config.trend_degree)
    best = int(np.argmax(stride + step))
    return _CadenceFit(
        cadence_steps_min=float(cadences[best]),
        stride_periodicity=float(stride[best]),
        step_periodicity=float(step[best]),
        at_search_limit=best in (0, cadences.size - 1),
    )


def _explained_fraction(
    time_s: np.ndarray, values: np.ndarray, angular_rad_s: np.ndarray, trend_degree: int
) -> np.ndarray:
    """各頻率可解釋的變異比例；直接用實際時間，不需要重新取樣。"""

    trend = np.polynomial.Polynomial.fit(time_s, values, deg=trend_degree)
    detrended = values - trend(time_s)
    if float(np.dot(detrended, detrended)) <= 1e-12:
        return np.zeros_like(angular_rad_s)
    return lombscargle(time_s, detrended, angular_rad_s, normalize=True, floating_mean=True)


def _flags(
    video: DecodedVideo, regions: PersonRegions | None, view: str, config: FlowCadenceConfig
) -> tuple[str, ...]:
    n_found = 0 if regions is None else regions.n_found
    n_rival = 0 if regions is None else int(np.count_nonzero(regions.has_rival))
    expected = video.n_expected_frames
    checks = (
        (FLAG_FRAME_COUNT_UNKNOWN, expected is None),
        (FLAG_FRAMES_DROPPED, expected is not None and video.n_frames < expected),
        (FLAG_TIMESTAMP_GAP, video.max_gap_s > config.max_gap_s),
        (FLAG_PERSON_PARTLY_MISSING, 0 < n_found < video.n_frames),
        (FLAG_MULTIPLE_REGIONS, n_rival > config.max_rival_frac * max(1, n_found)),
        (FLAG_VIEW_UNKNOWN, view == "unknown"),
        (FLAG_VIEW_OUT_OF_SCOPE, view not in ("unknown", "frontal")),
    )
    return tuple(name for name, raised in checks if raised)
