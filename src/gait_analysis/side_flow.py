"""側面光流步頻：讀資料集提供的光流圖，不需要影片，也不使用關節點。

Health&Gait 的 TVL1 光流圖以色相表示移動方向、以亮度表示移動快慢（原論文說明）。在已看過的
29 人中，每格最亮處都接近 255，看起來是逐格拉滿，所以跨格不能直接比大小。每格都除以軀幹的
亮度，得到「相對於身體前進速度」的腿部動作。

側面走路時，三個訊號都是每走一步重複一次：

- 腿部前後速度的分散程度（一腳著地、一腳往前擺時最大）；
- 腿部區域的左右寬度（兩腳分開時最寬，交會時最窄）；
- 腿部上下移動的快慢。

第二個訊號來自移動區域的形狀，不是單純的速度，解讀時要說明。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from .config_checks import require_odd, require_open_fraction, require_positive
from .errors import StageError
from .flow_cadence import (
    REASON_NO_MOVING_PERSON,
    REASON_NO_PERIODICITY,
    REASON_SEARCH_LIMIT,
    explained_fraction,
)

SideFlowStatus = Literal["ok", "rejected"]

REASON_TOO_FEW_FRAMES = "too_few_person_frames"
FLAG_PERSON_PARTLY_MISSING = "person_partly_missing"
# 時間、腿部前後速度的分散、腿部上下移動；略過第三欄的腿部寬度。
_MOTION_COLUMNS = (0, 1, 3)


@dataclass(frozen=True)
class SideFlowConfig:
    """側面光流步頻的全部參數；長度以光流圖的像素計算，圖高 270 像素。

    ``frame_rate_hz`` 是資料集公布的影格率。``min_periodicity`` 與搜尋範圍沿用正面光流的凍結值。
    ``clip_tail_frac`` 把每個訊號兩端的極端值壓回分位數，避免單格錯誤主導頻譜。
    """

    frame_rate_hz: float = 30.0
    min_moving_brightness: int = 40
    closing_px: int = 9
    min_person_height_px: int = 70
    max_person_height_px: int = 230
    edge_margin_px: int = 2
    torso_top_frac: float = 0.15
    torso_bottom_frac: float = 0.45
    leg_top_frac: float = 0.60
    min_torso_px: int = 30
    min_leg_px: int = 20
    min_person_frames: int = 30
    trend_degree: int = 2
    clip_tail_frac: float = 0.02
    min_cadence_steps_min: float = 48.0
    max_cadence_steps_min: float = 240.0
    cadence_resolution_steps_min: float = 0.25
    min_periodicity: float = 0.15

    def __post_init__(self) -> None:
        require_positive(
            self,
            "frame_rate_hz",
            "min_moving_brightness",
            "min_person_height_px",
            "edge_margin_px",
            "min_torso_px",
            "min_leg_px",
            "min_cadence_steps_min",
            "cadence_resolution_steps_min",
        )
        require_odd(self, "closing_px")
        require_open_fraction(
            self,
            "torso_top_frac",
            "torso_bottom_frac",
            "leg_top_frac",
            "clip_tail_frac",
            "min_periodicity",
        )
        if self.min_person_height_px >= self.max_person_height_px:
            raise ValueError("min_person_height_px must be below max_person_height_px")
        if not self.torso_top_frac < self.torso_bottom_frac <= self.leg_top_frac:
            raise ValueError("the torso must lie above the legs")
        if self.min_cadence_steps_min >= self.max_cadence_steps_min:
            raise ValueError("min_cadence_steps_min must be below max_cadence_steps_min")
        if self.trend_degree < 0 or self.min_person_frames <= self.trend_degree + 1:
            raise ValueError("min_person_frames must exceed the trend coefficients")


@dataclass(frozen=True)
class SideFlowCadence:
    """拒絕時 ``cadence_steps_min`` 為 None 並附原因；步頻只和時間有關，不需要校正。

    ``motion_only_steps_min`` 不使用腿部寬度（形狀），只用兩個速度訊號，套用同樣的拒絕規則。
    """

    status: SideFlowStatus
    cadence_steps_min: float | None
    reason: str | None
    periodicity: float | None
    motion_only_steps_min: float | None
    n_images: int
    n_person_frames: int
    flags: tuple[str, ...] = ()
    calibration_status: str = "not_applicable"


def flow_image_paths(folder: str | Path) -> list[Path]:
    """依影格編號排列；編號必須連續，否則時間無法換算。少數片段從 1 開始編號。"""

    paths = list(Path(folder).glob("*.png"))
    if not all(path.stem.isdecimal() for path in paths):
        raise StageError("health_gait", "flow_image_name_not_a_number")
    paths.sort(key=lambda path: int(path.stem))
    if not paths:
        raise StageError("health_gait", "flow_images_missing")
    numbers = [int(path.stem) for path in paths]
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        raise StageError("health_gait", "flow_images_not_consecutive")
    return paths


def measure_side_flow(
    paths: Sequence[Path], config: SideFlowConfig = SideFlowConfig()
) -> SideFlowCadence:
    """``paths`` 是一段走路的光流圖，每格一張，依時間排列。"""

    signals = leg_signals(paths, config)
    cadence, reason, periodicity = _measure(signals, config)
    motion_only, _, _ = _measure(signals[:, _MOTION_COLUMNS], config)
    return SideFlowCadence(
        status="ok" if reason is None else "rejected",
        cadence_steps_min=cadence,
        reason=reason,
        periodicity=periodicity,
        motion_only_steps_min=motion_only,
        n_images=len(paths),
        n_person_frames=len(signals),
        flags=_flags(signals[:, 0], config),
    )


def leg_signals(paths: Sequence[Path], config: SideFlowConfig = SideFlowConfig()) -> np.ndarray:
    """每列是（秒, 前後速度的分散, 腿部寬度, 上下移動）；找不到完整的人的影格不列出。"""

    samples = []
    for index, path in enumerate(paths):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise StageError("health_gait", "flow_image_unreadable")
        motion = _leg_motion(image, config)
        if motion is not None:
            samples.append((index / config.frame_rate_hz, *motion))
    return np.array(samples).reshape(-1, 4)


def _flags(time_s: np.ndarray, config: SideFlowConfig) -> tuple[str, ...]:
    """人走進與走出畫面的前後不算；中間有任何一格找不到完整的人就標記。"""

    if time_s.size == 0:
        return ()
    n_expected = round((time_s[-1] - time_s[0]) * config.frame_rate_hz) + 1
    return (FLAG_PERSON_PARTLY_MISSING,) if time_s.size < n_expected else ()


def _measure(
    samples: np.ndarray, config: SideFlowConfig
) -> tuple[float | None, str | None, float | None]:
    """步頻、拒絕原因、週期性；``samples`` 第一欄是時間，其餘每欄一個訊號。"""

    fit = _best_cadence(samples, config) if len(samples) >= config.min_person_frames else None
    reason = _rejection_reason(len(samples), fit, config)
    return (
        fit[0] if fit and reason is None else None,
        reason,
        None if fit is None else fit[1],
    )


def _rejection_reason(
    n_samples: int, fit: tuple[float, float] | None, config: SideFlowConfig
) -> str | None:
    if n_samples == 0:
        return REASON_NO_MOVING_PERSON
    if fit is None:
        return REASON_TOO_FEW_FRAMES
    cadence, periodicity = fit
    # 週期性不足時，最大值落在哪裡沒有意義，所以先判斷。
    if periodicity < config.min_periodicity:
        return REASON_NO_PERIODICITY
    if cadence <= config.min_cadence_steps_min or cadence >= config.max_cadence_steps_min:
        return REASON_SEARCH_LIMIT
    return None


def _leg_motion(image: np.ndarray, config: SideFlowConfig) -> tuple[float, float, float] | None:
    """一格的三個訊號；找不到完整的人時為 None。"""

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    brightness = hsv[..., 2].astype(float)
    kernel = np.ones((config.closing_px, config.closing_px), np.uint8)
    moving = cv2.morphologyEx(
        (hsv[..., 2] > config.min_moving_brightness).astype(np.uint8), cv2.MORPH_CLOSE, kernel
    )
    n_regions, labels, stats, _ = cv2.connectedComponentsWithStats(moving)
    if n_regions < 2:
        return None
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    left, top, width, height = stats[largest, : cv2.CC_STAT_AREA]
    margin = config.edge_margin_px
    if left <= margin or left + width >= image.shape[1] - margin:
        return None
    if not config.min_person_height_px <= height <= config.max_person_height_px:
        return None
    person = labels == largest
    rows = np.arange(image.shape[0])[:, None]
    torso = (
        person
        & (rows > top + config.torso_top_frac * height)
        & (rows < top + config.torso_bottom_frac * height)
    )
    legs = person & (rows > top + config.leg_top_frac * height)
    if torso.sum() < config.min_torso_px or legs.sum() < config.min_leg_px:
        return None
    direction_rad = np.deg2rad(hsv[..., 0] * 2.0)  # OpenCV 的色相是角度的一半。
    forward = brightness * np.cos(direction_rad)
    vertical = brightness * np.sin(direction_rad)
    body_speed = float(np.median(np.abs(forward[torso])))
    if body_speed < 1.0:
        return None
    leg_columns = np.nonzero(legs)[1]
    return (
        float(forward[legs].std() / body_speed),
        float(np.percentile(leg_columns, 95) - np.percentile(leg_columns, 5)),
        float(np.abs(vertical[legs]).mean() / body_speed),
    )


def cadence_from_ankle_distance(
    time_s: np.ndarray, distance_px: np.ndarray, config: SideFlowConfig = SideFlowConfig()
) -> tuple[float | None, str | None]:
    """同一套頻譜方法，改用骨架兩腳踝的水平距離；回傳步頻與拒絕原因，其中一個為 None。

    用來檢查光流有沒有讀對：兩者看同一段影片，但一個看像素移動，一個看關節點。
    """

    found = np.isfinite(distance_px)
    return _measure(np.column_stack([time_s[found], distance_px[found]]), config)[:2]


def _best_cadence(samples: np.ndarray, config: SideFlowConfig) -> tuple[float, float]:
    """第一欄是時間，其餘每欄一個訊號；可解釋變異比例的平均最大處就是步頻。"""

    cadences = np.arange(
        config.min_cadence_steps_min,
        config.max_cadence_steps_min + config.cadence_resolution_steps_min / 2.0,
        config.cadence_resolution_steps_min,
    )
    time_s = samples[:, 0]
    explained = np.mean(
        [_explained(time_s, values, cadences, config) for values in samples[:, 1:].T], axis=0
    )
    best = int(np.argmax(explained))
    return float(cadences[best]), float(explained[best])


def _explained(
    time_s: np.ndarray, values: np.ndarray, cadences: np.ndarray, config: SideFlowConfig
) -> np.ndarray:
    trend = np.polynomial.Polynomial.fit(time_s, values, deg=config.trend_degree)
    residual = values - trend(time_s)
    low, high = np.quantile(residual, [config.clip_tail_frac, 1.0 - config.clip_tail_frac])
    return explained_fraction(
        time_s, np.clip(residual, low, high), 2.0 * np.pi * cadences / 60.0, trend_degree=0
    )
