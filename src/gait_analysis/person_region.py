"""找出畫面中移動的人：只看像素變化，不使用關節點或人體模型。

適用於相機固定、畫面中只有一個人在走的影片。它分不出「人」和「其他會動的東西」，
因此不能用來判斷畫面裡有沒有人類。
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config_checks import require_odd, require_open_fraction, require_positive


@dataclass(frozen=True)
class PersonRegionConfig:
    """以中位數背景找前景，再要求前景真的在動。

    人只出現在部分影格時，背景會留下人的殘影；殘影和背景不同，但相鄰影格之間
    不會變化，所以用 ``min_moving_frac`` 排除。
    """

    background_samples: int = 31
    noise_sd_multiplier: float = 4.0
    min_difference_levels: float = 10.0
    min_area_frac: float = 0.004
    min_moving_frac: float = 0.02
    motion_reach_frames: int = 3
    rival_moving_frac: float = 0.4
    blur_px: int = 5
    closing_px: int = 9
    smoothing_frames: int = 9

    def __post_init__(self) -> None:
        require_positive(self, "noise_sd_multiplier", "min_difference_levels")
        require_open_fraction(self, "min_area_frac", "min_moving_frac", "rival_moving_frac")
        require_odd(self, "blur_px", "closing_px", "smoothing_frames")
        if self.background_samples < 3:
            raise ValueError("background_samples must be at least 3")
        if self.motion_reach_frames < 1:
            raise ValueError("motion_reach_frames must be at least 1")


@dataclass(frozen=True, eq=False)
class PersonRegions:
    """每格的人體前景與平滑後的外框；沒找到人的影格，外框由相鄰影格內插。

    ``found`` 標記該格是否真的找到人，內插的外框不得當成觀測值。
    ``has_rival`` 標記該格另有左右分開、同樣在動的區域。
    """

    masks: np.ndarray
    found: np.ndarray
    has_rival: np.ndarray
    top_px: np.ndarray
    bottom_px: np.ndarray
    centre_x_px: np.ndarray

    @property
    def n_found(self) -> int:
        return int(np.count_nonzero(self.found))

    @property
    def height_px(self) -> np.ndarray:
        return self.bottom_px - self.top_px


@dataclass(frozen=True, eq=False)
class _Detection:
    mask: np.ndarray
    top_px: float
    bottom_px: float
    centre_x_px: float
    has_rival: bool


def find_moving_person(frames: np.ndarray, config: PersonRegionConfig) -> PersonRegions | None:
    """回傳每格中變化最多的移動前景；整段都沒有時回傳 None。"""

    n_frames = frames.shape[0]
    picks = np.unique(
        np.linspace(0, n_frames - 1, min(config.background_samples, n_frames)).astype(int)
    )
    reach = config.motion_reach_frames
    background = _blur(np.median(frames[picks], axis=0), config)
    detections: list[_Detection | None] = []
    for index in range(n_frames):
        # 前後各看幾格；頭尾改用最近的完整區間，避免動作量被低估。
        before = min(max(0, index - reach), max(0, n_frames - 1 - 2 * reach))
        after = min(n_frames - 1, before + 2 * reach)
        frame = _blur(frames[index], config)
        moving = _blur(frames[after], config) - _blur(frames[before], config)
        detections.append(_detect(frame - background, moving, config))

    observed = np.array([detection is not None for detection in detections])
    if not observed.any():
        return None
    masks = np.zeros(frames.shape, dtype=bool)
    has_rival = np.zeros(n_frames, dtype=bool)
    boxes = np.full((n_frames, 3), np.nan)
    for index, detection in enumerate(detections):
        if detection is None:
            continue
        masks[index] = detection.mask
        has_rival[index] = detection.has_rival
        boxes[index] = (detection.top_px, detection.bottom_px, detection.centre_x_px)
    top, bottom, centre = (
        _smooth(boxes[:, column], observed, config.smoothing_frames) for column in range(3)
    )
    return PersonRegions(
        masks=masks,
        found=observed,
        has_rival=has_rival,
        top_px=top,
        bottom_px=bottom,
        centre_x_px=centre,
    )


def _blur(image: np.ndarray, config: PersonRegionConfig) -> np.ndarray:
    size = (config.blur_px, config.blur_px)
    return cv2.GaussianBlur(image.astype(np.float32), size, 0)


def _exceeds_noise(difference: np.ndarray, config: PersonRegionConfig) -> np.ndarray:
    magnitude = np.abs(difference)
    noise_sd = 1.4826 * float(np.median(magnitude))
    return magnitude > config.min_difference_levels + config.noise_sd_multiplier * noise_sd


def _detect(
    from_background: np.ndarray, between_frames: np.ndarray, config: PersonRegionConfig
) -> _Detection | None:
    kernel = np.ones((config.closing_px, config.closing_px), np.uint8)
    foreground = cv2.morphologyEx(
        _exceeds_noise(from_background, config).astype(np.uint8), cv2.MORPH_CLOSE, kernel
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground)
    moving_px = np.bincount(labels[_exceeds_noise(between_frames, config)], minlength=count)
    moving_px[0] = 0
    label = int(np.argmax(moving_px))
    area = stats[label, cv2.CC_STAT_AREA]
    if (
        moving_px[label] < config.min_moving_frac * area
        or moving_px[label] == 0
        or area < config.min_area_frac * foreground.size
    ):
        return None
    mask = labels == label
    top, height = int(stats[label, cv2.CC_STAT_TOP]), int(stats[label, cv2.CC_STAT_HEIGHT])
    # 中線取上半身，避免抬腳時中線跟著腿移動。
    _, columns = np.nonzero(mask[top : top + max(1, height // 2)])
    left = stats[:, cv2.CC_STAT_LEFT]
    right = left + stats[:, cv2.CC_STAT_WIDTH]
    beside = (right <= left[label]) | (left >= right[label])
    rivals = beside & (moving_px > config.rival_moving_frac * moving_px[label])
    return _Detection(
        mask=mask,
        top_px=float(top),
        bottom_px=float(top + height),
        centre_x_px=float(np.median(columns)),
        has_rival=bool(rivals[1:].any()),
    )


def _smooth(values: np.ndarray, observed: np.ndarray, window: int) -> np.ndarray:
    index = np.arange(values.size)
    filled = np.interp(index, index[observed], values[observed])
    padded = np.pad(filled, window // 2, mode="edge")
    return np.median(np.lib.stride_tricks.sliding_window_view(padded, window), axis=1)
