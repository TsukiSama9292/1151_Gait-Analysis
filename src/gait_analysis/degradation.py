"""影像劣化：把乾淨影格變成有雜訊、太暗或動態模糊的影格。

- 雜訊（noise）：在 8 位元像素值上加高斯雜訊，``amount`` 是標準差。這是去噪文獻
  的標準設定，方便比較。
- 太暗（dark）：先回到線性光，減少曝光，加上光子雜訊與讀出雜訊，再轉回顯示值並
  量化成 8 位元。``amount`` 是加入雜訊前，顯示亮度減少的比例，0.60 表示只剩 40%。
  很暗的地方，雜訊低於零的部分會被截掉，所以平均亮度會比這個比例略高。
- 動態模糊（blur）：相機在曝光期間晃動，在線性光中沿一條線平均。``amount`` 是影格
  高 960 像素時的晃動長度（像素），其他高度等比例縮放；方向每格隨機。
  只沿人物動作模糊的做法試過，每格位移太小，畫面幾乎看不出變化，因此不採用。

三種都不改變影格數與尺寸；``amount`` 為 0 時回傳原圖。
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal, get_args

import cv2
import numpy as np

from .config_checks import require_positive
from .stress import derive_seed

DegradationKind = Literal["noise", "dark", "blur"]

# 所有姿態、光流與修復比較共用的影格高度（規格 D3）。
WORKING_HEIGHT_PX = 960
# 顯示值與線性光之間的次方；劣化與修復使用同一個數值。
DISPLAY_GAMMA = 2.2


@dataclass(frozen=True)
class DegradationConfig:
    kind: DegradationKind
    amount: float
    gamma: float = DISPLAY_GAMMA
    shot_noise: float = 0.0005
    read_noise: float = 0.001
    blur_reference_height_px: int = WORKING_HEIGHT_PX

    def __post_init__(self) -> None:
        if self.kind not in get_args(DegradationKind):
            raise ValueError(f"unknown degradation kind: {self.kind}")
        if not math.isfinite(self.amount) or self.amount < 0.0:
            raise ValueError("amount must be finite and non-negative")
        if self.kind == "dark" and self.amount >= 1.0:
            raise ValueError("dark amount must be below 1")
        require_positive(self, "gamma", "shot_noise", "read_noise", "blur_reference_height_px")


# 2026-12-24 凍結：只依影像品質決定，之後不因步頻結果更改。
FROZEN_CONDITIONS: dict[str, DegradationConfig] = {
    "noise-moderate": DegradationConfig("noise", 25.0),
    "noise-severe": DegradationConfig("noise", 50.0),
    "dark-moderate": DegradationConfig("dark", 0.60),
    "dark-severe": DegradationConfig("dark", 0.85),
    "blur-moderate": DegradationConfig("blur", 9.0),
    "blur-severe": DegradationConfig("blur", 21.0),
}


def clip_seed(seed: int, condition: str, video_name: str, start_s: float) -> int:
    """每段影片、每種條件各有一組固定的雜訊；所有指令共用這個推法。"""

    return derive_seed(seed, condition, video_name, f"{start_s:.3f}")


def degrade_frames(
    frames: Iterable[np.ndarray], config: DegradationConfig, *, seed: int
) -> Iterator[np.ndarray]:
    """逐格輸出劣化後的 8 位元影格；相同種子與輸入必得到相同結果。"""

    apply = {"noise": _add_noise, "dark": _darken, "blur": _shake_camera}[config.kind]
    for index, frame in enumerate(frames):
        if config.amount == 0.0:
            yield frame
        else:
            yield apply(frame, config, np.random.default_rng((seed, index)))


def _to_uint8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def _add_noise(
    frame: np.ndarray, config: DegradationConfig, rng: np.random.Generator
) -> np.ndarray:
    noise = rng.standard_normal(frame.shape, dtype=np.float32)
    return _to_uint8(frame + config.amount * noise)


def _darken(frame: np.ndarray, config: DegradationConfig, rng: np.random.Generator) -> np.ndarray:
    exposure = (1.0 - config.amount) ** config.gamma
    light = exposure * to_linear(frame, config.gamma)
    noise_sd = np.sqrt(config.shot_noise * light + config.read_noise**2)
    light += noise_sd * rng.standard_normal(frame.shape, dtype=np.float32)
    return to_display(light, config.gamma)


def to_linear(frame: np.ndarray, gamma: float) -> np.ndarray:
    table = (np.arange(256, dtype=np.float32) / 255.0) ** gamma
    return table[frame]


def to_display(light: np.ndarray, gamma: float) -> np.ndarray:
    return _to_uint8(255.0 * np.clip(light, 0.0, 1.0) ** (1.0 / gamma))


def _shake_camera(
    frame: np.ndarray, config: DegradationConfig, rng: np.random.Generator
) -> np.ndarray:
    length_px = config.amount * frame.shape[0] / config.blur_reference_height_px
    kernel = line_kernel(length_px, angle_rad=rng.uniform(0.0, math.pi))
    light = to_linear(frame, config.gamma)
    blurred = cv2.filter2D(light, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    return to_display(blurred, config.gamma)


def line_kernel(length_px: float, angle_rad: float) -> np.ndarray:
    """中心對稱、總和為 1 的線段；端點間距離為 ``length_px`` - 1。"""

    half = max(0.0, (length_px - 1.0) / 2.0)
    radius = math.ceil(half)
    kernel = np.zeros((2 * radius + 1, 2 * radius + 1), dtype=np.float32)
    for offset in np.linspace(-half, half, 8 * radius + 1):
        x = radius + offset * math.cos(angle_rad)
        y = radius + offset * math.sin(angle_rad)
        left, top = min(int(x), 2 * radius), min(int(y), 2 * radius)
        for column, weight_x in ((left, 1.0 - (x - left)), (left + 1, x - left)):
            for row, weight_y in ((top, 1.0 - (y - top)), (top + 1, y - top)):
                if weight_x * weight_y > 0.0 and row <= 2 * radius and column <= 2 * radius:
                    kernel[row, column] += weight_x * weight_y
    return kernel / kernel.sum()
