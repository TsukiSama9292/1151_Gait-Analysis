"""傳統影像修復（規格 D7）：不改變影格數與尺寸。

- 雜訊：中值濾波、非局部平均（強度依估計的雜訊調整）。
- 變暗：線性增亮、Gamma 校正、CLAHE（只處理亮度色版）。曝光不足等於顯示值乘上一個比例，
  所以線性增亮才是對應的還原；增亮會放大雜訊，因此可再接非局部平均。
- 動態模糊：維納濾波。每格的方向與長度由影格自己估計；是否有模糊則看一段影片開頭數格的中位數，
  因為單獨一格的對比太低時容易漏判。

方法只知道是哪一種劣化，不知道程度，也不看原始影格。除了判斷有沒有模糊，每格各自處理。
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain, islice
from typing import Literal, NamedTuple, get_args

import cv2
import numpy as np

from .config_checks import require_odd, require_positive
from .degradation import DISPLAY_GAMMA, DegradationKind, line_kernel, to_display, to_linear

RestorationMethod = Literal["median", "nlm", "gain", "gamma", "clahe", "wiener"]

_LUMA = np.array([0.114, 0.587, 0.299], dtype=np.float32)
_CEPSTRUM_SIDE_PX = 512
# 倒頻譜的谷底位置比線段長度短約 0.75 像素；測試以已知長度的模糊檢查。
_CEPSTRUM_LENGTH_OFFSET_PX = 0.75


@dataclass(frozen=True)
class RestorationConfig:
    """``strength`` 的意義依方法而定。

    median：視窗邊長（像素，奇數）；nlm：濾波強度是雜訊標準差的幾倍；gain 與 gamma：目標平均
    亮度（0 到 1）；clahe：對比上限；wiener：雜訊與訊號的功率比。

    ``denoise`` 大於 0 時，之後再做非局部平均，數值的意義和 nlm 相同。``min_blur_score`` 是判定
    有模糊的門檻：倒頻譜谷底低於平均幾個標準差，取前 ``blur_vote_frames`` 格的中位數。
    """

    method: RestorationMethod
    strength: float
    denoise: float = 0.0
    nlm_patch_px: int = 5
    nlm_search_px: int = 15
    clahe_grid: int = 8
    display_gamma: float = DISPLAY_GAMMA
    min_blur_score: float = 5.0
    blur_vote_frames: int = 15
    min_blur_px: float = 4.0
    max_blur_px: float = 32.0
    blur_length_step_px: float = 0.5
    blur_angle_step_deg: float = 3.0

    def __post_init__(self) -> None:
        if self.method not in get_args(RestorationMethod):
            raise ValueError(f"unknown restoration method: {self.method}")
        require_positive(
            self,
            "strength",
            "clahe_grid",
            "display_gamma",
            "min_blur_score",
            "blur_vote_frames",
            "min_blur_px",
            "blur_length_step_px",
            "blur_angle_step_deg",
        )
        require_odd(self, "nlm_patch_px", "nlm_search_px")
        if self.method == "median":
            require_odd(self, "strength")
        if self.method in ("gain", "gamma") and self.strength >= 1.0:
            raise ValueError("the target brightness must be below 1")
        if not math.isfinite(self.denoise) or self.denoise < 0.0:
            raise ValueError("denoise must be finite and non-negative")
        if not self.min_blur_px < self.max_blur_px < math.inf:
            raise ValueError("max_blur_px must be finite and above min_blur_px")

    @property
    def name(self) -> str:
        suffix = f"+nlm-{self.denoise:g}" if self.denoise else ""
        return f"{self.method}-{self.strength:g}{suffix}"


# 每種劣化的候選；只用公開影片的影像品質挑選。
CANDIDATES: dict[DegradationKind, tuple[RestorationConfig, ...]] = {
    "noise": (
        *(RestorationConfig("median", size) for size in (3, 5, 7)),
        *(RestorationConfig("nlm", factor) for factor in (0.6, 0.8, 1.0)),
    ),
    "dark": (
        *(RestorationConfig("gamma", target) for target in (0.35, 0.40, 0.45, 0.50)),
        *(RestorationConfig("clahe", limit) for limit in (2.0, 4.0, 8.0)),
        *(
            RestorationConfig("gain", target, denoise)
            for target in (0.35, 0.40, 0.45, 0.50)
            for denoise in (0.0, 0.8)
        ),
    ),
    "blur": tuple(RestorationConfig("wiener", ratio) for ratio in (0.001, 0.003, 0.01, 0.03)),
}


class BlurEstimate(NamedTuple):
    length_px: float
    angle_rad: float
    score: float


def restore_frames(
    frames: Iterable[np.ndarray], config: RestorationConfig, *, workers: int = 1
) -> Iterator[np.ndarray]:
    """依序輸出一段影片修復後的影格；``workers`` 只影響速度。

    看不出模糊的影片原樣輸出。
    """

    apply = {
        "median": _median,
        "nlm": lambda frame, own: _non_local_means(frame, own.strength, own),
        "gain": _multiply,
        "gamma": _bend,
        "clahe": _equalize,
        "wiener": _deblur,
    }[config.method]

    def restore(frame: np.ndarray) -> np.ndarray:
        restored = apply(frame, config)
        return _non_local_means(restored, config.denoise, config) if config.denoise else restored

    with ThreadPoolExecutor(workers) as pool:
        if config.method == "wiener":
            source = iter(frames)
            first = list(islice(source, config.blur_vote_frames))
            frames = chain(first, source)
            scores = list(pool.map(lambda frame: estimate_blur(frame, config).score, first))
            if first and float(np.median(scores)) < config.min_blur_score:
                yield from frames
                return
        yield from _in_order(pool, restore, frames, workers)


def _in_order(
    pool: ThreadPoolExecutor,
    restore: Callable[[np.ndarray], np.ndarray],
    frames: Iterable[np.ndarray],
    workers: int,
) -> Iterator[np.ndarray]:
    waiting: deque = deque()
    for frame in frames:
        waiting.append(pool.submit(restore, frame))
        if len(waiting) > 2 * workers:
            yield waiting.popleft().result()
    while waiting:
        yield waiting.popleft().result()


def _median(frame: np.ndarray, config: RestorationConfig) -> np.ndarray:
    return cv2.medianBlur(frame, int(config.strength))


def _non_local_means(frame: np.ndarray, factor: float, config: RestorationConfig) -> np.ndarray:
    strength = float(factor * noise_sd(frame))
    if strength < 0.5:
        return frame
    return cv2.fastNlMeansDenoisingColored(
        frame, None, strength, strength, config.nlm_patch_px, config.nlm_search_px
    )


def noise_sd(frame: np.ndarray) -> float:
    """高斯雜訊的標準差（0 到 255）；取三個色版的平均。

    二階差分去掉平滑的內容，再用中位數，讓邊緣的影響變小。
    """

    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32) / 6.0
    detail = cv2.filter2D(frame.astype(np.float32), -1, kernel)
    return float(np.mean(np.median(np.abs(detail), axis=(0, 1))) / 0.6745)


def _brightness(frame: np.ndarray) -> float:
    return float((frame.reshape(-1, 3).mean(axis=0) @ _LUMA) / 255.0)


def _multiply(frame: np.ndarray, config: RestorationConfig) -> np.ndarray:
    """顯示值乘上同一個倍數，讓平均亮度接近目標；只調亮，超過上限的部分截掉。"""

    mean = _brightness(frame)
    if not 0.0 < mean < config.strength:
        return frame
    return cv2.convertScaleAbs(frame, alpha=config.strength / mean)


def _bend(frame: np.ndarray, config: RestorationConfig) -> np.ndarray:
    """Gamma 校正：次方由平均亮度與目標推得，實際平均會接近但不等於目標；只調亮。"""

    mean = _brightness(frame)
    if not 0.0 < mean < config.strength:
        return frame
    exponent = math.log(config.strength) / math.log(mean)
    table = np.round(255.0 * (np.arange(256) / 255.0) ** exponent).astype(np.uint8)
    return cv2.LUT(frame, table)


def _equalize(frame: np.ndarray, config: RestorationConfig) -> np.ndarray:
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    grid = (config.clahe_grid, config.clahe_grid)
    lab[..., 0] = cv2.createCLAHE(config.strength, grid).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _deblur(frame: np.ndarray, config: RestorationConfig) -> np.ndarray:
    length_px, angle_rad, _ = estimate_blur(frame, config)
    kernel = line_kernel(length_px, angle_rad)
    margin = 2 * kernel.shape[0]
    light = to_linear(frame, config.display_gamma)
    padded = cv2.copyMakeBorder(light, *[margin] * 4, cv2.BORDER_REFLECT)
    height, width = (cv2.getOptimalDFTSize(side) for side in padded.shape[:2])
    placed = np.zeros((height, width), dtype=np.float32)
    placed[: kernel.shape[0], : kernel.shape[1]] = kernel
    centre = kernel.shape[0] // 2
    response = np.fft.rfft2(np.roll(placed, (-centre, -centre), axis=(0, 1)))
    inverse = np.conj(response) / (np.abs(response) ** 2 + config.strength)
    restored = np.empty_like(padded)
    for channel in range(3):
        spectrum = np.fft.rfft2(padded[..., channel], s=(height, width)) * inverse
        restored[..., channel] = np.fft.irfft2(spectrum, s=(height, width))[
            : padded.shape[0], : padded.shape[1]
        ]
    inside = restored[margin:-margin, margin:-margin]
    # 雜訊項會讓整體略為變暗，補回直流增益。
    return to_display(inside * (1.0 + config.strength), config.display_gamma)


def estimate_blur(frame: np.ndarray, config: RestorationConfig) -> BlurEstimate:
    """估計直線模糊的長度、角度與明顯程度。

    直線模糊的頻譜有等間隔的暗紋，倒頻譜會在模糊的方向與長度處出現谷底。
    """

    grey = (to_linear(frame, config.display_gamma) @ _LUMA) * 255.0
    side = min(_CEPSTRUM_SIDE_PX, *grey.shape)
    window = np.outer(np.hanning(side), np.hanning(side))
    rows = np.linspace(0, grey.shape[0] - side, 2).astype(int)
    columns = np.linspace(0, grey.shape[1] - side, 3).astype(int)
    log_power = np.zeros((side, side))
    for top in rows:
        for left in columns:
            tile = grey[top : top + side, left : left + side]
            spectrum = np.fft.fft2((tile - tile.mean()) * window)
            log_power += np.log(np.abs(spectrum) ** 2 + 1.0)
    cepstrum = np.fft.fftshift(np.fft.ifft2(log_power / (rows.size * columns.size)).real)
    cepstrum = cv2.GaussianBlur(cepstrum.astype(np.float32), (0, 0), 0.7)
    lengths = np.arange(config.min_blur_px, config.max_blur_px, config.blur_length_step_px)
    angles = np.deg2rad(np.arange(0.0, 180.0, config.blur_angle_step_deg))
    angle_grid, length_grid = np.meshgrid(angles, lengths)
    x = (side // 2 + length_grid * np.cos(angle_grid)).astype(np.float32)
    y = (side // 2 + length_grid * np.sin(angle_grid)).astype(np.float32)
    ring = cv2.remap(cepstrum, x, y, cv2.INTER_LINEAR)
    # 同一半徑只比方向，去掉影像內容隨頻率衰減的影響。
    ring -= np.median(ring, axis=1, keepdims=True)
    row, column = np.unravel_index(int(ring.argmin()), ring.shape)
    score = float(-ring[row, column] / max(float(ring.std()), 1e-12))
    length_px = float(lengths[row]) + _CEPSTRUM_LENGTH_OFFSET_PX
    return BlurEstimate(length_px, float(angles[column]), score)
