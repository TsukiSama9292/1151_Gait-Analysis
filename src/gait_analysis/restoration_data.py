"""自有網路的訓練樣本：連續六格的清晰影像與劣化影像。

每個樣本完全由（種子, 編號）決定，和讀取順序、程序數量無關。因此有、沒有動作目標的兩個版本看到
相同的資料，訓練中斷後也能接續。
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .conditions import CLEAN, DEGRADATION_KINDS
from .config_checks import require_positive
from .degradation import DegradationConfig, degrade_frames
from .reds import RedsVideos
from .restoration_net import WINDOW_FRAMES

# 劣化時四周多取的像素，之後切掉；否則模糊會在裁切邊緣留下實際影片沒有的痕跡。
_MARGIN_PX = 16
# 相鄰兩個視窗，才能計算修復後兩格之間的移動。
SEQUENCE_FRAMES = WINDOW_FRAMES + 1

SAMPLE_KINDS = (CLEAN, *DEGRADATION_KINDS)


@dataclass(frozen=True)
class SampleConfig:
    """劣化程度在範圍內均勻抽取，涵蓋但不限於評估用的六種條件。

    ``clean_frac`` 的樣本不劣化，讓網路學會不改動好的影片。模糊長度的單位是訓練影像的像素。
    ``crops_per_sequence`` 讓同一次讀取的影格產生多個樣本，減少解壓縮的時間。
    """

    crop_px: int = 192
    crops_per_sequence: int = 4
    clean_frac: float = 0.1
    noise_sd: tuple[float, float] = (5.0, 55.0)
    dark_amount: tuple[float, float] = (0.4, 0.9)
    blur_px: tuple[float, float] = (3.0, 25.0)
    max_frame_step: int = 2
    seed: int = 0

    def __post_init__(self) -> None:
        require_positive(self, "crop_px", "crops_per_sequence", "max_frame_step")
        if self.crop_px % 8:
            raise ValueError("crop_px must be a multiple of 8")
        if not 0.0 <= self.clean_frac < 1.0:
            raise ValueError("clean_frac must be in [0, 1)")


class RestorationSamples(Dataset):
    """第 ``index`` 組：同一段影片數個裁切的（劣化, 乾淨, 劣化種類）。

    影像形狀是（裁切, 6, 3, 高, 寬），uint8、BGR；種類是 ``SAMPLE_KINDS`` 的位置。
    """

    def __init__(self, videos: RedsVideos, config: SampleConfig) -> None:
        self._videos, self._config = videos, config

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        config = self._config
        rng = np.random.default_rng((config.seed, index))
        video = self._videos.names[rng.integers(len(self._videos.names))]
        # 隔格取樣，讓移動量涵蓋較低的影格率。
        step = int(rng.integers(1, config.max_frame_step + 1))
        reach = step * (SEQUENCE_FRAMES - 1) + 1
        start = int(rng.integers(self._videos.n_frames(video) - reach + 1))
        frames = self._videos.read(video, start, SEQUENCE_FRAMES, step=step)
        if rng.random() < 0.5:
            frames = frames[::-1]
        clean, degraded, kinds = [], [], []
        inner = slice(_MARGIN_PX, _MARGIN_PX + config.crop_px)
        for _ in range(config.crops_per_sequence):
            crop = self._crop(frames, rng)
            clean.append(crop[:, inner, inner])
            kind, treated = self._degrade(crop, rng)
            degraded.append(treated[:, inner, inner])
            kinds.append(SAMPLE_KINDS.index(kind))
        return _as_tensor(degraded), _as_tensor(clean), torch.tensor(kinds)

    def _crop(self, frames: list[np.ndarray], rng: np.random.Generator) -> np.ndarray:
        side = self._config.crop_px + 2 * _MARGIN_PX
        height, width = frames[0].shape[:2]
        top, left = rng.integers(height - side + 1), rng.integers(width - side + 1)
        crop = np.stack([frame[top : top + side, left : left + side] for frame in frames])
        return crop[:, :, ::-1] if rng.random() < 0.5 else crop

    def _degrade(self, crop: np.ndarray, rng: np.random.Generator) -> tuple[str, np.ndarray]:
        config = self._config
        seed = int(rng.integers(2**32))
        if rng.random() < config.clean_frac:
            return CLEAN, crop
        kind = DEGRADATION_KINDS[rng.integers(len(DEGRADATION_KINDS))]
        low, high = {
            "noise": config.noise_sd,
            "dark": config.dark_amount,
            "blur": config.blur_px,
        }[kind]
        degradation = DegradationConfig(
            kind, float(rng.uniform(low, high)), blur_reference_height_px=crop.shape[1]
        )
        images = [np.ascontiguousarray(image) for image in crop]
        return kind, np.stack(list(degrade_frames(images, degradation, seed=seed)))


class StepOrder(Sampler[int]):
    """從第 ``start`` 組依序取到第 ``stop`` 組；接續訓練時由中斷處開始。"""

    def __init__(self, start: int, stop: int) -> None:
        self._range = range(start, stop)

    def __iter__(self) -> Iterator[int]:
        return iter(self._range)

    def __len__(self) -> int:
        return len(self._range)


def _as_tensor(crops: list[np.ndarray]) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(np.stack(crops).transpose(0, 1, 4, 2, 3)))
