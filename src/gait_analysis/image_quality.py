"""影像品質：和原圖比較的 PSNR 與 SSIM。"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

_PEAK = 255.0
_C1 = (0.01 * _PEAK) ** 2
_C2 = (0.03 * _PEAK) ** 2


def psnr_db(reference: np.ndarray, image: np.ndarray) -> float:
    """峰值訊噪比；完全相同時為無限大。"""

    error = reference.astype(np.float64) - image.astype(np.float64)
    mse = float(np.mean(error**2))
    return math.inf if mse == 0.0 else 10.0 * math.log10(_PEAK**2 / mse)


def ssim(reference: np.ndarray, image: np.ndarray) -> float:
    """結構相似度（Wang 等人，IEEE TIP 2004）：11×11 高斯窗、標準差 1.5，各色版平均。"""

    x, y = reference.astype(np.float64), image.astype(np.float64)
    mean_x, mean_y = _window(x), _window(y)
    var_x = _window(x * x) - mean_x**2
    var_y = _window(y * y) - mean_y**2
    covariance = _window(x * y) - mean_x * mean_y
    score = ((2 * mean_x * mean_y + _C1) * (2 * covariance + _C2)) / (
        (mean_x**2 + mean_y**2 + _C1) * (var_x + var_y + _C2)
    )
    return float(np.mean(score))


def _window(values: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(values, (11, 11), 1.5)


@dataclass
class QualitySummary:
    """一段影片的平均影像品質。

    和原圖完全相同的影格沒有有限的 PSNR，另外計數，不列入 PSNR 平均。
    """

    _psnr_db: list[float] = field(default_factory=list)
    _ssim: list[float] = field(default_factory=list)

    def add(self, reference: np.ndarray, image: np.ndarray) -> None:
        self._psnr_db.append(psnr_db(reference, image))
        self._ssim.append(ssim(reference, image))

    @property
    def psnr_db(self) -> float | None:
        finite = [value for value in self._psnr_db if math.isfinite(value)]
        return float(np.mean(finite)) if finite else None

    @property
    def ssim(self) -> float | None:
        return float(np.mean(self._ssim)) if self._ssim else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "psnr_db": self.psnr_db,
            "ssim": self.ssim,
            "n_frames": len(self._psnr_db),
            "n_unchanged_frames": sum(math.isinf(value) for value in self._psnr_db),
        }
