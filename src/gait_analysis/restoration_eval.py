"""在沒訓練過的公開影片上，評估修復後的動作與畫質（規格 D6、成功標準 S2）。

每支影片均勻取幾對相鄰影格。每種修復都拿到相同的劣化影格，並讀到前後各兩格，所以網路不會因為缺少
前後影格而吃虧。統計以影片為單位：同一支影片的影格彼此相關。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean
from typing import Any, get_args

import numpy as np

from .conditions import CLEAN, DEGRADATION_SEED, DEGRADED_CONDITIONS, NO_RESTORATION
from .degradation import FROZEN_CONDITIONS, clip_seed, degrade_frames
from .image_quality import QualitySummary, psnr_db
from .motion_error import FlowEstimator, flow_between, motion_error, warping_error
from .participant_stats import MeanInterval, mean_interval
from .reds import RedsVideos
from .restoration_data import SEQUENCE_FRAMES
from .restoration_net import WINDOW_FRAMES

Restorer = Callable[[Iterable[np.ndarray]], Iterator[np.ndarray]]
# S2 的主要指標；其餘只用來確認結論不依賴這個選擇。
PRIMARY_METRIC = "dis_all_px"
_FIRST = WINDOW_FRAMES // 2


@dataclass(frozen=True)
class EvaluationConfig:
    pairs_per_video: int = 8

    def __post_init__(self) -> None:
        if self.pairs_per_video < 1:
            raise ValueError("pairs_per_video must be positive")


def evaluate_video(
    videos: RedsVideos,
    name: str,
    restorers: Mapping[str, Mapping[str, Restorer]],
    config: EvaluationConfig,
) -> dict[str, Any]:
    """一支影片的結果：``{條件: {修復: {指標: 平均}}}``，另附乾淨影片自己的變形誤差。

    ``restorers`` 是 ``{條件: {修復: 方法}}``；不修復會自動加入。
    """

    last_start = videos.n_frames(name) - SEQUENCE_FRAMES
    starts = np.linspace(0, last_start, config.pairs_per_video).round().astype(int)
    measured: dict[str, dict[str, list[dict[str, float]]]] = {}
    clean_warping = []
    for start in sorted(set(starts.tolist())):
        clean = videos.read(name, start, SEQUENCE_FRAMES)
        pair = (clean[_FIRST], clean[_FIRST + 1])
        flow = flow_between(*pair, "dis")
        clean_warping.append(warping_error(flow, pair))
        for condition in (CLEAN, *DEGRADED_CONDITIONS):
            degraded = clean
            if condition != CLEAN:
                seed = clip_seed(DEGRADATION_SEED, condition, name, float(start))
                degraded = list(degrade_frames(clean, FROZEN_CONDITIONS[condition], seed=seed))
            own = measured.setdefault(condition, {})
            for arm, restore in {NO_RESTORATION: iter, **restorers.get(condition, {})}.items():
                restored = list(restore(degraded))
                if len(restored) != SEQUENCE_FRAMES:
                    raise ValueError(f"{arm} changed the number of frames")
                result = (restored[_FIRST], restored[_FIRST + 1])
                own.setdefault(arm, []).append(_measure(pair, result, flow))
    return {
        "video": name,
        "clean_warping_error": fmean(clean_warping),
        "conditions": {
            condition: {arm: _average(rows) for arm, rows in own.items()}
            for condition, own in measured.items()
        },
    }


def paired_difference(
    rows: Sequence[Mapping[str, Any]],
    first: Sequence[str],
    second: Sequence[str],
    metric: str,
    *,
    conditions: Sequence[str] = DEGRADED_CONDITIONS,
) -> MeanInterval | None:
    """``first`` 減 ``second``：每支影片先對種子與條件取平均，再以影片為單位求信賴區間。

    任一邊算不出這個指標時（整張都沒有移動，或和原圖完全相同）略過那種條件；全部都沒有時為 None。
    """

    per_video = []
    for row in rows:
        differences = []
        for condition in conditions:
            own = row["conditions"][condition]
            sides = [[own[arm][metric] for arm in arms] for arms in (first, second)]
            if all(None not in side for side in sides):
                differences.append(fmean(sides[0]) - fmean(sides[1]))
        if differences:
            per_video.append(fmean(differences))
    return mean_interval(per_video) if per_video else None


def _measure(
    clean: tuple[np.ndarray, np.ndarray],
    restored: tuple[np.ndarray, np.ndarray],
    clean_flow: np.ndarray,
) -> dict[str, float | None]:
    """``brightness_aligned_psnr_db`` 先把整張平均亮度調成和乾淨影格相同，只看細節。

    ``brightness_error`` 是整張平均亮度和乾淨影格差多少倍（自然對數）。
    ``brightness_step`` 是相鄰兩格的亮度倍率差多少（自然對數），也就是修復造成的閃爍。
    """

    row: dict[str, float | None] = {}
    for estimator in get_args(FlowEstimator):
        error = motion_error(clean, restored, estimator)
        row[f"{estimator}_all_px"] = error.all_px
        row[f"{estimator}_moving_px"] = error.moving_px
    quality = QualitySummary()
    for original, image in zip(clean, restored, strict=True):
        quality.add(original, image)
    row["psnr_db"], row["ssim"] = quality.psnr_db, quality.ssim
    row["warping_error"] = warping_error(clean_flow, restored)
    # 全黑的影格沒有亮度可以對齊。
    levels = [[float(image.mean()) for image in own] for own in (clean, restored)]
    if min(map(min, levels)) <= 0.0:
        return row | dict.fromkeys(
            ("brightness_aligned_psnr_db", "brightness_error", "brightness_step")
        )
    gains = [original / own for original, own in zip(*levels, strict=True)]
    aligned = [
        psnr_db(original, image * gain)
        for original, image, gain in zip(clean, restored, gains, strict=True)
    ]
    finite = [value for value in aligned if math.isfinite(value)]
    row["brightness_aligned_psnr_db"] = fmean(finite) if finite else None
    row["brightness_error"] = fmean(abs(math.log(gain)) for gain in gains)
    row["brightness_step"] = abs(math.log(gains[1] / gains[0]))
    return row


def _average(rows: list[dict[str, float | None]]) -> dict[str, float | None]:
    averaged: dict[str, float | None] = {}
    for metric in rows[0]:
        values = [row[metric] for row in rows if row[metric] is not None]
        averaged[metric] = fmean(values) if values else None
    return averaged
