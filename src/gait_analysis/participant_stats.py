"""以參與者為單位的統計：同一人的走路彼此相關，不能當成獨立樣本。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class MeanInterval:
    """平均與信賴區間；人數不足兩位時沒有區間。"""

    mean: float
    low: float | None
    high: float | None
    n_participants: int
    confidence: float


def mean_interval(values: Sequence[float], *, confidence: float = 0.95) -> MeanInterval:
    """每位參與者一個數值，用 t 分布求平均的信賴區間。"""

    data = np.asarray(values, dtype=float)
    if data.size == 0 or not np.isfinite(data).all():
        raise ValueError("values must be finite and not empty")
    mean = float(data.mean())
    if data.size < 2:
        return MeanInterval(mean, None, None, 1, confidence)
    half = float(
        stats.t.ppf((1.0 + confidence) / 2.0, data.size - 1) * data.std(ddof=1) / np.sqrt(data.size)
    )
    return MeanInterval(mean, mean - half, mean + half, int(data.size), confidence)


@dataclass(frozen=True)
class BootstrapConfig:
    n_resamples: int = 2000
    confidence: float = 0.95
    seed: int = 0


def resample_participants[Person](
    people: Sequence[Person],
    statistics: Callable[[Sequence[Person]], tuple[float, ...] | None],
    config: BootstrapConfig,
) -> tuple[list[float], ...] | None:
    """抽取後放回參與者，回傳每個統計量的（下限, 上限）；算不出來的重抽略過。"""

    rng = np.random.default_rng(config.seed)
    draws = rng.integers(0, len(people), size=(config.n_resamples, len(people)))
    values = [statistics([people[index] for index in draw]) for draw in draws]
    values = [one for one in values if one is not None]
    if not values:
        return None
    tail = (1.0 - config.confidence) / 2.0
    limits = np.quantile(np.array(values), [tail, 1.0 - tail], axis=0)
    return tuple([float(low), float(high)] for low, high in limits.T)
