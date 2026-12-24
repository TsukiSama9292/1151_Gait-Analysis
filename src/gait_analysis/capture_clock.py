"""錄影時鐘：把影片檔的時間換成真實秒數。

錄影時的影格率會在兩種速率之間切換，重新編碼後的影片卻只標示一個固定速率。這裡用資料
集骨架（保留真實時間）逐格比對影片中的人，找出每格真正的間隔。

結果以骨架的時鐘為準：骨架時鐘若偏慢，看起來會和錄影速率變慢一樣，這裡分不出來。骨架時鐘
的可信度要另外驗證（同一趟走路由兩台相機、不同錄影速率拍攝，步頻應該相同）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RealTimeMap:
    """影片時間與真實時間的對照點，兩點之間為直線；範圍外沿用最近一段的快慢。

    兩個時間都是秒。片段之前的真實時間是推估值，只有片段內
    經過多久有意義。
    """

    video_s: tuple[float, ...]
    real_s: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.video_s) != len(self.real_s) or len(self.video_s) < 2:
            raise ValueError("a time map needs at least two matching points")
        if min(np.diff(self.video_s)) <= 0.0 or min(np.diff(self.real_s)) <= 0.0:
            raise ValueError("a time map must increase")

    @classmethod
    def constant(cls, real_s_per_video_s: float) -> RealTimeMap:
        return cls((0.0, 1.0), (0.0, real_s_per_video_s))

    def to_real(self, video_s: np.ndarray | float) -> np.ndarray:
        return _piecewise(np.asarray(video_s, dtype=float), self.video_s, self.real_s)

    def to_video(self, real_s: np.ndarray | float) -> np.ndarray:
        return _piecewise(np.asarray(real_s, dtype=float), self.real_s, self.video_s)


def _piecewise(wanted: np.ndarray, x: Sequence[float], y: Sequence[float]) -> np.ndarray:
    x, y = np.asarray(x), np.asarray(y)
    part = np.clip(np.searchsorted(x, wanted, side="right") - 1, 0, x.size - 2)
    slope = np.diff(y) / np.diff(x)
    return y[part] + (wanted - x[part]) * slope[part]


@dataclass(frozen=True)
class FrameIntervals:
    """從 ``first_frame`` 起，每格與下一格的真實間隔；``first_s`` 是第一格的片段時間。"""

    first_frame: int
    first_s: float
    rate_hz: np.ndarray

    def time_map(self, frame_time_s: np.ndarray) -> RealTimeMap:
        """只留下速率改變的地方作為對照點。"""

        frames = self.first_frame + np.arange(self.rate_hz.size + 1)
        real_s = np.concatenate(([0.0], np.cumsum(1.0 / self.rate_hz)))
        changes = np.flatnonzero(np.diff(self.rate_hz)) + 1
        knots = np.concatenate(([0], changes, [self.rate_hz.size]))
        video_s = frame_time_s[frames[knots]]
        # 往前沿用第一段的快慢，讓影片時間 0 就是真實時間 0。
        origin = video_s[0] * (real_s[knots[1]] - real_s[0]) / (video_s[1] - video_s[0])
        return RealTimeMap(
            tuple(float(v) for v in video_s), tuple(float(v) for v in real_s[knots] + origin)
        )


def fit_frame_intervals(
    mismatch: np.ndarray,
    *,
    grid_s: float,
    first_frames: Sequence[int],
    rates_hz: tuple[float, float],
    change_penalty_s: float,
) -> FrameIntervals | None:
    """找出每格間隔，使整段的不貼合程度最小。

    ``mismatch[f, g]`` 是影片第 f 格與片段第 ``g * grid_s`` 秒骨架的差距。每個間隔只能是
    兩種速率之一；每切換一次，要付出「平均差距持續 ``change_penalty_s`` 秒」的代價，才
    不會跟著雜訊切換。先以固定速率求出平均差距，再允許切換。片段放不進影片時為 None。
    """

    lowest = min(_constant_cost(mismatch, grid_s, first_frames, rate) for rate in rates_hz)
    if not np.isfinite(lowest):
        return None
    duration_s = (mismatch.shape[1] - 1) * grid_s
    penalty = change_penalty_s * lowest / duration_s
    return _best_path(mismatch, grid_s, first_frames, rates_hz, penalty)


def _constant_cost(
    mismatch: np.ndarray, grid_s: float, first_frames: Sequence[int], rate_hz: float
) -> float:
    """整段都用同一種速率時的最小代價；放不進影片時為無限大。"""

    n_frames, n_grid = mismatch.shape
    time_s = np.arange(0.0, (n_grid - 1) * grid_s + 1e-9, 1.0 / rate_hz)
    columns = np.round(time_s / grid_s).astype(int)
    starts = np.array([first for first in first_frames if first + time_s.size <= n_frames])
    if starts.size == 0:
        return np.inf
    frames = starts[:, None] + np.arange(time_s.size)
    return float(mismatch[frames, columns].sum(axis=1).min() / rate_hz)


def _best_path(
    mismatch: np.ndarray,
    grid_s: float,
    first_frames: Sequence[int],
    rates_hz: tuple[float, float],
    penalty: float,
) -> FrameIntervals | None:
    """動態規劃。狀態是（起點, 已走過幾個第一種間隔, 目前的速率）。"""

    n_frames, n_grid = mismatch.shape
    duration_s = (n_grid - 1) * grid_s
    step_s = 1.0 / np.array(rates_hz)
    # 起點的片段時間不一定剛好在某一格上，所以也試半格以內的偏移。
    offsets_s = np.arange(0.0, step_s.min(), grid_s)
    start_frame = np.repeat(np.asarray(first_frames), offsets_s.size)
    start_s = np.tile(offsets_s, len(first_frames))
    n_steps = min(int(duration_s / step_s.min()) + 1, n_frames - 1)
    counts = np.arange(n_steps + 1)
    cost = np.full((start_frame.size, counts.size, 2), np.inf, dtype=np.float32)
    first_cost = mismatch[start_frame, np.round(start_s / grid_s).astype(int)]
    cost[:, 0, :] = first_cost[:, None] * step_s
    changed = np.zeros((n_steps + 1, *cost.shape), dtype=bool)
    best_cost, best = np.inf, None
    for step in range(1, n_steps + 1):
        switched = cost[:, :, ::-1] + penalty
        better = switched < cost
        came_from = np.where(better, switched, cost)
        cost = np.full_like(cost, np.inf)
        cost[:, 1:, 0], cost[:, :, 1] = came_from[:, :-1, 0], came_from[:, :, 1]
        changed[step, :, 1:, 0], changed[step, :, :, 1] = better[:, :-1, 0], better[:, :, 1]
        time_s = start_s[:, None] + counts * step_s[0] + (step - counts) * step_s[1]
        frame = start_frame + step
        inside = (time_s <= duration_s + 1e-9) & (counts <= step) & (frame < n_frames)[:, None]
        starts, used = np.nonzero(inside)
        local = np.zeros(time_s.shape, dtype=np.float32)
        local[starts, used] = mismatch[
            frame[starts], np.round(time_s[starts, used] / grid_s).astype(int)
        ]
        cost += local[..., None] * step_s
        cost[~inside] = np.inf
        finished = np.where((time_s > duration_s - step_s.min())[..., None], cost, np.inf)
        candidate = np.unravel_index(int(finished.argmin()), finished.shape)
        if finished[candidate] < best_cost:
            best_cost, best = float(finished[candidate]), (step, *map(int, candidate))
    if best is None:
        return None
    step, start, count, rate = best
    rates = []
    for index in range(step, 0, -1):
        rates.append(rates_hz[rate])
        switched_here = changed[index, start, count, rate]
        count -= rate == 0
        rate = 1 - rate if switched_here else rate
    return FrameIntervals(int(start_frame[start]), float(start_s[start]), np.array(rates[::-1]))
