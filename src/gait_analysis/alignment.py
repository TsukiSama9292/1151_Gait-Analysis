"""對時：找出資料集片段在原始影片中的起點。

做法：影片每格先有新模型的關節點。把片段的骨架放到影片的每個可能起點，比較兩者
肩、髖、膝、踝的距離，距離最小的就是起點。過程不讀參考步頻。

每個舊模型的時間各自從它開始追蹤時起算，所以分開對時。它們拍的是同一趟走路，在影片
中的區間必須大幅重疊；所有對上的模型都看得到的共同區間，就是新舊方法比較的同一段。

影片檔的時鐘不可靠：錄影時的影格率會在 24.25 與 30 之間切換，走到一半也會，重新編碼
後卻套用固定的整數影格率，差距可達兩成。資料集骨架保留了真實時間，所以對時的同時也求出
每格的真實時間（見 ``capture_clock``）。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from .capture_clock import RealTimeMap, fit_frame_intervals
from .config_checks import require_open_fraction, require_positive
from .pose import PoseSequence
from .video_poses import VideoPoses

ALIGNMENT_JOINTS = (
    "LShoulder",
    "RShoulder",
    "LHip",
    "RHip",
    "LKnee",
    "RKnee",
    "LAnkle",
    "RAnkle",
)

REASON_JOINTS_MISSING = "required_joints_missing"
REASON_NOT_COVERED = "clip_not_covered_by_video"
REASON_POOR_MATCH = "no_matching_position"
REASON_AMBIGUOUS = "several_matching_positions"
REASON_CLOCK = "clip_clock_differs_from_video"
REASON_CAPTURE_RATE = "capture_rate_unclear"
REASON_MODELS_DISAGREE = "models_disagree"
REASON_SPAN_SHARED = "span_claimed_by_another_trial"

FLAG_CAPTURE_RATE_CHANGED = "capture_rate_changed"
FLAG_MODELS_EXCLUDED = "some_models_not_aligned"


@dataclass(frozen=True)
class AlignmentConfig:
    """距離一律除以人的身高（肩到踝），因為人走近鏡頭時會變大。

    ``max_error_heights`` 取自第一支影片：13 個片段在正確位置的距離中位數最多
    0.032，放到別趟走路時至少 0.056，門檻取兩者中間。設定時沒有使用步頻。

    ``min_matched_frac`` 是貼合的影格比例下限；一格的距離不超過
    ``max_frame_error_heights`` 才算貼合，找不到人的影格不算。

    ``capture_rates_hz`` 是錄影時可能的影格率：不設限地擬合前三支影片，結果都落在
    24.25 或 30 附近。至少要有一種固定速率，誤差是最後結果的 ``min_capture_rate_margin``
    倍以上，否則表示這趟走路分辨不出速率。``rate_change_penalty_s`` 是切換一次速率的
    代價，用來避免雜訊造成的假切換。切換超過 ``max_rate_changes`` 次就拒絕，因為來回切換
    可以拼湊出任何中間速率。
    """

    max_error_heights: float = 0.044
    max_frame_error_heights: float = 0.08
    min_matched_frac: float = 0.75
    separate_s: float = 0.25
    min_runner_up_ratio: float = 1.3
    max_clock_error_frac: float = 0.03
    min_shared_frac: float = 0.5
    frame_tolerance: float = 0.75
    min_joints_per_frame: int = 4
    capture_rates_hz: tuple[float, float] = (24.25, 30.0)
    min_capture_rate_margin: float = 1.2
    max_rate_changes: int = 1
    rate_change_penalty_s: float = 0.6
    clock_grid_s: float = 1.0 / 120.0

    def __post_init__(self) -> None:
        require_open_fraction(
            self,
            "max_error_heights",
            "max_frame_error_heights",
            "min_matched_frac",
            "max_clock_error_frac",
            "min_shared_frac",
            "frame_tolerance",
        )
        require_positive(
            self, "separate_s", "min_joints_per_frame", "rate_change_penalty_s", "clock_grid_s"
        )
        if min(self.min_runner_up_ratio, self.min_capture_rate_margin) <= 1.0:
            raise ValueError("min_runner_up_ratio and min_capture_rate_margin must be above 1")
        if len(self.capture_rates_hz) != 2 or min(self.capture_rates_hz) <= 0.0:
            raise ValueError("capture_rates_hz must list two positive rates")


@dataclass(frozen=True)
class ModelAlignment:
    """一個舊模型的最佳位置；時間都是真實秒數，從影片第一格起算。

    ``clock_error_frac`` 是片段時間和影片時間的快慢差距；0.01 表示差 1%。
    ``error_source_px`` 的單位是原始影片的像素，沒有換算成公尺。
    """

    offset_s: float | None = None
    start_s: float | None = None
    end_s: float | None = None
    error_heights: float | None = None
    error_source_px: float | None = None
    runner_up_ratio: float | None = None
    matched_frac: float | None = None
    clock_error_frac: float | None = None
    reason: str | None = None


@dataclass(frozen=True)
class ClipAlignment:
    """一趟走路的對時結果；沒對上時起訖為 None，並附原因。

    起訖是所有對上的舊模型都看得到的共同區間，單位為影片檔的時間（秒）。影片重新編碼
    時套用了固定影格率，和真實時間不同；步頻必須用 ``clock`` 換成真實秒數後計算。
    ``capture_rate_margin`` 是較差的固定速率誤差除以最後結果的誤差。
    """

    aligned: bool
    start_s: float | None = None
    end_s: float | None = None
    clock: RealTimeMap | None = None
    capture_rate_margin: float | None = None
    reason: str | None = None
    flags: tuple[str, ...] = ()
    models: Mapping[str, ModelAlignment] | None = None


def align_recording(
    trials: Mapping[str, Mapping[str, PoseSequence]], video: VideoPoses, config: AlignmentConfig
) -> dict[str, ClipAlignment]:
    """對齊同一支影片的所有走路；每趟是各舊模型的骨架。

    兩趟走路不可能是同一段影片，所以互相重疊時兩趟都拒絕。
    """

    # 資料集骨架的座標是原始影片的像素。
    people = video.source_scale * video.by_frame(ALIGNMENT_JOINTS)
    results = {
        key: _align_trial(clips, people, video.frame_time_s, config)
        for key, clips in sorted(trials.items())
    }
    clashing = {
        key
        for key, one in results.items()
        for other_key, other in results.items()
        if key != other_key and _overlap(one, other)
    }
    for key in clashing:
        results[key] = replace(
            results[key],
            aligned=False,
            start_s=None,
            end_s=None,
            clock=None,
            reason=REASON_SPAN_SHARED,
        )
    return results


def _overlap(one: ClipAlignment, other: ClipAlignment) -> bool:
    if one.start_s is None or one.end_s is None or other.start_s is None or other.end_s is None:
        return False
    return min(one.end_s, other.end_s) > max(one.start_s, other.start_s)


def _align_trial(
    clips: Mapping[str, PoseSequence],
    people: np.ndarray,
    frame_time_s: np.ndarray,
    config: AlignmentConfig,
) -> ClipAlignment:
    """先以固定速率找到大致位置，再求出每格的真實時間，最後找出共同區間。

    同一趟走路只有一個錄影時鐘，由貼合最好的舊模型決定，其他模型用同一個時鐘重新對時，
    等於各自驗證一次。
    """

    def place(clock: RealTimeMap) -> dict[str, ModelAlignment]:
        return {
            name: _align_model(clip, people, clock.to_real(frame_time_s), config)
            for name, clip in sorted(clips.items())
        }

    video_rate_hz = (frame_time_s.size - 1) / (frame_time_s[-1] - frame_time_s[0])
    constant = []
    for rate_hz in config.capture_rates_hz:
        clock = RealTimeMap.constant(float(video_rate_hz / rate_hz))
        placed = place(clock)
        constant.append((_mean_error(placed), clock, placed))
    error, clock, models = min(constant, key=lambda one: one[0])
    if np.isfinite(error):
        fitted = _fit_clock(clips, models, clock, people, frame_time_s, config)
        if fitted is not None:
            clock, models = fitted, place(fitted)
            error = _mean_error(models)
    # 有一種速率放不進影片時無從比較，視為分辨不出速率。
    worst = max(one[0] for one in constant)
    margin = float(worst / error) if np.isfinite(worst) and error > 0.0 else 0.0
    n_rate_changes = len(clock.video_s) - 2
    spans = [
        (m.start_s, m.end_s)
        for m in models.values()
        if m.reason is None and m.start_s is not None and m.end_s is not None
    ]
    checks = (
        (FLAG_MODELS_EXCLUDED, 0 < len(spans) < len(models)),
        (FLAG_CAPTURE_RATE_CHANGED, n_rate_changes > 0),
    )
    flags = tuple(name for name, raised in checks if raised)
    if not spans:
        reasons = sorted({m.reason for m in models.values() if m.reason})
        return ClipAlignment(False, reason="+".join(reasons), models=models)
    if margin < config.min_capture_rate_margin or n_rate_changes > config.max_rate_changes:
        return ClipAlignment(False, reason=REASON_CAPTURE_RATE, flags=flags, models=models)
    start_s, end_s = max(start for start, _ in spans), min(end for _, end in spans)
    if end_s - start_s < config.min_shared_frac * min(end - start for start, end in spans):
        return ClipAlignment(False, reason=REASON_MODELS_DISAGREE, flags=flags, models=models)
    return ClipAlignment(
        True,
        start_s=float(clock.to_video(start_s)),
        end_s=float(clock.to_video(end_s)),
        clock=clock,
        capture_rate_margin=margin,
        flags=flags,
        models=models,
    )


def _fit_clock(
    clips: Mapping[str, PoseSequence],
    models: Mapping[str, ModelAlignment],
    clock: RealTimeMap,
    people: np.ndarray,
    frame_time_s: np.ndarray,
    config: AlignmentConfig,
) -> RealTimeMap | None:
    """用貼合最好的舊模型求每格的真實時間。"""

    placed = {name: m for name, m in models.items() if m.error_heights is not None}
    anchor = min(placed, key=lambda name: placed[name].error_heights)
    clip = clips[anchor]
    skeletons = _visible_skeletons(clip)
    clip_s = skeletons.time_s - skeletons.time_s[0]
    # 固定速率找到的起點可能偏掉；偏多少和走路長度成正比，最多是兩種速率的差距。
    slow_hz, fast_hz = sorted(config.capture_rates_hz)
    reach = round(fast_hz * (1.0 + (1.0 - slow_hz / fast_hz) * clip_s[-1]))
    start = int(np.searchsorted(clock.to_real(frame_time_s), placed[anchor].start_s))
    first = max(0, start - reach)
    last = min(len(people), start + int(clip_s[-1] * max(config.capture_rates_hz)) + 2 * reach)
    grid = np.arange(0.0, clip_s[-1] + config.clock_grid_s / 2.0, config.clock_grid_s)
    columns = skeletons.joints_px.reshape(clip_s.size, -1).T
    joints = np.stack([np.interp(grid, clip_s, column) for column in columns], axis=1)
    joints = joints.reshape(grid.size, -1, 2)
    height = np.interp(grid, clip_s, skeletons.height_px)
    limit = config.max_frame_error_heights
    mismatch = np.full((last - first, grid.size), limit)
    for row, persons in enumerate(people[first:last]):
        apart = np.linalg.norm(persons[:, None] - joints[None], axis=-1) / height[None, :, None]
        apart = np.where(np.isfinite(apart), np.minimum(apart, limit), limit)
        mismatch[row] = apart.mean(axis=-1).min(axis=0, initial=limit)
    intervals = fit_frame_intervals(
        mismatch,
        grid_s=config.clock_grid_s,
        first_frames=range(min(2 * reach, last - first - 1)),
        rates_hz=config.capture_rates_hz,
        change_penalty_s=config.rate_change_penalty_s,
    )
    return None if intervals is None else intervals.time_map(frame_time_s[first:last])


def _mean_error(models: Mapping[str, ModelAlignment]) -> float:
    errors = [m.error_heights for m in models.values() if m.error_heights is not None]
    return float(np.mean(errors)) if errors else np.inf


@dataclass(frozen=True, eq=False)
class _Skeletons:
    """一個片段中看得到身高的影格。"""

    time_s: np.ndarray
    joints_px: np.ndarray
    height_px: np.ndarray

    def part(self, keep: np.ndarray) -> _Skeletons:
        return _Skeletons(self.time_s[keep], self.joints_px[keep], self.height_px[keep])


def _align_model(
    clip: PoseSequence, people: np.ndarray, frame_time_s: np.ndarray, config: AlignmentConfig
) -> ModelAlignment:
    if any(f"{name}_{axis}" not in clip.values for name in ALIGNMENT_JOINTS for axis in "xy"):
        return ModelAlignment(reason=REASON_JOINTS_MISSING)
    skeletons = _visible_skeletons(clip)
    offsets = frame_time_s - clip.time_s[0]
    if skeletons.time_s.size < 2:
        return ModelAlignment(reason=REASON_NOT_COVERED)
    # 片段超出影片的位置不考慮，才不會回報影片裡不存在的時間。
    spacing_s = float(np.median(np.diff(frame_time_s)))
    offsets = offsets[clip.time_s[-1] + offsets <= frame_time_s[-1] + spacing_s / 2.0]
    if offsets.size == 0:
        return ModelAlignment(reason=REASON_NOT_COVERED)

    tolerance_s = config.frame_tolerance * spacing_s
    distance_px = np.stack(
        [
            _distances(skeletons, offset, people, frame_time_s, tolerance_s, config)
            for offset in offsets
        ]
    )
    relative = distance_px / skeletons.height_px
    matched = np.mean(relative <= config.max_frame_error_heights, axis=1)
    # 找不到人的影格以無限大計，超過一半時中位數也是無限大。
    errors = np.median(relative, axis=1)
    if not np.isfinite(errors).any():
        return ModelAlignment(reason=REASON_NOT_COVERED)
    best = int(np.argmin(errors))
    elsewhere = errors[np.abs(offsets - offsets[best]) > config.separate_s]
    runner_up = float(elsewhere.min()) if elsewhere.size else np.inf
    error = float(errors[best])
    clock_error = _clock_error(skeletons, relative, offsets, best, config)
    if error > config.max_error_heights or matched[best] < config.min_matched_frac:
        reason = REASON_POOR_MATCH
    elif clock_error > config.max_clock_error_frac:
        reason = REASON_CLOCK
    elif runner_up < config.min_runner_up_ratio * error or runner_up == error:
        reason = REASON_AMBIGUOUS
    else:
        reason = None
    return ModelAlignment(
        offset_s=float(offsets[best]),
        start_s=float(clip.time_s[0] + offsets[best]),
        end_s=float(min(clip.time_s[-1] + offsets[best], frame_time_s[-1])),
        error_heights=error,
        error_source_px=float(np.median(distance_px[best])),
        runner_up_ratio=runner_up / error if error > 0.0 and np.isfinite(runner_up) else None,
        matched_frac=float(matched[best]),
        clock_error_frac=clock_error,
        reason=reason,
    )


def _visible_skeletons(clip: PoseSequence) -> _Skeletons:
    joints_px = np.stack(
        [
            np.column_stack((clip.values[f"{name}_x"], clip.values[f"{name}_y"]))
            for name in ALIGNMENT_JOINTS
        ],
        axis=1,
    )
    shoulders, ankles = joints_px[:, 0:2, 1].mean(axis=1), joints_px[:, 6:8, 1].mean(axis=1)
    height_px = ankles - shoulders
    visible = np.isfinite(height_px) & (height_px > 0.0)
    return _Skeletons(clip.time_s, joints_px, height_px).part(visible)


def _clock_error(
    skeletons: _Skeletons,
    relative: np.ndarray,
    offsets: np.ndarray,
    best: int,
    config: AlignmentConfig,
) -> float:
    """前半段與後半段各自的最佳起點差多少；時鐘快慢一致時應該是 0。"""

    time_s = skeletons.time_s
    first = time_s <= (time_s[0] + time_s[-1]) / 2.0
    if first.all() or not first.any():
        return 0.0
    nearby = np.abs(offsets - offsets[best]) <= config.separate_s
    early, late = (
        offsets[nearby][np.argmin(np.median(relative[nearby][:, half], axis=1))]
        for half in (first, ~first)
    )
    return float(abs(late - early) / ((time_s[-1] - time_s[0]) / 2.0))


def _distances(
    skeletons: _Skeletons,
    offset_s: float,
    people: np.ndarray,
    frame_time_s: np.ndarray,
    tolerance_s: float,
    config: AlignmentConfig,
) -> np.ndarray:
    """每格骨架和影片中最接近的人的距離（像素）；沒有可比的人時為無限大。

    距離是各關節距離的中位數。逐格挑最接近的人，因此旁人不會影響結果；走路的人不見
    時，最接近的會是遠處的旁人，那一格不會被當成貼合。
    """

    wanted_s = skeletons.time_s + offset_s
    after = np.clip(np.searchsorted(frame_time_s, wanted_s), 1, frame_time_s.size - 1)
    before_is_closer = wanted_s - frame_time_s[after - 1] <= frame_time_s[after] - wanted_s
    nearest = np.where(before_is_closer, after - 1, after)
    per_joint = np.linalg.norm(people[nearest] - skeletons.joints_px[:, None], axis=-1)
    comparable = np.isfinite(per_joint).sum(axis=-1) >= config.min_joints_per_frame
    per_joint[~comparable] = np.inf
    closest = np.nanmedian(per_joint, axis=-1).min(axis=1)
    closest[np.abs(frame_time_s[nearest] - wanted_s) > tolerance_s] = np.inf
    return closest
