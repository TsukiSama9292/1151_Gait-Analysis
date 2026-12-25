"""用公開影片挑選修復方法與設定；不看長者影片，也不看步頻。

傳統修復（規格 D7）的規則：每個候選在中、重兩種程度下，先各自對影片取平均，再對兩種程度取平均，
得到 PSNR 與 SSIM。
兩個指標各排名次，名次相加最小的當選；同分取 PSNR 較高的。只用 PSNR 會偏向把整體亮度調對的
方法，只用 SSIM 會偏向保留對比的方法，所以兩個都看。

動作目標權重（規格 D6）的規則：和沒有動作目標的網路相比，PSNR 最多下降 0.2 dB 的權重中，動作誤差
最小的當選；全部都下降更多時，取最小的權重。

訓練步數（規格 D6）的規則：沒有動作目標的網路多訓練到 30,000 步後，PSNR 比 10,000 步高 0.2 dB 以上，
正式訓練就用 100,000 步；否則用 30,000 步。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class QualityScore:
    psnr_db: float
    ssim: float


def choose_by_rank(scores: Mapping[str, QualityScore]) -> str:
    """名次由 1 起算；數值相同時名次相同。"""

    if not scores:
        raise ValueError("no candidates to choose from")

    def rank(name: str, metric: str) -> int:
        own = getattr(scores[name], metric)
        return 1 + sum(getattr(other, metric) > own for other in scores.values())

    return min(
        scores,
        key=lambda name: (rank(name, "psnr_db") + rank(name, "ssim"), -scores[name].psnr_db),
    )


MAX_PSNR_LOSS_DB = 0.2
WORTHWHILE_PSNR_GAIN_DB = 0.2
SHORT_PILOT_STEPS, LONG_PILOT_STEPS = 10_000, 30_000
EXTENDED_STEPS = 100_000
# 只看細節的畫質：亮度分支不受動作目標影響，它的誤差會蓋過差別。
QUALITY_METRIC = "brightness_aligned_psnr_db"


@dataclass(frozen=True)
class WeightTrial:
    """一個權重和沒有動作目標的網路相比的變化；動作誤差負值表示變好。"""

    motion_weight: float
    motion_error_change_px: float
    psnr_change_db: float


def choose_motion_weight(trials: Sequence[WeightTrial]) -> float:
    if not trials:
        raise ValueError("no trials to choose from")
    allowed = [trial for trial in trials if trial.psnr_change_db >= -MAX_PSNR_LOSS_DB]
    if not allowed:
        return min(trial.motion_weight for trial in trials)
    # 動作誤差相同時取較小的權重。
    best = min(allowed, key=lambda trial: (trial.motion_error_change_px, trial.motion_weight))
    return best.motion_weight


def choose_training_steps(psnr_gain_db: float) -> int:
    """``psnr_gain_db`` 是 30,000 步減 10,000 步。"""

    if psnr_gain_db >= WORTHWHILE_PSNR_GAIN_DB:
        return EXTENDED_STEPS
    return LONG_PILOT_STEPS
