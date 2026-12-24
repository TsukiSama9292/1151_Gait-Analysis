"""光流步頻的驗證：依事先寫下的規則選方法與參數，並以沒參與選擇的人評估。

規則在看到任何誤差之前寫進規格：每趟的損失是步頻誤差的絕對值，被拒絕算 20 步/分，誤差超過
20 算 40。拒絕困難的走路沒有好處，但算錯又沒發現更糟。先算每人的平均，再對人平均，取最小
的組合。每位參與者的結果，都用其他人選出的組合計算。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .model_comparison import SEVERE_ERROR_STEPS_MIN, ClipEstimate, ErrorSummary

# S1（凍結於 2026-12-24）：平均絕對誤差 5 步/分以內，且誤差超過 20 步/分的不到 5%。
S1_MAX_MAE_STEPS_MIN = 5.0
S1_MAX_SEVERE_FRAC = 0.05
REJECTED_LOSS_STEPS_MIN = 20.0
SEVERE_LOSS_STEPS_MIN = 40.0

S1Verdict = Literal["passed", "failed", "depends_on_rejected_walks"]


@dataclass(frozen=True)
class HeldOutResult:
    """``chosen`` 是每位參與者被評估時使用的組合；``final`` 由全部參與者選出，之後凍結。"""

    estimates: tuple[ClipEstimate, ...]
    chosen: dict[str, str]
    final: str
    loss_steps_min: dict[str, float]


def evaluate_held_out(
    candidates: Mapping[str, Sequence[ClipEstimate]], references: Mapping[str, float]
) -> HeldOutResult:
    """``candidates``：組合名稱對應每趟的結果，每個組合都要涵蓋相同的走路。"""

    tables = {name: {e.clip_key: e for e in rows} for name, rows in candidates.items()}
    keys = sorted(references)
    if any(sorted(table) != keys for table in tables.values()):
        raise ValueError("every candidate must cover every clip exactly once")
    first = next(iter(tables.values()))
    people = sorted({first[key].participant_id for key in keys})
    if len(people) < 2:
        raise ValueError("held-out evaluation needs at least two participants")
    losses = {
        name: [
            float(
                np.mean(
                    [
                        _loss(table[key], references[key])
                        for key in keys
                        if table[key].participant_id == person
                    ]
                )
            )
            for person in people
        ]
        for name, table in tables.items()
    }

    def best(without: str | None) -> str:
        kept = [index for index, person in enumerate(people) if person != without]
        # min 取第一個最小值，所以同分時依候選順序。
        return min(losses, key=lambda name: np.mean([losses[name][i] for i in kept]))

    chosen = {person: best(person) for person in people}
    return HeldOutResult(
        estimates=tuple(tables[chosen[first[key].participant_id]][key] for key in keys),
        chosen=chosen,
        final=best(None),
        loss_steps_min={name: float(np.mean(values)) for name, values in losses.items()},
    )


def _loss(estimate: ClipEstimate, reference: float) -> float:
    if estimate.cadence_steps_min is None:
        return REJECTED_LOSS_STEPS_MIN
    error = abs(estimate.cadence_steps_min - reference)
    return SEVERE_LOSS_STEPS_MIN if error > SEVERE_ERROR_STEPS_MIN else error


def judge_s1(summary: ErrorSummary) -> S1Verdict:
    """標準以量得出步頻的走路計算，但不得靠拒絕困難的走路達標。

    因此再把被拒絕的走路全當成嚴重錯誤算一次；兩種算法結論不同時，不判定通過。
    """

    if (
        summary.mae_steps_min is None
        or summary.mae_steps_min > S1_MAX_MAE_STEPS_MIN
        or summary.n_severe / summary.n_measured >= S1_MAX_SEVERE_FRAC
    ):
        return "failed"
    if summary.n_severe_or_rejected / summary.n_clips >= S1_MAX_SEVERE_FRAC:
        return "depends_on_rejected_walks"
    return "passed"


def half_or_double(
    estimates: Sequence[ClipEstimate], references: Mapping[str, float]
) -> dict[str, int]:
    """步頻落在參考值一半或兩倍附近（相差一成以內）的趟數。"""

    ratios = [
        e.cadence_steps_min / references[e.clip_key]
        for e in estimates
        if e.cadence_steps_min is not None
    ]
    return {
        name: sum(abs(ratio / factor - 1.0) <= 0.1 for ratio in ratios)
        for name, factor in (("half", 0.5), ("double", 2.0))
    }
