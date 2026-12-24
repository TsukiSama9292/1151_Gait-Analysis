"""劣化關卡（規格 D3）：影片變差，步頻會不會變不準。

- 凍結的規則：六種條件下，四個新姿態模型都仍符合 S1 的門檻，才算沒有影響。模型在原始影片上就
  可能不符合門檻，這時規則無法把原因歸給劣化，所以同時列出原始影片的判定。
- 主要的成對比較：同一趟走路的損失，劣化後減原始影片。每人對模型、條件與走路取平均，再對人算
  信賴區間。被拒絕與嚴重算錯都有損失，不會因為少量幾趟困難的走路而變好看。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .flow_validation import judge_s1
from .model_comparison import (
    SEVERE_ERROR_STEPS_MIN,
    ClipEstimate,
    clip_loss,
    summarize_errors,
)
from .participant_stats import MeanInterval, mean_interval

# 模型名稱對應每趟走路的結果。
ModelEstimates = Mapping[str, Sequence[ClipEstimate]]


@dataclass(frozen=True)
class CadenceShift:
    """不看參考步頻：同一趟走路，處理前後量到的步頻差多少（步/分）。"""

    n_measured_both: int
    n_newly_rejected: int
    n_newly_measured: int
    median_abs_shift_steps_min: float | None


def meets_every_threshold(
    conditions: Mapping[str, ModelEstimates], references: Mapping[str, float]
) -> bool:
    return all(
        judge_s1(summarize_errors(rows, references)) == "passed"
        for models in conditions.values()
        for rows in models.values()
    )


def loss_change(
    pairs: Sequence[tuple[ModelEstimates, ModelEstimates]], references: Mapping[str, float]
) -> MeanInterval:
    """損失的變化（步/分，正值表示變差），以參與者為單位；每個元素是一種條件的（前, 後）。"""

    by_person: dict[str, list[float]] = {}
    for before, after in pairs:
        if before.keys() != after.keys():
            raise ValueError("both sides need the same models")
        for model, rows in after.items():
            original = {e.clip_key: e for e in before[model]}
            for e in rows:
                reference = references[e.clip_key]
                change = clip_loss(e, reference) - clip_loss(original[e.clip_key], reference)
                by_person.setdefault(e.participant_id, []).append(change)
    return mean_interval([float(np.mean(changes)) for changes in by_person.values()])


def cadence_shift(before: Sequence[ClipEstimate], after: Sequence[ClipEstimate]) -> CadenceShift:
    old, new = (
        {e.clip_key: e.cadence_steps_min for e in rows if e.cadence_steps_min is not None}
        for rows in (before, after)
    )
    shifts = [abs(new[key] - old[key]) for key in old.keys() & new.keys()]
    return CadenceShift(
        n_measured_both=len(shifts),
        n_newly_rejected=len(old.keys() - new.keys()),
        n_newly_measured=len(new.keys() - old.keys()),
        median_abs_shift_steps_min=float(np.median(shifts)) if shifts else None,
    )


def shared_severe_clips(
    models: ModelEstimates, references: Mapping[str, float], *, min_models: int = 2
) -> list[str]:
    """至少 ``min_models`` 個模型同時嚴重算錯的走路；這些無法靠模型互相比對發現。"""

    counts: dict[str, int] = {}
    for rows in models.values():
        for e in rows:
            if (
                e.cadence_steps_min is not None
                and abs(e.cadence_steps_min - references[e.clip_key]) > SEVERE_ERROR_STEPS_MIN
            ):
                counts[e.clip_key] = counts.get(e.clip_key, 0) + 1
    return sorted(key for key, count in counts.items() if count >= min_models)


def describe_arm(
    before: Sequence[ClipEstimate], after: Sequence[ClipEstimate], references: Mapping[str, float]
) -> dict[str, Any]:
    """一個模型的誤差、S1 門檻，以及相對於 ``before`` 的變化。"""

    summary = summarize_errors(after, references)
    return {
        **asdict(summary),
        "s1_thresholds": judge_s1(summary),
        "loss_change": asdict(loss_change([({"": before}, {"": after})], references)),
        "cadence_shift": asdict(cadence_shift(before, after)),
    }
