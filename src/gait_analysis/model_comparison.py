"""姿態模型比較：相同走路、相同區間、相同步頻演算法，和參考步頻比誤差。

比較只描述現況，不選模型、不調參數。舊模型的骨架座標由資料集提供，新模型由本專案在
原始影片上執行。
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .participant_stats import MeanInterval, mean_interval
from .walker import ClipIdentity

SEVERE_ERROR_STEPS_MIN = 20.0
# 被拒絕與嚴重算錯的損失（規格 D5）：算錯又沒發現，比量不出來更糟。
REJECTED_LOSS_STEPS_MIN = 20.0
SEVERE_LOSS_STEPS_MIN = 40.0
CLIP_GROUPS = ("front", "back", "top", "bottom")


@dataclass(frozen=True)
class ClipEstimate:
    """一個模型在一趟走路的結果；沒有步頻時附原因。"""

    model: str
    clip_key: str
    cadence_steps_min: float | None
    reason: str | None = None
    flags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (self.cadence_steps_min is None) == (self.reason is None):
            raise ValueError("an estimate needs either a cadence or a reason")

    @property
    def participant_id(self) -> str:
        return ClipIdentity.from_key(self.clip_key).participant_id


@dataclass(frozen=True)
class ErrorSummary:
    """誤差單位為步/分；沒有任何步頻時誤差為 None。

    ``mae_steps_min`` 每趟走路權重相同；``participant_mae_steps_min`` 先算每人的平均，
    再對人平均。``n_severe`` 是誤差超過 20 步/分的趟數。``flags`` 是量得出步頻、但帶有
    示警標記的趟數。``n_severe_or_rejected`` 把量不出來也算進去，拒絕困難的走路不會讓
    數字變好看。
    """

    n_clips: int
    n_measured: int
    n_severe: int
    n_severe_or_rejected: int
    n_participants: int
    mae_steps_min: float | None
    participant_mae_steps_min: float | None
    participant_mae_interval: MeanInterval | None
    median_signed_error_steps_min: float | None
    rejected: dict[str, int]
    flags: dict[str, int]


def load_references(path: str | Path) -> dict[str, float]:
    """期末報告所用走路的參考步頻（步/分）。"""

    references: dict[str, float] = {}
    for row in json.loads(Path(path).read_text(encoding="utf-8"))["predictions"]:
        value = references.setdefault(row["clip_key"], row["reference_cadence_steps_min"])
        if value != row["reference_cadence_steps_min"]:
            raise ValueError(f"conflicting reference cadence for {row['clip_key']}")
    return references


def clip_groups(clip_key: str) -> tuple[str, str]:
    """（相機位置, 走路方向），分組報告用。"""

    clip = ClipIdentity.from_key(clip_key)
    return clip.camera_position, clip.walking_direction


def clip_loss(estimate: ClipEstimate, reference_steps_min: float) -> float:
    """誤差絕對值；被拒絕算 20，超過 20 算 40（步/分）。"""

    if estimate.cadence_steps_min is None:
        return REJECTED_LOSS_STEPS_MIN
    error = abs(estimate.cadence_steps_min - reference_steps_min)
    return SEVERE_LOSS_STEPS_MIN if error > SEVERE_ERROR_STEPS_MIN else error


def summarize_errors(
    estimates: Sequence[ClipEstimate], references: Mapping[str, float]
) -> ErrorSummary:
    """單一模型的誤差；``references`` 是每趟的參考步頻（步/分）。"""

    measured = [e for e in estimates if e.cadence_steps_min is not None]
    signed = np.array([e.cadence_steps_min - references[e.clip_key] for e in measured])
    by_person: dict[str, list[float]] = {}
    for estimate, error in zip(measured, signed, strict=True):
        by_person.setdefault(estimate.participant_id, []).append(abs(float(error)))
    person_mae = [float(np.mean(errors)) for errors in by_person.values()]
    n_severe = int((np.abs(signed) > SEVERE_ERROR_STEPS_MIN).sum())
    return ErrorSummary(
        n_clips=len(estimates),
        n_measured=len(measured),
        n_severe=n_severe,
        n_severe_or_rejected=n_severe + len(estimates) - len(measured),
        n_participants=len(by_person),
        mae_steps_min=float(np.abs(signed).mean()) if measured else None,
        participant_mae_steps_min=float(np.mean(person_mae)) if measured else None,
        participant_mae_interval=mean_interval(person_mae) if measured else None,
        median_signed_error_steps_min=float(np.median(signed)) if measured else None,
        rejected=dict(sorted(Counter(e.reason for e in estimates if e.reason).items())),
        flags=dict(sorted(Counter(flag for e in measured for flag in e.flags).items())),
    )


def compare_models(
    estimates: Sequence[ClipEstimate], references: Mapping[str, float], clip_keys: Collection[str]
) -> dict[str, ErrorSummary]:
    """每個模型在 ``clip_keys`` 的誤差。每個模型都必須對每趟有結果或原因。"""

    summaries = {}
    for model in dict.fromkeys(e.model for e in estimates):
        own = [e for e in estimates if e.model == model and e.clip_key in clip_keys]
        if sorted(e.clip_key for e in own) != sorted(clip_keys):
            raise ValueError(f"{model} does not cover every clip exactly once")
        summaries[model] = summarize_errors(own, references)
    return summaries


def commonly_measured(estimates: Sequence[ClipEstimate]) -> set[str]:
    """所有模型都量得出步頻的走路。"""

    keys = {e.clip_key for e in estimates}
    return keys - {e.clip_key for e in estimates if e.cadence_steps_min is None}


def constant_guess(references: Mapping[str, float]) -> list[ClipEstimate]:
    """完全不看影片的對照：猜其他參與者參考步頻的中位數。"""

    people = {key: ClipIdentity.from_key(key).participant_id for key in references}
    if len(set(people.values())) < 2:
        raise ValueError("a constant guess needs at least two participants")
    return [
        ClipEstimate(
            "constant guess",
            key,
            float(np.median([v for k, v in references.items() if people[k] != people[key]])),
        )
        for key in references
    ]
