"""Health&Gait 光流測試：固定參考值的排除規則與分組，再彙整每人每種速度的誤差。

重要限制（原論文說明）：參考步頻由 OptoGait 先量，影片是之後另外錄的，兩者不是同一次走路。
因此和參考值的差距包含「同一個人每次走得不一樣」，不能當成純粹的量測誤差。另外列出光流和同一段
影片的骨架差多少，才是讀圖對不對的證據。
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean, median

import numpy as np
import pandas as pd

from .errors import StageError
from .model_comparison import SEVERE_ERROR_STEPS_MIN
from .participant_stats import MeanInterval, mean_interval

SPEEDS = ("UGS", "FGS")
MAX_REFERENCE_MISMATCH_FRAC = 0.10
SENSITIVITY_MISMATCH_FRACS = (0.05, 0.15)
N_TRAIN, N_TEST = 221, 148
OLDER_AGE_YEARS = 60

EXCLUDED_MISSING = "reference_missing"
EXCLUDED_NO_SUPPORT = "support_times_missing"
EXCLUDED_INCONSISTENT = "reference_inconsistent"

type Unit = tuple[str, str]


@dataclass(frozen=True)
class ReferenceCadence:
    """一人一種速度的參考步頻；``implied_steps_min`` 由支撐時間推得，只用來檢查參考值。"""

    participant_id: str
    speed: str
    cadence_steps_min: float | None
    implied_steps_min: float | None
    excluded_reason: str | None


@dataclass(frozen=True)
class CohortSplit:
    train: tuple[str, ...]
    test: tuple[str, ...]

    @property
    def sha256(self) -> str:
        text = "\n".join(["train", *self.train, "test", *self.test])
        return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class UnitErrors:
    """每人每種速度一個數值；``participant_mae`` 先平均同一人的兩種速度，再對人平均。"""

    n_units: int
    n_measured: int
    n_participants: int
    n_severe: int
    mae_steps_min: float | None
    median_error_steps_min: float | None
    median_signed_error_steps_min: float | None
    participant_mae: MeanInterval | None
    correlation: float | None


@dataclass(frozen=True)
class PairedDifference:
    """兩種方法在相同的人與速度上，絕對誤差的差距；負值代表第一種方法比較準。"""

    n_units: int
    participant_mean: MeanInterval | None


@dataclass(frozen=True)
class MethodAgreement:
    """同一段影片中，光流減骨架腳踝距離；只含兩者都量得出來的片段。

    ``limits_of_agreement_steps_min`` 是平均差距加減 1.96 個標準差；同一人的多段影片當成獨立，
    因此範圍可能略窄。``n_half_or_double`` 是比值接近 0.5 或 2（差 15% 以內）的片段數。
    """

    n_clips: int
    n_measured_by_both: int
    n_participants: int
    mean_absolute_difference_steps_min: float | None
    median_signed_difference_steps_min: float | None
    limits_of_agreement_steps_min: tuple[float, float] | None
    n_differ_over_10_steps_min: int
    n_half_or_double: int
    participant_mean_absolute_difference: MeanInterval | None


def check_references(table: pd.DataFrame) -> list[ReferenceCadence]:
    """只看參考資料本身：一步的時間應等於單腳支撐加一半的雙腳支撐時間。"""

    rows = []
    for record in table.sort_values("ID").to_dict("records"):
        for speed in SPEEDS:
            cadence, single_s, double_s = (
                _positive(record.get(f"{name}_{speed}")) for name in ("Cadence", "MonoSP", "BiSP")
            )
            implied = 60.0 / (single_s + double_s / 2.0) if single_s and double_s else None
            rows.append(
                ReferenceCadence(
                    participant_id=str(record["ID"]),
                    speed=speed,
                    cadence_steps_min=cadence,
                    implied_steps_min=implied,
                    excluded_reason=_why_excluded(cadence, implied),
                )
            )
    return rows


def _positive(value: object) -> float | None:
    number = float("nan") if value is None else float(value)  # type: ignore[arg-type]
    return number if np.isfinite(number) and number > 0 else None


def _why_excluded(cadence: float | None, implied: float | None) -> str | None:
    if cadence is None:
        return EXCLUDED_MISSING
    if implied is None:
        return EXCLUDED_NO_SUPPORT
    if not agrees_with_support_times(cadence, implied, MAX_REFERENCE_MISMATCH_FRAC):
        return EXCLUDED_INCONSISTENT
    return None


def agrees_with_support_times(
    cadence_steps_min: float, implied_steps_min: float, max_mismatch_frac: float
) -> bool:
    return abs(implied_steps_min - cadence_steps_min) / cadence_steps_min <= max_mismatch_frac


def split_people(ages: Mapping[str, float | None], *, seed: str) -> CohortSplit:
    """固定比例分成訓練與測試；60 歲以上另外分，讓兩組都有年長者。

    順序由編號與種子的雜湊決定，不受資料列順序影響。
    """

    def order(person: str) -> str:
        return hashlib.sha256(f"{seed}|{person}".encode()).hexdigest()

    older = sorted((who for who, age in ages.items() if _is_older(age)), key=order)
    younger = sorted((who for who, age in ages.items() if not _is_older(age)), key=order)
    test_frac = N_TEST / (N_TRAIN + N_TEST)
    n_test = round(test_frac * len(ages))
    n_older = min(round(test_frac * len(older)), n_test)
    test = older[:n_older] + younger[: n_test - n_older]
    return CohortSplit(train=tuple(sorted(ages.keys() - set(test))), test=tuple(sorted(test)))


def _is_older(age: float | None) -> bool:
    return age is not None and age >= OLDER_AGE_YEARS


def unit_medians(
    clips: Sequence[tuple[Unit, float | None]],
) -> dict[Unit, float | None]:
    """同一人同一種速度的多段影片取中位數；全部都量不出來時為 None。"""

    grouped: dict[Unit, list[float]] = defaultdict(list)
    for unit, cadence in clips:
        measured = grouped[unit]
        if cadence is not None:
            measured.append(cadence)
    return {unit: median(values) if values else None for unit, values in grouped.items()}


def guess_from_others(references: Mapping[Unit, float]) -> dict[Unit, float]:
    """不看影片的對照：猜其他人在同一種速度下的參考步頻中位數。"""

    guesses = {}
    for person, speed in references:
        others = [
            value for (who, pace), value in references.items() if pace == speed and who != person
        ]
        if not others:
            raise StageError("health_gait", "a constant guess needs at least two participants")
        guesses[person, speed] = median(others)
    return guesses


def summarize_units(
    estimates: Mapping[Unit, float | None], references: Mapping[Unit, float]
) -> UnitErrors:
    """``references`` 決定要評估哪些人與速度；沒有估計值的算成量不出來。"""

    pairs = [
        (unit, estimates[unit], reference)
        for unit, reference in references.items()
        if estimates.get(unit) is not None
    ]
    signed = np.array([estimate - reference for _, estimate, reference in pairs])
    by_person: dict[str, list[float]] = defaultdict(list)
    for ((person, _), _, _), error in zip(pairs, signed, strict=True):
        by_person[person].append(abs(float(error)))
    return UnitErrors(
        n_units=len(references),
        n_measured=len(pairs),
        n_participants=len(by_person),
        n_severe=int((np.abs(signed) > SEVERE_ERROR_STEPS_MIN).sum()),
        mae_steps_min=float(np.abs(signed).mean()) if pairs else None,
        median_error_steps_min=float(np.median(np.abs(signed))) if pairs else None,
        median_signed_error_steps_min=float(np.median(signed)) if pairs else None,
        participant_mae=(
            mean_interval([fmean(errors) for errors in by_person.values()]) if pairs else None
        ),
        correlation=_correlation([pair[1] for pair in pairs], [pair[2] for pair in pairs]),
    )


def _correlation(first: Sequence[float], second: Sequence[float]) -> float | None:
    if len(first) < 3 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def paired_difference(
    first: Mapping[Unit, float | None],
    second: Mapping[Unit, float | None],
    references: Mapping[Unit, float],
) -> PairedDifference:
    """只比較兩種方法都量得出來的人與速度，避免其中一種靠拒絕困難的人變好看。"""

    by_person: dict[str, list[float]] = defaultdict(list)
    for unit, reference in references.items():
        one, other = first.get(unit), second.get(unit)
        if one is not None and other is not None:
            by_person[unit[0]].append(abs(one - reference) - abs(other - reference))
    return PairedDifference(
        n_units=sum(len(own) for own in by_person.values()),
        participant_mean=(
            mean_interval([fmean(own) for own in by_person.values()]) if by_person else None
        ),
    )


def summarize_agreement(
    clips: Sequence[tuple[str, float | None, float | None]],
) -> MethodAgreement:
    """每段一筆：參與者、光流步頻、骨架步頻；也可以是任何兩種量法，差距是前者減後者。"""

    pairs = [
        (person, flow, skeleton)
        for person, flow, skeleton in clips
        if flow is not None and skeleton is not None
    ]
    signed = np.array([flow - skeleton for _, flow, skeleton in pairs])
    by_person: dict[str, list[float]] = defaultdict(list)
    for (person, _, _), difference in zip(pairs, signed, strict=True):
        by_person[person].append(abs(float(difference)))
    limits = None
    if len(pairs) > 1:
        centre, spread = float(signed.mean()), 1.96 * float(signed.std(ddof=1))
        limits = (centre - spread, centre + spread)
    return MethodAgreement(
        n_clips=len(clips),
        n_measured_by_both=len(pairs),
        n_participants=len(by_person),
        mean_absolute_difference_steps_min=float(np.abs(signed).mean()) if pairs else None,
        median_signed_difference_steps_min=float(np.median(signed)) if pairs else None,
        limits_of_agreement_steps_min=limits,
        n_differ_over_10_steps_min=int((np.abs(signed) > 10.0).sum()),
        n_half_or_double=sum(_is_half_or_double(flow / skeleton) for _, flow, skeleton in pairs),
        participant_mean_absolute_difference=(
            mean_interval([fmean(own) for own in by_person.values()]) if pairs else None
        ),
    )


def _is_half_or_double(ratio: float) -> bool:
    return any(abs(ratio / factor - 1.0) <= 0.15 for factor in (0.5, 2.0))


def count_reasons(reasons: Sequence[str | None]) -> dict[str, int]:
    return dict(sorted(Counter(reason for reason in reasons if reason).items()))
