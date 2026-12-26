"""光流步頻和臨床量表的趨勢，是否與參考步頻的趨勢相近（工單 17）。

原資料集論文已用同一批人報告過步頻和量表的相關，所以這裡是重現檢查，不是新發現。只看平均
步頻與三個量表，全部列出，不做顯著性檢定，也不是診斷或跌倒預測。
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from statistics import fmean

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .errors import StageError
from .participant_stats import BootstrapConfig, resample_participants

# 欄名依資料集原檔，去掉前後空白。
SCALE_COLUMNS = {"poma_gait": "POMA-Gait", "bbs": "BBS", "tug_s": "TUG (s)"}
MIN_WALKS = 3
_NORMAL_975 = 1.959964


@dataclass(frozen=True)
class WalkCadence:
    """同一趟走路的光流步頻，以及這位參與者的參考步頻；只收光流量得出來的走路。"""

    participant_id: str
    flow_steps_min: float
    reference_steps_min: float


@dataclass(frozen=True)
class PersonCadence:
    flow_steps_min: float
    reference_steps_min: float


@dataclass(frozen=True)
class Trend:
    """Spearman 等級相關；數值全部相同時為 None。

    ``*_interval`` 是 Bonett–Wright 近似的 95% 信賴區間。``difference_interval`` 是重抽參與者求
    「光流減參考值」的區間；抽到數值全部相同而算不出來的次數是 ``n_resamples_skipped``。
    """

    scale: str
    n_participants: int
    flow_rho: float | None
    flow_interval: tuple[float, float] | None
    reference_rho: float | None
    reference_interval: tuple[float, float] | None
    difference: float | None
    difference_interval: tuple[float, float] | None
    n_resamples_skipped: int


def load_scales(path: str | Path) -> dict[str, dict[str, float]]:
    """讀參與者的量表分數；表格下方的統計列與說明文字不是參與者，略過。"""

    # 全部當文字讀，編號才不會因為有空白列而變成 1.0。
    table = pd.read_excel(path, dtype=str)
    table.columns = [str(name).strip() for name in table.columns]
    missing = {"Participant No.", *SCALE_COLUMNS.values()} - set(table.columns)
    if missing:
        raise StageError("evaluation", f"clinical table is missing {sorted(missing)}")
    scales = {}
    for row in table.to_dict("records"):
        number = str(row["Participant No."]).strip()
        if not number.isdecimal():
            continue
        person = f"OAW{int(number):02d}"
        if person in scales:
            raise StageError("evaluation", "clinical table lists a participant twice")
        scores = pd.to_numeric(
            pd.Series({name: row[column] for name, column in SCALE_COLUMNS.items()}),
            errors="coerce",
        )
        # 缺分數的人留到用到時才報錯，不影響沒有步頻的人。
        scales[person] = {name: float(value) for name, value in scores.items()}
    return scales


def average_by_person(walks: Sequence[WalkCadence]) -> dict[str, PersonCadence]:
    """每人各趟步頻的平均；趟數不足的人不列入。"""

    grouped: dict[str, list[WalkCadence]] = defaultdict(list)
    for walk in walks:
        grouped[walk.participant_id].append(walk)
    return {
        person: PersonCadence(
            fmean(walk.flow_steps_min for walk in own),
            fmean(walk.reference_steps_min for walk in own),
        )
        for person, own in grouped.items()
        if len(own) >= MIN_WALKS
    }


def measure_trends(
    cadences: Mapping[str, PersonCadence],
    scales: Mapping[str, Mapping[str, float]],
    bootstrap: BootstrapConfig,
) -> list[Trend]:
    """每個量表一筆，順序固定。"""

    absent = cadences.keys() - scales.keys()
    absent |= {
        person
        for person in cadences.keys() - absent
        if not all(map(isfinite, scales[person].values()))
    }
    if absent:
        raise StageError("evaluation", f"{len(absent)} participants lack clinical scores")
    if len(cadences) < 3:
        raise StageError("evaluation", "fewer than three participants have enough walks")
    return [
        _measure_trend(
            scale,
            [
                (own.flow_steps_min, own.reference_steps_min, scales[person][scale])
                for person, own in sorted(cadences.items())
            ],
            bootstrap,
        )
        for scale in SCALE_COLUMNS
    ]


def _measure_trend(
    scale: str, people: Sequence[tuple[float, float, float]], bootstrap: BootstrapConfig
) -> Trend:
    flow, reference = _spearman(people, 0), _spearman(people, 1)
    skipped = 0

    def difference(sample: Sequence[tuple[float, float, float]]) -> tuple[float] | None:
        nonlocal skipped
        one, other = _spearman(sample, 0), _spearman(sample, 1)
        if one is None or other is None:
            skipped += 1
            return None
        return (one - other,)

    limits = resample_participants(people, difference, bootstrap)
    known = flow is not None and reference is not None
    return Trend(
        scale=scale,
        n_participants=len(people),
        flow_rho=flow,
        flow_interval=_rank_interval(flow, len(people)),
        reference_rho=reference,
        reference_interval=_rank_interval(reference, len(people)),
        difference=flow - reference if known else None,
        difference_interval=limits[0] if known and limits else None,
        n_resamples_skipped=skipped,
    )


def _spearman(people: Sequence[tuple[float, float, float]], column: int) -> float | None:
    # 平均值只差浮點誤差時應算同分，不能排出名次。
    first = rankdata(np.round([person[column] for person in people], 6))
    second = rankdata([person[2] for person in people])
    if len(people) < 3 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return None
    return float(np.corrcoef(first, second)[0, 1])


def _rank_interval(rho: float | None, n: int) -> tuple[float, float] | None:
    """Bonett 與 Wright（2000）：Fisher 轉換後的標準誤為 sqrt((1 + rho² / 2) / (n − 3))。"""

    if rho is None or n <= 3 or abs(rho) >= 1.0 - 1e-12:
        return None
    half = _NORMAL_975 * np.sqrt((1.0 + rho**2 / 2.0) / (n - 3))
    return float(np.tanh(np.arctanh(rho) - half)), float(np.tanh(np.arctanh(rho) + half))
