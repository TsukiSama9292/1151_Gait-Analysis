"""抓量測異常：用另一個裁判的步頻檢查骨架步頻（規格 D8、成功標準 S4）。

示警分數是兩個步頻的絕對差距，超過門檻就示警。門檻由其他參與者決定：讓「骨架其實沒有嚴重算錯」的
走路最多只有固定比例被示警，再用到這位參與者身上。骨架自己拒絕的走路沒有數字可檢查，不列入。

裁判量不出步頻時不示警，所以拒絕的嚴重錯誤一定抓不到。拒絕的其他走路算「沒有誤報」，會讓門檻略為
降低，因此拒絕數一律列出。
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from .model_comparison import SEVERE_ERROR_STEPS_MIN, ClipEstimate
from .participant_stats import MeanInterval, mean_interval, sign_flip_p

FLOW, SECOND_SKELETON, CONSTANT = "flow", "second_skeleton", "constant_guess"
JUDGES = (FLOW, SECOND_SKELETON, CONSTANT)
MAX_CLAIM_P = 0.05

Outcome = Literal["alarm", "agrees", "judge_refused"]
S4Verdict = Literal["passed", "failed", "not_testable"]


@dataclass(frozen=True)
class Check:
    """一次檢查；``score_steps_min`` 是兩個步頻的差距，裁判量不出來時為 None。"""

    participant_id: str
    clip_key: str
    condition: str
    model: str
    error_steps_min: float
    score_steps_min: float | None

    @property
    def severe(self) -> bool:
        return self.error_steps_min > SEVERE_ERROR_STEPS_MIN


@dataclass(frozen=True)
class Judgement:
    """一次檢查與它適用的門檻；分數大於門檻才示警。"""

    check: Check
    threshold_steps_min: float

    @property
    def outcome(self) -> Outcome:
        score = self.check.score_steps_min
        if score is None:
            return "judge_refused"
        return "alarm" if score > self.threshold_steps_min else "agrees"

    @property
    def caught(self) -> bool:
        return self.check.severe and self.outcome == "alarm"


@dataclass(frozen=True)
class DetectionSummary:
    """沒有嚴重錯誤（或全部都是）時，對應的比例為 None。

    ``n_severe_judge_agrees`` 是兩者差距在門檻以內，也就是一起算錯而沒被發現。
    ``n_severe_clips`` 是不重複的走路趟數；同一趟在不同條件與模型會重複計算。
    """

    n_checked: int
    n_judge_refused: int
    n_severe: int
    n_severe_clips: int
    n_participants_with_severe: int
    n_caught: int
    n_severe_judge_refused: int
    n_severe_judge_agrees: int
    detection_rate: float | None
    n_false_alarms: int
    false_alarm_rate: float | None


@dataclass(frozen=True)
class S4Result:
    """``verdict`` 是凍結的標準：光流抓到的數量多於第二個骨架。

    兩個裁判一樣好時，約有一半機率達標，所以另外以 ``claim_supported`` 決定能不能說光流有價值：
    達標、抓到的比猜固定步頻多，而且參與者層級的檢定 p 值小於 0.05。
    ``extra_caught_by_participant`` 是光流減第二個骨架；檢定的門檻由其他人決定，所以只能當參考。
    """

    verdict: S4Verdict
    reason: str | None = None
    caught: Mapping[str, int] | None = None
    false_alarm_rate: Mapping[str, float | None] | None = None
    caught_only_by_flow: int | None = None
    caught_only_by_second_skeleton: int | None = None
    extra_caught_by_participant: Mapping[str, int] | None = None
    extra_caught_interval: MeanInterval | None = None
    participant_sign_flip_p: float | None = None
    more_than_constant_guess: bool | None = None
    claim_supported: bool = False


def make_checks(
    condition: str,
    checked: Sequence[ClipEstimate],
    judge: Sequence[ClipEstimate],
    references: Mapping[str, float],
) -> list[Check]:
    """``checked`` 每個量得出來的步頻各一筆。"""

    judged = {estimate.clip_key: estimate.cadence_steps_min for estimate in judge}
    checks = []
    for estimate in checked:
        cadence = estimate.cadence_steps_min
        if cadence is None:
            continue
        other = judged[estimate.clip_key]
        checks.append(
            Check(
                participant_id=estimate.participant_id,
                clip_key=estimate.clip_key,
                condition=condition,
                model=estimate.model,
                error_steps_min=abs(cadence - references[estimate.clip_key]),
                score_steps_min=None if other is None else abs(cadence - other),
            )
        )
    return checks


def alarm_threshold(checks: Sequence[Check], false_alarm_rate: float) -> float:
    """沒有嚴重算錯的走路中，分數大於門檻的比例不超過 ``false_alarm_rate`` 的最小門檻。"""

    if not 0.0 < false_alarm_rate < 1.0:
        raise ValueError("false_alarm_rate must be within (0, 1)")
    acceptable = [check.score_steps_min for check in checks if not check.severe]
    if not acceptable:
        raise ValueError("a threshold needs at least one acceptable measurement")
    # 裁判拒絕時不會示警，排序上等於完全吻合。
    ordered = sorted(0.0 if score is None else score for score in acceptable)
    allowed = math.floor(false_alarm_rate * len(ordered) + 1e-9)
    return ordered[len(ordered) - 1 - allowed]


def judge_held_out(
    tuning: Sequence[Check], tested: Sequence[Check], false_alarm_rate: float
) -> list[Judgement]:
    """``tested`` 每筆的門檻，由 ``tuning`` 中同一個模型、其他參與者的檢查決定。"""

    thresholds: dict[tuple[str, str], float] = {}
    judgements = []
    for check in tested:
        key = (check.model, check.participant_id)
        if key not in thresholds:
            others = [
                other
                for other in tuning
                if other.model == check.model and other.participant_id != check.participant_id
            ]
            thresholds[key] = alarm_threshold(others, false_alarm_rate)
        judgements.append(Judgement(check, thresholds[key]))
    return judgements


def summarize_judgements(judgements: Sequence[Judgement]) -> DetectionSummary:
    severe = [one for one in judgements if one.check.severe]
    acceptable = [one for one in judgements if not one.check.severe]
    outcomes = [one.outcome for one in severe]
    n_caught = outcomes.count("alarm")
    n_false = sum(one.outcome == "alarm" for one in acceptable)
    return DetectionSummary(
        n_checked=len(judgements),
        n_judge_refused=sum(one.outcome == "judge_refused" for one in judgements),
        n_severe=len(severe),
        n_severe_clips=len({one.check.clip_key for one in severe}),
        n_participants_with_severe=len({one.check.participant_id for one in severe}),
        n_caught=n_caught,
        n_severe_judge_refused=outcomes.count("judge_refused"),
        n_severe_judge_agrees=outcomes.count("agrees"),
        detection_rate=n_caught / len(severe) if severe else None,
        n_false_alarms=n_false,
        false_alarm_rate=n_false / len(acceptable) if acceptable else None,
    )


def judge_s4(
    judgements: Mapping[str, Sequence[Judgement]], *, degradation_matters: bool
) -> S4Result:
    """``judgements`` 是每個裁判對相同檢查的結果，順序必須相同。

    ``degradation_matters`` 是劣化關卡（規格 D3）的判定；不影響步頻時 S4 無法檢驗。
    """

    flow, second = judgements[FLOW], judgements[SECOND_SKELETON]
    if not degradation_matters:
        return S4Result("not_testable", "degradation_does_not_affect_cadence")
    if not any(one.check.severe for one in flow):
        return S4Result("not_testable", "no_severe_errors")
    summaries = {judge: summarize_judgements(own) for judge, own in judgements.items()}
    caught = {judge: own.n_caught for judge, own in summaries.items()}
    pairs = list(zip(flow, second, strict=True))
    # 沒有嚴重錯誤的人沒有機會分出高下，差距為 0。
    extra = dict.fromkeys((one.check.participant_id for one in flow), 0)
    for ours, theirs in pairs:
        extra[ours.check.participant_id] += ours.caught - theirs.caught
    differences = [float(value) for value in extra.values()]
    p_value = sign_flip_p(differences)
    passed = caught[FLOW] > caught[SECOND_SKELETON]
    beats_guess = caught[FLOW] > caught[CONSTANT]
    return S4Result(
        verdict="passed" if passed else "failed",
        caught=caught,
        false_alarm_rate={judge: own.false_alarm_rate for judge, own in summaries.items()},
        caught_only_by_flow=sum(a.caught and not b.caught for a, b in pairs),
        caught_only_by_second_skeleton=sum(b.caught and not a.caught for a, b in pairs),
        extra_caught_by_participant=extra,
        extra_caught_interval=mean_interval(differences),
        participant_sign_flip_p=p_value,
        more_than_constant_guess=beats_guess,
        claim_supported=passed and beats_guess and p_value < MAX_CLAIM_P,
    )
