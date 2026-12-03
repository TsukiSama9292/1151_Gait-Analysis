"""Cross-model agreement versus true cadence error.

Three pose models can agree with each other and still be wrong together. This
module quantifies that distinction for complete three-model clips: the
between-model cadence range is compared with the largest absolute error against
the reference, and the common-mode failure definition is reused from the fusion
gate. Agreement is reported as a warning signal, never as proof of correctness.

The module is pure: it takes typed predictions and fusion clips and returns
typed observations and a report. File I/O and provenance live in the runner.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .errors import StageError
from .evaluation import (
    MODEL_ORDER,
    EvaluationConfig,
    FusionClipRecord,
    all_models_exceed_error_threshold,
    build_units,
)
from .fusion import COMMON_MODE_RISK_FLAG
from .reliability import (
    ClusteredSpearman,
    ReliabilityPrediction,
    clustered_spearman_interval,
)
from .validation import (
    require_finite,
    require_non_negative_finite,
    require_positive_finite,
)

DEFAULT_EVALUATION_CONFIG = EvaluationConfig()
MIN_FAILURE_RATE_CASES = 5


@dataclass(frozen=True)
class AgreementObservation:
    """One complete three-model clip with its disagreement and true error."""

    clip_key: str
    participant_id: str
    reference_cadence_steps_min: float
    models: tuple[str, str, str]
    cadence_steps_min: tuple[float, float, float]
    abs_errors_steps_min: tuple[float, float, float]
    ess: float
    common_mode_risk: bool
    common_mode_failure: bool

    def __post_init__(self) -> None:
        if not self.clip_key or not self.participant_id:
            raise ValueError("clip and participant identifiers must not be empty")
        if not math.isfinite(self.reference_cadence_steps_min) or (
            self.reference_cadence_steps_min <= 0.0
        ):
            raise ValueError("reference cadence must be a finite positive number")
        if tuple(self.models) != MODEL_ORDER:
            raise ValueError(f"agreement observations need exactly {MODEL_ORDER}")
        lengths = {
            len(self.cadence_steps_min),
            len(self.abs_errors_steps_min),
            len(self.models),
        }
        if lengths != {len(MODEL_ORDER)}:
            raise ValueError("agreement model, cadence, and error lengths must agree")
        for cadence, error in zip(self.cadence_steps_min, self.abs_errors_steps_min, strict=True):
            require_positive_finite("cadence_steps_min", cadence)
            require_non_negative_finite("abs_error_steps_min", error)
            expected = abs(cadence - self.reference_cadence_steps_min)
            if not math.isclose(error, expected, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError(
                    f"absolute error does not match the reference cadence for {self.clip_key}"
                )
        if not math.isfinite(self.ess) or self.ess < 1.0 - 1e-9:
            raise ValueError("effective sample size must be at least 1")
        if not isinstance(self.common_mode_risk, bool):
            raise ValueError("common_mode_risk must be a bool")
        if not isinstance(self.common_mode_failure, bool):
            raise ValueError("common_mode_failure must be a bool")

    @property
    def cadence_range_steps_min(self) -> float:
        return max(self.cadence_steps_min) - min(self.cadence_steps_min)

    @property
    def max_abs_error_steps_min(self) -> float:
        return max(self.abs_errors_steps_min)


@dataclass(frozen=True)
class AgreementInterval:
    """A point estimate with an optional participant-clustered interval.

    ``n_bootstrap_valid`` counts valid resampled replicates behind the interval,
    not clips. The report-level ``n_clips`` and ``n_participants`` carry the
    sample size.
    """

    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    n_bootstrap_valid: int
    reason: str | None = None

    def __post_init__(self) -> None:
        if self.n_bootstrap_valid < 0:
            raise ValueError("interval n_bootstrap_valid must be non-negative")
        if (self.ci_low is None) != (self.ci_high is None):
            raise ValueError("interval bounds must be present together")
        for value in (self.estimate, self.ci_low, self.ci_high):
            if value is not None:
                require_finite("agreement interval", value)
                if not -1.0 <= value <= 1.0:
                    raise ValueError("agreement interval values must be within [-1, 1]")
        if self.ci_low is not None and self.ci_high is not None and self.ci_low > self.ci_high:
            raise ValueError("interval low bound exceeds its high bound")
        if self.estimate is None and self.ci_low is not None:
            raise ValueError("an interval without a point estimate is not reported")
        if self.estimate is None and self.n_bootstrap_valid != 0:
            raise ValueError("an empty interval must not carry valid samples")
        if self.estimate is None and not self.reason:
            raise ValueError("an absent estimate needs a reason")
        if self.estimate is not None and self.ci_low is None and not self.reason:
            raise ValueError("an estimate without interval bounds needs a reason")
        if self.estimate is not None and self.ci_low is not None and self.reason is not None:
            raise ValueError("an estimated interval must not carry an absence reason")


@dataclass(frozen=True)
class AgreementReport:
    """Agreement rows, rank association, and common-mode case accounting."""

    observations: tuple[AgreementObservation, ...]
    overall: AgreementInterval
    within_subject: AgreementInterval
    median_cadence_range_steps_min: float | None
    median_max_abs_error_steps_min: float | None
    common_mode_cases: tuple[AgreementObservation, ...]
    heuristic_risk_clip_keys: tuple[str, ...]

    def __post_init__(self) -> None:
        keys = [row.clip_key for row in self.observations]
        if len(set(keys)) != len(keys):
            raise ValueError("agreement observations contain duplicate clip keys")
        if self.median_cadence_range_steps_min is None:
            if self.observations:
                raise ValueError("a non-empty report needs a median cadence range")
        else:
            require_non_negative_finite(
                "median_cadence_range_steps_min", self.median_cadence_range_steps_min
            )
        if self.median_max_abs_error_steps_min is None:
            if self.observations:
                raise ValueError("a non-empty report needs a median maximum error")
        else:
            require_non_negative_finite(
                "median_max_abs_error_steps_min", self.median_max_abs_error_steps_min
            )
        if not set(case.clip_key for case in self.common_mode_cases) <= set(keys):
            raise ValueError("common-mode cases must come from the observation rows")
        if not all(case.common_mode_failure for case in self.common_mode_cases):
            raise ValueError("common-mode cases must carry the failure flag")
        if not set(self.heuristic_risk_clip_keys) <= set(keys):
            raise ValueError("heuristic risk flags must come from the observation rows")
        by_key = {row.clip_key: row for row in self.observations}
        if not all(by_key[key].common_mode_risk for key in self.heuristic_risk_clip_keys):
            raise ValueError("heuristic risk keys must carry the risk flag")

    @property
    def n_clips(self) -> int:
        return len(self.observations)

    @property
    def n_participants(self) -> int:
        return len({row.participant_id for row in self.observations})

    @property
    def n_common_mode_failures(self) -> int:
        return len(self.common_mode_cases)

    @property
    def n_heuristic_risk_flags(self) -> int:
        return len(self.heuristic_risk_clip_keys)


@dataclass(frozen=True)
class HeuristicFlagSummary:
    """Rule-based common-mode risk flags across all clips and complete cases."""

    n_clips_total: int
    n_flagged_total: int
    n_complete_case_clips: int
    n_flagged_complete_case: int
    flagged_clip_keys: tuple[str, ...]

    def __post_init__(self) -> None:
        counts = (
            self.n_clips_total,
            self.n_flagged_total,
            self.n_complete_case_clips,
            self.n_flagged_complete_case,
        )
        if any(value < 0 for value in counts):
            raise ValueError("heuristic flag counts must be non-negative")
        if self.n_flagged_total > self.n_clips_total:
            raise ValueError("flagged clips cannot exceed all clips")
        if self.n_flagged_complete_case > self.n_complete_case_clips:
            raise ValueError("flagged complete cases cannot exceed complete cases")
        if len(self.flagged_clip_keys) != self.n_flagged_total:
            raise ValueError("flagged clip keys must match the flagged total")


def is_common_mode_failure(
    abs_errors_steps_min: Sequence[float],
    ess: float,
    config: EvaluationConfig = DEFAULT_EVALUATION_CONFIG,
) -> bool:
    """Whether every model exceeds the error threshold while ESS still passes.

    The error comparison is strict, matching the fusion gate's
    ``> threshold`` rule; ESS uses ``>= min_ess`` because the gate abstains only
    below the minimum.
    """

    errors = tuple(float(value) for value in abs_errors_steps_min)
    if len(errors) != len(MODEL_ORDER):
        raise StageError(
            "agreement",
            f"common-mode failure needs exactly {len(MODEL_ORDER)} model errors",
        )
    for value in errors:
        require_non_negative_finite("abs_error_steps_min", value)
    if not math.isfinite(ess) or ess < 1.0 - 1e-9:
        raise StageError("agreement", "effective sample size must be at least 1")
    return all_models_exceed_error_threshold(
        errors, config.confidence_error_threshold_steps_min
    ) and (ess >= config.min_ess)


def build_agreement_observations(
    predictions: Sequence[ReliabilityPrediction],
    clips: Sequence[FusionClipRecord],
    config: EvaluationConfig = DEFAULT_EVALUATION_CONFIG,
) -> tuple[AgreementObservation, ...]:
    """Join reliability rows to fusion clips and keep complete three-model clips.

    The complete-case join, duplicate checks, participant checks, reference
    consistency, and fusion/reliability cadence parity are owned by
    :func:`gait_analysis.evaluation.build_units`. This function adds the
    per-model absolute-error check and the agreement-specific fields.
    """

    clip_rows = list(clips)
    clip_keys = [clip.clip_key for clip in clip_rows]
    if len(set(clip_keys)) != len(clip_keys):
        raise StageError("agreement", "fusion clips contain duplicate clip keys")
    clips_by_key = {clip.clip_key: clip for clip in clip_rows}
    prediction_by_key: dict[tuple[str, str], ReliabilityPrediction] = {}
    for prediction in predictions:
        if prediction.clip_key not in clips_by_key:
            raise StageError(
                "agreement",
                f"reliability prediction references an unknown clip: {prediction.clip_key}",
            )
        key = (prediction.clip_key, prediction.model)
        if key in prediction_by_key:
            raise StageError("agreement", f"duplicate reliability prediction: {key}")
        prediction_by_key[key] = prediction

    if not any(clip.is_complete_case(config.models) for clip in clip_rows):
        return ()
    try:
        units, _ = build_units(clip_rows, predictions, config)
    except StageError as exc:
        raise StageError("agreement", exc.reason) from exc

    observations: list[AgreementObservation] = []
    for unit in units:
        clip = clips_by_key[unit.clip_key]
        cadences: list[float] = []
        errors: list[float] = []
        for model in MODEL_ORDER:
            prediction = prediction_by_key[(unit.clip_key, model)]
            expected_error = abs(
                prediction.cadence_steps_min - prediction.reference_cadence_steps_min
            )
            if not math.isclose(
                prediction.abs_error_steps_min,
                expected_error,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise StageError(
                    "agreement",
                    f"absolute error is inconsistent for {unit.clip_key} model {model}",
                )
            cadences.append(prediction.cadence_steps_min)
            errors.append(prediction.abs_error_steps_min)
        try:
            observation = AgreementObservation(
                clip_key=unit.clip_key,
                participant_id=unit.participant_id,
                reference_cadence_steps_min=unit.reference_cadence_steps_min,
                models=MODEL_ORDER,
                cadence_steps_min=tuple(cadences),
                abs_errors_steps_min=tuple(errors),
                ess=clip.ess,
                common_mode_risk=COMMON_MODE_RISK_FLAG in clip.flags,
                common_mode_failure=is_common_mode_failure(errors, clip.ess, config),
            )
        except ValueError as exc:
            raise StageError(
                "agreement",
                f"invalid agreement observation for {unit.clip_key}: {exc}",
            ) from exc
        observations.append(observation)
    return tuple(observations)


def summarize_heuristic_flags(
    clips: Sequence[FusionClipRecord],
) -> HeuristicFlagSummary:
    """Count rule-based risk flags without treating them as a validated detector."""

    rows = list(clips)
    keys = [clip.clip_key for clip in rows]
    if len(set(keys)) != len(keys):
        raise StageError("agreement", "fusion clips contain duplicate clip keys")
    complete = {clip.clip_key for clip in rows if clip.is_complete_case()}
    flagged = tuple(sorted(clip.clip_key for clip in rows if COMMON_MODE_RISK_FLAG in clip.flags))
    return HeuristicFlagSummary(
        n_clips_total=len(rows),
        n_flagged_total=len(flagged),
        n_complete_case_clips=len(complete),
        n_flagged_complete_case=sum(key in complete for key in flagged),
        flagged_clip_keys=flagged,
    )


def analyze_agreement(
    observations: Sequence[AgreementObservation],
    config: EvaluationConfig = DEFAULT_EVALUATION_CONFIG,
) -> AgreementReport:
    """Compute rank association, clustered intervals, and common-mode accounting.

    Rows are sorted by ``clip_key`` first so the bootstrap draws and the report
    do not depend on the caller's input order.
    """

    rows = tuple(sorted(observations, key=lambda row: row.clip_key))
    keys = [row.clip_key for row in rows]
    if len(set(keys)) != len(keys):
        raise StageError("agreement", "agreement observations contain duplicate clip keys")
    for row in rows:
        expected = is_common_mode_failure(row.abs_errors_steps_min, row.ess, config)
        if row.common_mode_failure != expected:
            raise StageError(
                "agreement",
                f"common-mode failure flag disagrees with the gate for {row.clip_key}",
            )
    if not rows:
        empty = AgreementInterval(
            estimate=None,
            ci_low=None,
            ci_high=None,
            n_bootstrap_valid=0,
            reason="no complete-case clips",
        )
        return AgreementReport(
            observations=(),
            overall=empty,
            within_subject=empty,
            median_cadence_range_steps_min=None,
            median_max_abs_error_steps_min=None,
            common_mode_cases=(),
            heuristic_risk_clip_keys=(),
        )

    ranges = np.asarray([row.cadence_range_steps_min for row in rows], dtype=float)
    errors = np.asarray([row.max_abs_error_steps_min for row in rows], dtype=float)
    participants = np.asarray([row.participant_id for row in rows], dtype=object)

    overall = clustered_spearman_interval(
        ranges,
        errors,
        participants,
        config,
        within_subject=False,
        stage="agreement",
    )
    within = clustered_spearman_interval(
        ranges,
        errors,
        participants,
        config,
        within_subject=True,
        stage="agreement",
    )
    overall_interval = _agreement_interval(
        overall,
        absent_reason="rank estimate is not estimable from the observed rows",
        ci_absent_reason=("fewer than two participant clusters or no valid bootstrap replicates"),
    )
    within_interval = _agreement_interval(
        within,
        absent_reason=(
            "within-subject rank estimate is not estimable; each participant needs "
            "variation across at least two clips"
        ),
        ci_absent_reason=("fewer than two participant clusters or no valid bootstrap replicates"),
    )

    cases = tuple(row for row in rows if row.common_mode_failure)
    risk_keys = tuple(sorted(row.clip_key for row in rows if row.common_mode_risk))
    return AgreementReport(
        observations=rows,
        overall=overall_interval,
        within_subject=within_interval,
        median_cadence_range_steps_min=float(np.median(ranges)),
        median_max_abs_error_steps_min=float(np.median(errors)),
        common_mode_cases=cases,
        heuristic_risk_clip_keys=risk_keys,
    )


def common_mode_failure_rate(n_cases: int, n_clips: int) -> tuple[float | None, str | None]:
    """Report a common-mode failure rate only above a descriptive case floor.

    The floor is a reporting convention, not a validated clinical threshold.
    Below it the count is still reported, but a rate would imply precision the
    observation does not have.
    """

    if n_cases < 0 or n_clips < 0 or n_cases > n_clips:
        raise StageError(
            "agreement",
            f"invalid common-mode counts: {n_cases} cases out of {n_clips} clips",
        )
    if n_cases < MIN_FAILURE_RATE_CASES:
        return None, (
            f"only {n_cases} observed common-mode case(s); fewer than the descriptive "
            f"minimum of {MIN_FAILURE_RATE_CASES} needed to report a rate"
        )
    return n_cases / n_clips, None


def _agreement_interval(
    interval: ClusteredSpearman,
    *,
    absent_reason: str,
    ci_absent_reason: str,
) -> AgreementInterval:
    if interval.estimate is None:
        reason = absent_reason
    elif interval.ci_low is None:
        reason = ci_absent_reason
    else:
        reason = None
    return AgreementInterval(
        estimate=interval.estimate,
        ci_low=interval.ci_low,
        ci_high=interval.ci_high,
        n_bootstrap_valid=interval.n_valid,
        reason=reason,
    )
