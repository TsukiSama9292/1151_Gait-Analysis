"""Participant-level conformal calibration for cadence estimates.

The analysis unit is one participant, not one clip. Each participant's accepted
clip cadences are reduced to a median, the residual is the absolute difference
against the frozen Xsens reference, and leave-one-participant-out conformal
quantiles turn those residuals into intervals for a new participant.

The finite-sample quantile follows the split-conformal rule: with ``m``
calibration residuals and target coverage ``1 - alpha``, use the ``k``-th
smallest absolute residual where ``k = ceil((m + 1) * (1 - alpha))``. When
``k > m`` the interval is not estimable; the maximum residual is never used as
a silent substitute. A 95% interval is therefore not estimable with 11
participants.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.stats import beta

from .errors import StageError
from .evaluation import (
    MODEL_ORDER,
    Interval,
    ParticipantClipValue,
    SubjectError,
    participant_estimates,
)
from .validation import (
    require_finite as _require_finite,
)
from .validation import (
    require_non_negative_finite as _require_non_negative_finite,
)

CalibrationStatus = Literal[
    "supported",
    "supported_too_wide",
    "coverage_below_target",
    "not_estimable",
]
CalibrationRole = Literal["primary", "sensitivity"]
DETECTRON = "Detectron"
DETECTRON_METHOD_ID = "B3"
P2_METHOD_ID = "P2"
COMPLETE_MODELS = MODEL_ORDER
TARGET_LABELS = {0.8: "80", 0.9: "90"}
RANK_EPSILON = 1e-9
RISK_GROUP_MIN_PARTICIPANTS = 5
RISK_SCORE_DEFINITION = (
    "per-participant median of leave-one-subject-out predicted absolute error "
    "(sigma_hat_steps_min) for Detectron clips"
)
RISK_CAVEAT = (
    "Group membership and coverage use the same participants; this is an "
    "apparent descriptive split, not a conditional coverage guarantee for "
    "future participants."
)


def risk_split_rule(min_participants: int) -> str:
    """The frozen median-split rule, including the odd-n assignment."""

    return (
        "sort by (risk score, participant_id); low = first floor(n/2) participants, "
        "high = the rest (for odd n the median participant is in the high group); "
        f"each group needs at least {min_participants} participants"
    )


@dataclass(frozen=True)
class ConformalCalibrationConfig:
    """Frozen calibration settings.

    Coverage targets and their acceptance thresholds were fixed before the
    analysis. Changing one changes the meaning of the reported decision; it is
    not a tuning choice.
    """

    coverage_targets: tuple[float, ...] = (0.8, 0.9)
    min_hits: tuple[int, ...] = (9, 10)
    max_mean_width_steps_min: tuple[float, ...] = (5.0, 8.0)
    expected_participants: int = 11
    expected_primary_clips: int = 88
    expected_sensitivity_clips: int = 97
    confidence: float = 0.95
    bootstrap_replicates: int = 10_000
    bootstrap_seed: int = 20261205
    risk_group_min_participants: int = RISK_GROUP_MIN_PARTICIPANTS

    def __post_init__(self) -> None:
        if len(self.coverage_targets) != len(self.min_hits) or len(self.coverage_targets) != len(
            self.max_mean_width_steps_min
        ):
            raise ValueError("coverage targets, hit thresholds, and width thresholds must align")
        if not self.coverage_targets:
            raise ValueError("at least one coverage target is required")
        if tuple(sorted(self.coverage_targets)) != tuple(self.coverage_targets):
            raise ValueError("coverage targets must be ascending")
        for coverage in self.coverage_targets:
            if not 0.0 < coverage < 1.0:
                raise ValueError("coverage targets must be within (0, 1)")
        if self.expected_participants < 1:
            raise ValueError("expected_participants must be positive")
        if self.expected_primary_clips < 1 or self.expected_sensitivity_clips < 1:
            raise ValueError("expected clip counts must be positive")
        for hits in self.min_hits:
            if not 0 < hits <= self.expected_participants:
                raise ValueError("min_hits must be within [1, expected_participants]")
        for width in self.max_mean_width_steps_min:
            _require_non_negative_finite("max_mean_width_steps_min", width)
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be within (0, 1)")
        if self.bootstrap_replicates < 1:
            raise ValueError("bootstrap_replicates must be at least 1")
        if self.risk_group_min_participants < 1:
            raise ValueError("risk_group_min_participants must be at least 1")

    def criteria_for(self, coverage_target: float) -> tuple[int, float]:
        try:
            index = self.coverage_targets.index(coverage_target)
        except ValueError as exc:
            raise StageError(
                "calibration", f"coverage target {coverage_target} is not configured"
            ) from exc
        return self.min_hits[index], self.max_mean_width_steps_min[index]


@dataclass(frozen=True)
class BinomialInterval:
    successes: int
    n: int
    estimate: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class ParticipantInterval:
    participant_id: str
    n_clips: int
    estimated_cadence_steps_min: float
    reference_cadence_steps_min: float
    abs_error_steps_min: float
    half_width_steps_min: float | None
    width_steps_min: float | None
    low_steps_min: float | None
    high_steps_min: float | None
    covered: bool | None
    estimable: bool

    def __post_init__(self) -> None:
        if not self.participant_id:
            raise ValueError("participant_id must not be empty")
        if self.n_clips < 1:
            raise ValueError("n_clips must be positive")
        _require_finite("estimated_cadence_steps_min", self.estimated_cadence_steps_min)
        _require_finite("reference_cadence_steps_min", self.reference_cadence_steps_min)
        _require_non_negative_finite("abs_error_steps_min", self.abs_error_steps_min)
        if self.estimable:
            if self.covered is None:
                raise ValueError("an estimable interval must record whether it covered")
            if (
                self.half_width_steps_min is None
                or self.width_steps_min is None
                or self.low_steps_min is None
                or self.high_steps_min is None
            ):
                raise ValueError("an estimable interval needs a half width, width, and bounds")
            _require_non_negative_finite("half_width_steps_min", self.half_width_steps_min)
            _require_non_negative_finite("width_steps_min", self.width_steps_min)
            if not math.isclose(
                self.width_steps_min,
                2.0 * self.half_width_steps_min,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("interval width must equal twice the half width")
            _require_finite("low_steps_min", self.low_steps_min)
            _require_finite("high_steps_min", self.high_steps_min)
            if self.low_steps_min > self.high_steps_min:
                raise ValueError("interval low bound exceeds high bound")
            if not math.isclose(
                self.low_steps_min,
                self.estimated_cadence_steps_min - self.half_width_steps_min,
                rel_tol=0.0,
                abs_tol=1e-12,
            ) or not math.isclose(
                self.high_steps_min,
                self.estimated_cadence_steps_min + self.half_width_steps_min,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    "interval bounds must equal the estimate plus or minus the half width"
                )
            if self.covered != (
                self.low_steps_min <= self.reference_cadence_steps_min <= self.high_steps_min
            ):
                raise ValueError(
                    "covered must agree with whether the reference lies inside the bounds"
                )
        elif self.covered is not None:
            raise ValueError("a not-estimable interval must not record a hit")
        elif any(
            value is not None
            for value in (
                self.half_width_steps_min,
                self.width_steps_min,
                self.low_steps_min,
                self.high_steps_min,
            )
        ):
            raise ValueError("a not-estimable interval must not carry bounds")


@dataclass(frozen=True)
class DeploymentInterval:
    coverage_target: float
    n_calibration: int
    quantile_rank: int | None
    half_width_steps_min: float | None
    width_steps_min: float | None
    estimable: bool

    def __post_init__(self) -> None:
        if not 0.0 < self.coverage_target < 1.0:
            raise ValueError("coverage_target must be within (0, 1)")
        if self.n_calibration < 1:
            raise ValueError("n_calibration must be positive")
        if self.estimable:
            if (
                self.quantile_rank is None
                or self.half_width_steps_min is None
                or self.width_steps_min is None
            ):
                raise ValueError(
                    "an estimable deployment interval needs a rank, half width, and width"
                )
            if not 1 <= self.quantile_rank <= self.n_calibration:
                raise ValueError("quantile_rank must be within the calibration set")
            _require_non_negative_finite("half_width_steps_min", self.half_width_steps_min)
            _require_non_negative_finite("width_steps_min", self.width_steps_min)
            if not math.isclose(
                self.width_steps_min,
                2.0 * self.half_width_steps_min,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("deployment width must equal twice the half width")
        elif any(
            value is not None
            for value in (
                self.quantile_rank,
                self.half_width_steps_min,
                self.width_steps_min,
            )
        ):
            raise ValueError(
                "a not-estimable deployment interval must not carry a quantile or width"
            )


@dataclass(frozen=True)
class CalibrationDecision:
    coverage_target: float
    status: CalibrationStatus
    hits: int | None
    n: int
    coverage: float | None
    mean_width_steps_min: float | None
    min_hits: int
    max_mean_width_steps_min: float
    message: str

    def __post_init__(self) -> None:
        if not 0.0 < self.coverage_target < 1.0:
            raise ValueError("coverage_target must be within (0, 1)")
        if self.n < 1:
            raise ValueError("n must be positive")
        if not 0 <= self.min_hits <= self.n:
            raise ValueError("min_hits must be within [0, n]")
        if not self.message:
            raise ValueError("decision message must not be empty")
        if self.status == "not_estimable":
            if any(
                value is not None for value in (self.hits, self.coverage, self.mean_width_steps_min)
            ):
                raise ValueError("a not-estimable decision must not carry coverage or width")
            return
        if self.hits is None or self.coverage is None or self.mean_width_steps_min is None:
            raise ValueError("an estimable decision needs hits, coverage, and mean width")
        if not 0 <= self.hits <= self.n:
            raise ValueError("hits must be within [0, n]")
        if not math.isclose(
            self.coverage,
            self.hits / self.n,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("coverage must equal hits divided by n")
        _require_non_negative_finite("mean_width_steps_min", self.mean_width_steps_min)
        if self.status == "supported" and self.hits < self.min_hits:
            raise ValueError("supported requires the pre-registered hit count")
        if (
            self.status == "supported"
            and self.mean_width_steps_min > self.max_mean_width_steps_min + 1e-12
        ):
            raise ValueError("supported requires the pre-registered width threshold")
        if self.status == "coverage_below_target" and self.hits >= self.min_hits:
            raise ValueError("coverage_below_target requires fewer than the pre-registered hits")
        if self.status == "supported_too_wide":
            if self.hits < self.min_hits:
                raise ValueError("supported_too_wide requires the pre-registered hit count")
            if self.mean_width_steps_min <= self.max_mean_width_steps_min + 1e-12:
                raise ValueError("supported_too_wide requires a width above the threshold")


@dataclass(frozen=True)
class TargetCalibration:
    coverage_target: float
    alpha: float
    n_participants: int
    hits: int | None
    coverage: float | None
    coverage_interval: BinomialInterval | None
    mean_width_steps_min: float | None
    median_width_steps_min: float | None
    min_width_steps_min: float | None
    max_width_steps_min: float | None
    width_bootstrap_interval: Interval
    width_bootstrap_confidence: float
    width_bootstrap_degenerate: bool
    width_bootstrap_note: str | None
    intervals: tuple[ParticipantInterval, ...]
    deployment: DeploymentInterval
    decision: CalibrationDecision
    estimable: bool

    def __post_init__(self) -> None:
        if not 0.0 < self.coverage_target < 1.0:
            raise ValueError("coverage_target must be within (0, 1)")
        if not math.isclose(self.alpha, 1.0 - self.coverage_target, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("alpha must equal one minus the coverage target")
        if self.n_participants != len(self.intervals):
            raise ValueError("n_participants must equal the number of intervals")
        if len({row.participant_id for row in self.intervals}) != len(self.intervals):
            raise ValueError("participant intervals must be unique")
        if self.decision.coverage_target != self.coverage_target:
            raise ValueError("decision coverage target must match the calibration target")
        if self.deployment.coverage_target != self.coverage_target:
            raise ValueError("deployment coverage target must match the calibration target")
        if self.estimable != (self.decision.status != "not_estimable"):
            raise ValueError("estimable must agree with the decision status")
        if self.estimable:
            if self.hits is None or self.coverage is None or self.mean_width_steps_min is None:
                raise ValueError("an estimable target needs hits, coverage, and mean width")
            covered = sum(1 for row in self.intervals if row.covered is True)
            if covered != self.hits:
                raise ValueError("hits must equal the number of covered intervals")
            if not math.isclose(
                self.coverage,
                self.hits / self.n_participants,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("coverage must equal hits divided by participants")
        elif any(
            value is not None
            for value in (
                self.hits,
                self.coverage,
                self.coverage_interval,
                self.mean_width_steps_min,
                self.median_width_steps_min,
                self.min_width_steps_min,
                self.max_width_steps_min,
            )
        ):
            raise ValueError("a not-estimable target must not carry coverage or width summaries")


@dataclass(frozen=True)
class ExcludedClip:
    clip_key: str
    participant_id: str
    reason: Literal["detectron_missing", "incomplete_triplet"]
    missing_models: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.clip_key or not self.participant_id:
            raise ValueError("excluded clip identifiers must not be empty")
        if not self.missing_models:
            raise ValueError("an excluded clip must name at least one missing model")


@dataclass(frozen=True)
class ClipSetSummary:
    """The 100-clip universe and why each excluded clip is absent."""

    n_unique_clips: int
    missing_by_model: tuple[tuple[str, int], ...]
    excluded: tuple[ExcludedClip, ...]

    def __post_init__(self) -> None:
        if self.n_unique_clips < 1:
            raise ValueError("n_unique_clips must be positive")
        if len(self.excluded) > self.n_unique_clips:
            raise ValueError("more excluded clips than unique clips")
        if len({row.clip_key for row in self.excluded}) != len(self.excluded):
            raise ValueError("excluded clip keys must be unique")


@dataclass(frozen=True)
class DetectronClipSet:
    subjects: tuple[SubjectError, ...]
    clip_keys: tuple[str, ...]
    summary: ClipSetSummary


@dataclass(frozen=True)
class CalibrationAnalysis:
    label: CalibrationRole
    n_clips: int
    n_participants: int
    participants: tuple[str, ...]
    clip_keys: tuple[str, ...]
    clip_set: ClipSetSummary
    targets: tuple[TargetCalibration, ...]


@dataclass(frozen=True)
class IntervalSummary:
    """Coverage and width summary shared by primary and risk-group targets."""

    n_participants: int
    estimable: bool
    hits: int | None
    coverage: float | None
    coverage_interval: BinomialInterval | None
    mean_width_steps_min: float | None
    median_width_steps_min: float | None
    min_width_steps_min: float | None
    max_width_steps_min: float | None

    def __post_init__(self) -> None:
        if self.n_participants < 0:
            raise ValueError("n_participants must not be negative")
        if self.estimable:
            if self.n_participants < 1:
                raise ValueError("an estimable summary needs at least one participant")
            if (
                self.hits is None
                or self.coverage is None
                or self.coverage_interval is None
                or self.mean_width_steps_min is None
                or self.median_width_steps_min is None
                or self.min_width_steps_min is None
                or self.max_width_steps_min is None
            ):
                raise ValueError("an estimable summary needs hits, coverage, and widths")
            if not 0 <= self.hits <= self.n_participants:
                raise ValueError("hits must be within [0, n_participants]")
            if not math.isclose(
                self.coverage,
                self.hits / self.n_participants,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("coverage must equal hits divided by participants")
            for name in (
                "mean_width_steps_min",
                "median_width_steps_min",
                "min_width_steps_min",
                "max_width_steps_min",
            ):
                _require_non_negative_finite(name, getattr(self, name))
            if self.min_width_steps_min > self.max_width_steps_min:
                raise ValueError("minimum width exceeds maximum width")
            if not (
                self.min_width_steps_min <= self.median_width_steps_min <= self.max_width_steps_min
            ):
                raise ValueError("median width must lie between the minimum and maximum")
        elif any(
            value is not None
            for value in (
                self.hits,
                self.coverage,
                self.coverage_interval,
                self.mean_width_steps_min,
                self.median_width_steps_min,
                self.min_width_steps_min,
                self.max_width_steps_min,
            )
        ):
            raise ValueError("a not-estimable summary must not carry coverage or widths")


@dataclass(frozen=True)
class RiskScore:
    """One participant's frozen reliability-model risk score."""

    participant_id: str
    n_clips: int
    median_predicted_error_steps_min: float

    def __post_init__(self) -> None:
        if not self.participant_id:
            raise ValueError("participant_id must not be empty")
        if self.n_clips < 1:
            raise ValueError("n_clips must be positive")
        _require_non_negative_finite(
            "median_predicted_error_steps_min", self.median_predicted_error_steps_min
        )


@dataclass(frozen=True)
class RiskGroupTarget:
    """One coverage target inside a risk group; no success threshold."""

    coverage_target: float
    alpha: float
    n_calibration: int
    quantile_rank: int | None
    summary: IntervalSummary
    intervals: tuple[ParticipantInterval, ...]
    not_estimable_reason: str | None

    def __post_init__(self) -> None:
        if not 0.0 < self.coverage_target < 1.0:
            raise ValueError("coverage_target must be within (0, 1)")
        if not math.isclose(self.alpha, 1.0 - self.coverage_target, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("alpha must equal one minus the coverage target")
        if self.n_calibration < 0:
            raise ValueError("n_calibration must not be negative")
        if self.summary.n_participants != len(self.intervals):
            raise ValueError("summary participant count must match the interval rows")
        if self.n_calibration != max(len(self.intervals) - 1, 0):
            raise ValueError("n_calibration must be one less than the interval count")
        if len({row.participant_id for row in self.intervals}) != len(self.intervals):
            raise ValueError("risk-group intervals must be unique")
        if self.summary.estimable:
            if not self.intervals:
                raise ValueError("an estimable risk-group target needs interval rows")
            if not all(row.estimable for row in self.intervals):
                raise ValueError("an estimable target cannot contain a not-estimable interval")
            if self.quantile_rank is None:
                raise ValueError("an estimable target needs its conformal rank")
            if not 1 <= self.quantile_rank <= self.n_calibration:
                raise ValueError("quantile_rank must be within the calibration residuals")
            if self.not_estimable_reason is not None:
                raise ValueError("an estimable target must not carry a failure reason")
            hits = sum(1 for row in self.intervals if row.covered is True)
            if hits != self.summary.hits:
                raise ValueError("summary hits must equal the number of covered intervals")
        else:
            if not self.not_estimable_reason:
                raise ValueError("a not-estimable target needs a reason")
            if self.intervals and any(row.estimable for row in self.intervals):
                raise ValueError("a not-estimable target cannot contain an estimable interval")


@dataclass(frozen=True)
class RiskGroup:
    """The low- or high-risk half of the participant sample."""

    label: Literal["low", "high"]
    n_participants: int
    participants: tuple[str, ...]
    risk_scores: tuple[RiskScore, ...]
    size_sufficient: bool
    size_failure_reason: str | None
    targets: tuple[RiskGroupTarget, ...]

    def __post_init__(self) -> None:
        if self.label not in ("low", "high"):
            raise ValueError("risk group label must be 'low' or 'high'")
        if self.n_participants != len(self.participants):
            raise ValueError("n_participants must equal the number of participants")
        if self.n_participants != len(self.risk_scores):
            raise ValueError("n_participants must equal the number of risk scores")
        if len(set(self.participants)) != len(self.participants):
            raise ValueError("risk-group participants must be unique")
        if [row.participant_id for row in self.risk_scores] != list(self.participants):
            raise ValueError("risk scores must follow the participant order")
        if self.size_sufficient:
            if not self.targets:
                raise ValueError("a size-sufficient risk group needs at least one target")
            if self.size_failure_reason is not None:
                raise ValueError("a size-sufficient risk group must not carry a failure reason")
        else:
            if self.targets:
                raise ValueError("a not-estimable risk group must not carry targets")
            if not self.size_failure_reason:
                raise ValueError("a not-estimable risk group needs a reason")


@dataclass(frozen=True)
class RiskConditionalAnalysis:
    """Secondary, descriptive calibration after a median risk split."""

    role: Literal["secondary_descriptive"]
    model: str
    score_definition: str
    score_clip_set: str
    n_score_clips: int
    split_rule: str
    caveat: str
    n_participants: int
    median_risk_score_steps_min: float
    boundary_tie: bool
    tied_participants: tuple[str, ...]
    risk_scores: tuple[RiskScore, ...]
    low: RiskGroup
    high: RiskGroup
    size_gate_passed: bool

    def __post_init__(self) -> None:
        if self.role != "secondary_descriptive":
            raise ValueError("risk-conditional calibration is secondary and descriptive")
        if (
            not self.model
            or not self.score_definition
            or not self.score_clip_set
            or not self.split_rule
            or not self.caveat
        ):
            raise ValueError("risk-conditional metadata must not be empty")
        if self.n_score_clips != sum(row.n_clips for row in self.risk_scores):
            raise ValueError("n_score_clips must equal the risk-score clip counts")
        if self.n_participants != len(self.risk_scores):
            raise ValueError("n_participants must equal the number of risk scores")
        if self.n_participants != self.low.n_participants + self.high.n_participants:
            raise ValueError("risk groups must cover every participant")
        low_ids = set(self.low.participants)
        high_ids = set(self.high.participants)
        if low_ids & high_ids:
            raise ValueError("risk groups must not overlap")
        if low_ids | high_ids != {row.participant_id for row in self.risk_scores}:
            raise ValueError("risk groups must partition the scored participants")
        _require_non_negative_finite(
            "median_risk_score_steps_min", self.median_risk_score_steps_min
        )
        if self.boundary_tie:
            if not self.tied_participants:
                raise ValueError("a boundary tie must name the tied participants")
            if not set(self.tied_participants) <= (low_ids | high_ids):
                raise ValueError("tied participants must belong to a risk group")
        elif self.tied_participants:
            raise ValueError("tied participants require a boundary tie")
        if self.size_gate_passed != (self.low.size_sufficient and self.high.size_sufficient):
            raise ValueError("size_gate_passed must agree with both risk groups")


@dataclass(frozen=True)
class ParityCheck:
    reference: str
    n_subjects: int
    match: bool
    max_abs_difference_steps_min: float
    mismatches: tuple[str, ...]


def conformal_quantile(
    residuals: Sequence[float],
    coverage_target: float,
) -> float | None:
    """Finite-sample conformal quantile of absolute residuals.

    Returns ``None`` when the requested rank exceeds the calibration set, which
    is the honest answer for a 95% interval with 11 participants.
    """

    if not 0.0 < coverage_target < 1.0:
        raise ValueError("coverage_target must be within (0, 1)")
    values = [float(value) for value in residuals]
    for value in values:
        _require_non_negative_finite("residual", value)
    if not values:
        return None
    rank = math.ceil((len(values) + 1) * coverage_target - RANK_EPSILON)
    rank = max(rank, 1)
    if rank > len(values):
        return None
    return float(sorted(values)[rank - 1])


def conformal_rank(n_calibration: int, coverage_target: float) -> int | None:
    """The finite-sample rank ``k``, or ``None`` when ``k > m``."""

    if n_calibration < 1:
        raise ValueError("n_calibration must be positive")
    if not 0.0 < coverage_target < 1.0:
        raise ValueError("coverage_target must be within (0, 1)")
    rank = math.ceil((n_calibration + 1) * coverage_target - RANK_EPSILON)
    rank = max(rank, 1)
    return rank if rank <= n_calibration else None


def clopper_pearson(
    successes: int,
    n: int,
    confidence: float = 0.95,
) -> BinomialInterval:
    """Exact binomial interval for an observed proportion."""

    if n < 1:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be within [0, n]")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be within (0, 1)")
    alpha = 1.0 - confidence
    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2.0, successes, n - successes + 1))
    high = (
        1.0 if successes == n else float(beta.ppf(1.0 - alpha / 2.0, successes + 1, n - successes))
    )
    return BinomialInterval(
        successes=successes,
        n=n,
        estimate=successes / n,
        ci_low=low,
        ci_high=high,
    )


def bootstrap_mean_interval(
    widths: Sequence[float],
    config: ConformalCalibrationConfig = ConformalCalibrationConfig(),
) -> Interval:
    """Participant-level percentile bootstrap for the mean interval width."""

    values = np.asarray([float(value) for value in widths], dtype=float)
    for value in values:
        _require_non_negative_finite("width", float(value))
    if values.size == 0:
        return Interval(estimate=None, ci_low=None, ci_high=None, n_valid=0)
    if not np.all(np.isfinite(values)):
        raise StageError("calibration", "bootstrap widths must be finite")
    rng = np.random.default_rng(config.bootstrap_seed)
    samples = rng.integers(0, values.size, size=(config.bootstrap_replicates, values.size))
    means = values[samples].mean(axis=1)
    tail = (1.0 - config.confidence) / 2.0
    return Interval(
        estimate=float(values.mean()),
        ci_low=float(np.quantile(means, tail)),
        ci_high=float(np.quantile(means, 1.0 - tail)),
        n_valid=int(means.size),
    )


def calibration_decision(
    *,
    coverage_target: float,
    hits: int | None,
    n: int,
    coverage: float | None,
    mean_width_steps_min: float | None,
    config: ConformalCalibrationConfig = ConformalCalibrationConfig(),
) -> CalibrationDecision:
    min_hits, max_width = config.criteria_for(coverage_target)
    percent = TARGET_LABELS.get(coverage_target, f"{coverage_target * 100:g}")
    if hits is None or coverage is None or mean_width_steps_min is None:
        return CalibrationDecision(
            coverage_target=coverage_target,
            status="not_estimable",
            hits=hits,
            n=n,
            coverage=coverage,
            mean_width_steps_min=mean_width_steps_min,
            min_hits=min_hits,
            max_mean_width_steps_min=max_width,
            message="無法估計；樣本數、分位數或缺失資料不足，不用最大值假裝可估計。",
        )
    if hits < min_hits:
        if hits == min_hits - 1:
            message = f"接近但未達 {percent}%：{hits}/{n} 命中，低於預先設定的 {min_hits}/{n}。"
        else:
            message = f"未達預先設定的 {min_hits}/{n} 命中（{hits}/{n}）；照實報告，不改主要輸出。"
        return CalibrationDecision(
            coverage_target=coverage_target,
            status="coverage_below_target",
            hits=hits,
            n=n,
            coverage=coverage,
            mean_width_steps_min=mean_width_steps_min,
            min_hits=min_hits,
            max_mean_width_steps_min=max_width,
            message=message,
        )
    if mean_width_steps_min > max_width + 1e-12:
        return CalibrationDecision(
            coverage_target=coverage_target,
            status="supported_too_wide",
            hits=hits,
            n=n,
            coverage=coverage,
            mean_width_steps_min=mean_width_steps_min,
            min_hits=min_hits,
            max_mean_width_steps_min=max_width,
            message=(
                f"校準有效，但平均寬度 {mean_width_steps_min:.2f} 步/分鐘超過 "
                f"{max_width:.1f}；限制是資料量與尾端誤差，不是把門檻放寬。"
            ),
        )
    return CalibrationDecision(
        coverage_target=coverage_target,
        status="supported",
        hits=hits,
        n=n,
        coverage=coverage,
        mean_width_steps_min=mean_width_steps_min,
        min_hits=min_hits,
        max_mean_width_steps_min=max_width,
        message=(
            f"{percent}% 區間達到預先設定的命中與寬度門檻：{hits}/{n} 命中、"
            f"平均寬度 {mean_width_steps_min:.2f} 步/分鐘；校準結果支持這個區間。"
        ),
    )


def leave_one_out_intervals(
    subjects: Sequence[SubjectError],
    coverage_target: float,
) -> tuple[ParticipantInterval, ...]:
    """Leave-one-participant-out conformal intervals for one target."""

    rows = tuple(sorted(subjects, key=lambda row: row.participant_id))
    if not rows:
        raise StageError("calibration", "calibration needs at least one participant")
    if len({row.participant_id for row in rows}) != len(rows):
        raise StageError("calibration", "calibration participants must be unique")
    residuals = [row.abs_error_steps_min for row in rows]
    intervals: list[ParticipantInterval] = []
    for index, row in enumerate(rows):
        others = residuals[:index] + residuals[index + 1 :]
        half_width = conformal_quantile(others, coverage_target)
        if half_width is None:
            intervals.append(
                ParticipantInterval(
                    participant_id=row.participant_id,
                    n_clips=row.n_clips,
                    estimated_cadence_steps_min=row.estimated_cadence_steps_min,
                    reference_cadence_steps_min=row.reference_cadence_steps_min,
                    abs_error_steps_min=row.abs_error_steps_min,
                    half_width_steps_min=None,
                    width_steps_min=None,
                    low_steps_min=None,
                    high_steps_min=None,
                    covered=None,
                    estimable=False,
                )
            )
            continue
        low = row.estimated_cadence_steps_min - half_width
        high = row.estimated_cadence_steps_min + half_width
        intervals.append(
            ParticipantInterval(
                participant_id=row.participant_id,
                n_clips=row.n_clips,
                estimated_cadence_steps_min=row.estimated_cadence_steps_min,
                reference_cadence_steps_min=row.reference_cadence_steps_min,
                abs_error_steps_min=row.abs_error_steps_min,
                half_width_steps_min=half_width,
                width_steps_min=2.0 * half_width,
                low_steps_min=low,
                high_steps_min=high,
                covered=low <= row.reference_cadence_steps_min <= high,
                estimable=True,
            )
        )
    return tuple(intervals)


def summarize_intervals(
    intervals: Sequence[ParticipantInterval],
    config: ConformalCalibrationConfig = ConformalCalibrationConfig(),
) -> IntervalSummary:
    """Coverage and width summary without a success threshold."""

    rows = tuple(intervals)
    n = len(rows)
    if not rows:
        return IntervalSummary(
            n_participants=0,
            estimable=False,
            hits=None,
            coverage=None,
            coverage_interval=None,
            mean_width_steps_min=None,
            median_width_steps_min=None,
            min_width_steps_min=None,
            max_width_steps_min=None,
        )
    if not all(row.estimable for row in rows):
        return IntervalSummary(
            n_participants=n,
            estimable=False,
            hits=None,
            coverage=None,
            coverage_interval=None,
            mean_width_steps_min=None,
            median_width_steps_min=None,
            min_width_steps_min=None,
            max_width_steps_min=None,
        )
    hits = sum(1 for row in rows if row.covered is True)
    widths = [float(row.width_steps_min) for row in rows if row.width_steps_min is not None]
    return IntervalSummary(
        n_participants=n,
        estimable=True,
        hits=hits,
        coverage=hits / n,
        coverage_interval=clopper_pearson(hits, n, config.confidence),
        mean_width_steps_min=float(np.mean(widths)),
        median_width_steps_min=float(np.median(widths)),
        min_width_steps_min=float(np.min(widths)),
        max_width_steps_min=float(np.max(widths)),
    )


def build_target_calibration(
    subjects: Sequence[SubjectError],
    coverage_target: float,
    config: ConformalCalibrationConfig = ConformalCalibrationConfig(),
) -> TargetCalibration:
    """Leave-one-participant-out conformal intervals for one coverage target."""

    intervals = leave_one_out_intervals(subjects, coverage_target)
    summary = summarize_intervals(intervals, config)
    n = summary.n_participants
    if summary.estimable:
        hits = summary.hits
        coverage = summary.coverage
        coverage_interval = summary.coverage_interval
        mean_width = summary.mean_width_steps_min
        median_width = summary.median_width_steps_min
        min_width = summary.min_width_steps_min
        max_width = summary.max_width_steps_min
        widths = [
            float(interval.width_steps_min)
            for interval in intervals
            if interval.width_steps_min is not None
        ]
        width_bootstrap = bootstrap_mean_interval(widths, config)
        width_bootstrap_degenerate = bool(
            max_width is not None and min_width is not None and max_width - min_width <= 1e-12
        )
        width_bootstrap_note = (
            "所有留一區間寬度相同；bootstrap 分布退化，區間等於點估計。"
            if width_bootstrap_degenerate
            else None
        )
    else:
        hits = None
        coverage = None
        coverage_interval = None
        mean_width = None
        median_width = None
        min_width = None
        max_width = None
        width_bootstrap = Interval(estimate=None, ci_low=None, ci_high=None, n_valid=0)
        width_bootstrap_degenerate = False
        width_bootstrap_note = None

    residuals = [row.abs_error_steps_min for row in intervals]
    deployment_rank = conformal_rank(n, coverage_target)
    deployment_half = conformal_quantile(residuals, coverage_target)
    deployment = DeploymentInterval(
        coverage_target=coverage_target,
        n_calibration=n,
        quantile_rank=deployment_rank,
        half_width_steps_min=deployment_half,
        width_steps_min=None if deployment_half is None else 2.0 * deployment_half,
        estimable=deployment_half is not None,
    )
    decision = calibration_decision(
        coverage_target=coverage_target,
        hits=hits,
        n=n,
        coverage=coverage,
        mean_width_steps_min=mean_width,
        config=config,
    )
    return TargetCalibration(
        coverage_target=coverage_target,
        alpha=1.0 - coverage_target,
        n_participants=n,
        hits=hits,
        coverage=coverage,
        coverage_interval=coverage_interval,
        mean_width_steps_min=mean_width,
        median_width_steps_min=median_width,
        min_width_steps_min=min_width,
        max_width_steps_min=max_width,
        width_bootstrap_interval=width_bootstrap,
        width_bootstrap_confidence=config.confidence,
        width_bootstrap_degenerate=width_bootstrap_degenerate,
        width_bootstrap_note=width_bootstrap_note,
        intervals=intervals,
        deployment=deployment,
        decision=decision,
        estimable=summary.estimable,
    )


def build_risk_group_target(
    subjects: Sequence[SubjectError],
    coverage_target: float,
    config: ConformalCalibrationConfig = ConformalCalibrationConfig(),
) -> RiskGroupTarget:
    """One risk group's leave-one-participant-out target without a decision."""

    intervals = leave_one_out_intervals(subjects, coverage_target)
    summary = summarize_intervals(intervals, config)
    n_calibration = max(len(intervals) - 1, 0)
    quantile_rank = conformal_rank(n_calibration, coverage_target) if n_calibration >= 1 else None
    if summary.estimable:
        not_estimable_reason = None
    else:
        percent = TARGET_LABELS.get(coverage_target, f"{coverage_target * 100:g}")
        required_rank = max(
            math.ceil((n_calibration + 1) * coverage_target - RANK_EPSILON),
            1,
        )
        not_estimable_reason = (
            f"{percent}% 區間需要第 {required_rank} 小的留一殘差，"
            f"但每組只有 {n_calibration} 個留一殘差；無法估計。"
        )
    return RiskGroupTarget(
        coverage_target=coverage_target,
        alpha=1.0 - coverage_target,
        n_calibration=n_calibration,
        quantile_rank=quantile_rank,
        summary=summary,
        intervals=intervals,
        not_estimable_reason=not_estimable_reason,
    )


def risk_scores_from_reliability(
    reliability_payload: Mapping[str, Any],
    *,
    participant_ids: Sequence[str] | None = None,
    expected_clip_participants: Mapping[str, str] | None = None,
) -> tuple[RiskScore, ...]:
    """Median Detectron out-of-fold predicted error per participant.

    The reliability artefact already contains leave-one-subject-out
    predictions, so this function never trains a model and never sees the
    target participant's training rows. When ``expected_clip_participants`` is
    supplied, every scored clip must be present with the same participant,
    which keeps the 97-clip score universe tied to the fusion artefact.
    """

    predictions = reliability_payload.get("predictions")
    if not isinstance(predictions, (list, tuple)):
        raise StageError("calibration", "reliability artefact has no predictions list")
    grouped: dict[str, list[float]] = {}
    seen: set[str] = set()
    for row in predictions:
        if not isinstance(row, Mapping):
            raise StageError("calibration", "malformed reliability prediction row")
        if row.get("model") != DETECTRON:
            continue
        participant_id = row.get("participant_id")
        clip_key = row.get("clip_key")
        if (
            not isinstance(participant_id, str)
            or not participant_id
            or not isinstance(clip_key, str)
            or not clip_key
        ):
            raise StageError("calibration", f"{DETECTRON} prediction has an invalid identifier")
        if clip_key in seen:
            raise StageError(
                "calibration", f"duplicate reliability prediction: {clip_key} {DETECTRON}"
            )
        seen.add(clip_key)
        if expected_clip_participants is not None:
            expected_participant = expected_clip_participants.get(clip_key)
            if expected_participant is None:
                raise StageError("calibration", f"{clip_key} is not an expected Detectron clip")
            if expected_participant != participant_id:
                raise StageError(
                    "calibration",
                    f"{clip_key} participant disagrees with the fusion artefact",
                )
        try:
            sigma = float(row["sigma_hat_steps_min"])
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError("calibration", f"{clip_key} has no numeric predicted error") from exc
        try:
            _require_non_negative_finite("sigma_hat_steps_min", sigma)
        except ValueError as exc:
            raise StageError("calibration", f"{clip_key} has a negative predicted error") from exc
        grouped.setdefault(participant_id, []).append(sigma)
    if not grouped:
        raise StageError("calibration", f"no {DETECTRON} predictions found for risk scores")
    if expected_clip_participants is not None:
        missing = sorted(set(expected_clip_participants) - seen)
        extra = sorted(seen - set(expected_clip_participants))
        if missing or extra:
            raise StageError(
                "calibration",
                f"Detectron risk-score clip set does not match fusion: "
                f"missing={missing} extra={extra}",
            )
    if participant_ids is not None:
        expected = tuple(str(participant_id) for participant_id in participant_ids)
        if len(set(expected)) != len(expected):
            raise StageError("calibration", "risk-score participant ids must be unique")
        if set(grouped) != set(expected):
            missing = sorted(set(expected) - set(grouped))
            extra = sorted(set(grouped) - set(expected))
            raise StageError(
                "calibration",
                f"risk-score participants do not match calibration: "
                f"missing={missing} extra={extra}",
            )
    return tuple(
        RiskScore(
            participant_id=participant_id,
            n_clips=len(values),
            median_predicted_error_steps_min=float(np.median(values)),
        )
        for participant_id, values in sorted(grouped.items())
    )


def _build_risk_group(
    label: Literal["low", "high"],
    scores: Sequence[RiskScore],
    subject_by_id: Mapping[str, SubjectError],
    config: ConformalCalibrationConfig,
) -> RiskGroup:
    participants = tuple(row.participant_id for row in scores)
    if len(scores) < config.risk_group_min_participants:
        label_zh = "低風險" if label == "low" else "高風險"
        return RiskGroup(
            label=label,
            n_participants=len(scores),
            participants=participants,
            risk_scores=tuple(scores),
            size_sufficient=False,
            size_failure_reason=(
                f"{label_zh}組只有 {len(scores)} 位受試者；"
                f"至少 {config.risk_group_min_participants} 位才能估計。"
            ),
            targets=(),
        )
    rows = tuple(subject_by_id[participant_id] for participant_id in participants)
    return RiskGroup(
        label=label,
        n_participants=len(rows),
        participants=participants,
        risk_scores=tuple(scores),
        size_sufficient=True,
        size_failure_reason=None,
        targets=tuple(
            build_risk_group_target(rows, coverage_target, config)
            for coverage_target in config.coverage_targets
        ),
    )


def build_risk_conditional_analysis(
    subjects: Sequence[SubjectError],
    risk_scores: Sequence[RiskScore],
    config: ConformalCalibrationConfig = ConformalCalibrationConfig(),
    *,
    score_clip_set: str,
) -> RiskConditionalAnalysis:
    """Split by the median risk score, then calibrate each half descriptively.

    The split sorts by ``(risk score, participant_id)`` and gives the lower
    ``floor(n/2)`` participants to the low-risk group. Participant ids break a
    tie at the boundary, and the tie is recorded. No success threshold is
    applied and the primary coverage decision is untouched.
    """

    subject_rows = tuple(subjects)
    if not subject_rows:
        raise StageError("calibration", "risk-conditional calibration needs participants")
    subject_by_id = {row.participant_id: row for row in subject_rows}
    if len(subject_by_id) != len(subject_rows):
        raise StageError("calibration", "risk-conditional subjects must be unique")
    score_rows = tuple(risk_scores)
    if not score_rows:
        raise StageError("calibration", "risk-conditional calibration needs risk scores")
    score_by_id = {row.participant_id: row for row in score_rows}
    if len(score_by_id) != len(score_rows):
        raise StageError("calibration", "risk scores must be unique per participant")
    if set(subject_by_id) != set(score_by_id):
        raise StageError(
            "calibration",
            "risk scores must cover exactly the calibration participants",
        )

    ordered = tuple(
        sorted(
            score_rows,
            key=lambda row: (row.median_predicted_error_steps_min, row.participant_id),
        )
    )
    if len(ordered) < 2:
        raise StageError(
            "calibration", "risk-conditional calibration needs at least two participants"
        )
    split_index = len(ordered) // 2
    low_scores = ordered[:split_index]
    high_scores = ordered[split_index:]
    median_score = float(np.median([row.median_predicted_error_steps_min for row in ordered]))
    boundary_tie = False
    tied_participants: tuple[str, ...] = ()
    if len(ordered) >= 2:
        left = ordered[split_index - 1].median_predicted_error_steps_min
        right = ordered[split_index].median_predicted_error_steps_min
        if math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12):
            boundary_tie = True
            tied_participants = tuple(
                row.participant_id
                for row in ordered
                if math.isclose(
                    row.median_predicted_error_steps_min,
                    left,
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            )
    low = _build_risk_group("low", low_scores, subject_by_id, config)
    high = _build_risk_group("high", high_scores, subject_by_id, config)
    return RiskConditionalAnalysis(
        role="secondary_descriptive",
        model=DETECTRON,
        score_definition=RISK_SCORE_DEFINITION,
        score_clip_set=score_clip_set,
        n_score_clips=sum(row.n_clips for row in ordered),
        split_rule=risk_split_rule(config.risk_group_min_participants),
        caveat=RISK_CAVEAT,
        n_participants=len(ordered),
        median_risk_score_steps_min=median_score,
        boundary_tie=boundary_tie,
        tied_participants=tied_participants,
        risk_scores=ordered,
        low=low,
        high=high,
        size_gate_passed=low.size_sufficient and high.size_sufficient,
    )


def build_calibration_analysis(
    subjects: Sequence[SubjectError],
    *,
    label: CalibrationRole,
    n_clips: int,
    clip_keys: Sequence[str],
    clip_set: ClipSetSummary,
    config: ConformalCalibrationConfig = ConformalCalibrationConfig(),
) -> CalibrationAnalysis:
    """Build every configured coverage target for one clip set."""

    if label not in ("primary", "sensitivity"):
        raise ValueError("label must be 'primary' or 'sensitivity'")
    if n_clips < 1:
        raise ValueError("n_clips must be positive")
    keys = tuple(sorted(str(key) for key in clip_keys))
    if len(set(keys)) != len(keys):
        raise StageError("calibration", "calibration clip keys must be unique")
    if len(keys) != n_clips:
        raise StageError("calibration", "calibration clip count does not match its clip keys")
    excluded_keys = {row.clip_key for row in clip_set.excluded}
    if not excluded_keys.isdisjoint(keys):
        raise StageError(
            "calibration",
            "a clip cannot be both included and excluded from the same calibration set",
        )
    if clip_set.n_unique_clips - len(clip_set.excluded) != n_clips:
        raise StageError(
            "calibration",
            "clip-set summary does not account for every included clip",
        )
    rows = tuple(sorted(subjects, key=lambda row: row.participant_id))
    if sum(row.n_clips for row in rows) != n_clips:
        raise StageError(
            "calibration",
            "participant clip counts do not sum to the calibration clip count",
        )
    return CalibrationAnalysis(
        label=label,
        n_clips=n_clips,
        n_participants=len(rows),
        participants=tuple(row.participant_id for row in rows),
        clip_keys=keys,
        clip_set=clip_set,
        targets=tuple(
            build_target_calibration(rows, coverage, config) for coverage in config.coverage_targets
        ),
    )


def design_is_complete(
    primary: CalibrationAnalysis,
    sensitivity: CalibrationAnalysis,
    config: ConformalCalibrationConfig = ConformalCalibrationConfig(),
) -> bool:
    """Whether both clip sets match the frozen design counts.

    The library builds an analysis for whatever data it receives; this gate
    belongs to the runner so an incomplete run can still be written as a
    failed-debug artefact instead of crashing before the diagnosis exists.
    """

    return (
        primary.n_clips == config.expected_primary_clips
        and sensitivity.n_clips == config.expected_sensitivity_clips
        and primary.n_participants == config.expected_participants
        and sensitivity.n_participants == config.expected_participants
    )


def load_detectron_subjects(
    fusion_payload: Mapping[str, Any],
    reliability_payload: Mapping[str, Any],
    *,
    complete_case_only: bool,
) -> DetectronClipSet:
    """Aggregate Detectron clip cadences to participant-level estimates.

    The reference and cadence are cross-checked against the reliability
    artefact so a stale or mismatched fusion file cannot silently change the
    denominator. The returned summary accounts for every clip in the 100-clip
    universe, including the clips excluded from this particular set.
    """

    rows = fusion_payload.get("clips")
    if not isinstance(rows, (list, tuple)):
        raise StageError("calibration", "fusion artefact has no clips list")
    predictions = reliability_payload.get("predictions")
    if not isinstance(predictions, (list, tuple)):
        raise StageError("calibration", "reliability artefact has no predictions list")
    prediction_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for prediction in predictions:
        if not isinstance(prediction, Mapping):
            raise StageError("calibration", "malformed reliability prediction row")
        prediction_clip = prediction.get("clip_key")
        prediction_model = prediction.get("model")
        if (
            not isinstance(prediction_clip, str)
            or not prediction_clip
            or not isinstance(prediction_model, str)
            or not prediction_model
        ):
            raise StageError("calibration", "reliability prediction has an invalid identifier")
        key = (prediction_clip, prediction_model)
        if key in prediction_by_key:
            raise StageError(
                "calibration",
                f"duplicate reliability prediction: {key[0]} {key[1]}",
            )
        prediction_by_key[key] = prediction

    clip_values: list[ParticipantClipValue] = []
    clip_keys: list[str] = []
    excluded: list[ExcludedClip] = []
    seen_clips: set[str] = set()
    missing_counts = {model: 0 for model in COMPLETE_MODELS}
    for row in rows:
        if not isinstance(row, Mapping):
            raise StageError("calibration", "malformed fusion clip row")
        clip_key = row.get("clip_key")
        participant_id = row.get("participant_id")
        if (
            not isinstance(clip_key, str)
            or not clip_key
            or not isinstance(participant_id, str)
            or not participant_id
        ):
            raise StageError("calibration", "fusion clip row has an invalid identifier")
        if clip_key in seen_clips:
            raise StageError("calibration", f"duplicate fusion clip key: {clip_key}")
        seen_clips.add(clip_key)
        raw_models = row.get("models")
        if not isinstance(raw_models, (list, tuple)) or not raw_models:
            raise StageError("calibration", f"{clip_key} has no model list")
        if not all(isinstance(model, str) and model for model in raw_models):
            raise StageError("calibration", f"{clip_key} has an invalid model name")
        models = tuple(raw_models)
        if len(set(models)) != len(models):
            raise StageError("calibration", f"{clip_key} has duplicate model names")
        unknown = set(models) - set(COMPLETE_MODELS)
        if unknown:
            raise StageError("calibration", f"{clip_key} has an unknown model: {sorted(unknown)}")
        missing = tuple(model for model in COMPLETE_MODELS if model not in models)
        for model in missing:
            missing_counts[model] += 1
        included = DETECTRON in models and (not complete_case_only or not missing)
        if not included:
            excluded.append(
                ExcludedClip(
                    clip_key=clip_key,
                    participant_id=participant_id,
                    reason=("detectron_missing" if DETECTRON in missing else "incomplete_triplet"),
                    missing_models=missing,
                )
            )
            continue
        raw_cadences = row.get("cadence_steps_min")
        if not isinstance(raw_cadences, (list, tuple)):
            raise StageError("calibration", f"{clip_key} has no cadence list")
        if len(raw_cadences) != len(models):
            raise StageError("calibration", f"{clip_key} model and cadence lengths disagree")
        try:
            cadences = tuple(float(value) for value in raw_cadences)
        except (TypeError, ValueError) as exc:
            raise StageError("calibration", f"{clip_key} has a non-numeric cadence") from exc
        cadence = cadences[models.index(DETECTRON)]
        prediction = prediction_by_key.get((clip_key, DETECTRON))
        if prediction is None:
            raise StageError("calibration", f"{clip_key} has no Detectron reliability prediction")
        if prediction.get("participant_id") != participant_id:
            raise StageError(
                "calibration",
                f"{clip_key} participant disagrees with its reliability prediction",
            )
        try:
            prediction_cadence = float(prediction["cadence_steps_min"])
            reference_cadence = float(prediction["reference_cadence_steps_min"])
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError(
                "calibration",
                f"{clip_key} reliability prediction has a non-numeric cadence or reference",
            ) from exc
        if not math.isclose(
            prediction_cadence,
            cadence,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise StageError(
                "calibration", f"{clip_key} cadence disagrees between fusion and reliability"
            )
        clip_values.append(
            ParticipantClipValue(
                clip_key=clip_key,
                participant_id=participant_id,
                cadence_steps_min=cadence,
                reference_cadence_steps_min=reference_cadence,
            )
        )
        clip_keys.append(clip_key)
    if not clip_values:
        raise StageError("calibration", "no Detectron clips matched the requested set")
    summary = ClipSetSummary(
        n_unique_clips=len(rows),
        missing_by_model=tuple(missing_counts.items()),
        excluded=tuple(sorted(excluded, key=lambda row: row.clip_key)),
    )
    return DetectronClipSet(
        subjects=participant_estimates(clip_values),
        clip_keys=tuple(sorted(clip_keys)),
        summary=summary,
    )


def internal_method_subjects(
    internal_payload: Mapping[str, Any],
    method_id: str,
) -> tuple[SubjectError, ...]:
    """Read one canonical method's subject errors from the internal artefact."""

    rows = internal_payload.get("coverage_100")
    if not isinstance(rows, (list, tuple)):
        raise StageError("calibration", "internal artefact has no coverage_100 list")
    method_row = next(
        (row for row in rows if isinstance(row, Mapping) and row.get("method") == method_id),
        None,
    )
    if method_row is None:
        raise StageError("calibration", f"internal artefact has no {method_id} row")
    errors = method_row.get("subject_errors")
    if not isinstance(errors, (list, tuple)):
        raise StageError("calibration", f"internal {method_id} row has no subject errors")
    output: list[SubjectError] = []
    seen: set[str] = set()
    for row in errors:
        try:
            participant_id = str(row["participant_id"])
            if participant_id in seen:
                raise StageError(
                    "calibration",
                    f"internal {method_id} row repeats participant {participant_id}",
                )
            seen.add(participant_id)
            output.append(
                SubjectError(
                    participant_id=participant_id,
                    n_clips=int(row["n_clips"]),
                    estimated_cadence_steps_min=float(row["estimated_cadence_steps_min"]),
                    reference_cadence_steps_min=float(row["reference_cadence_steps_min"]),
                    abs_error_steps_min=float(row["abs_error_steps_min"]),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError(
                "calibration", f"malformed internal {method_id} subject row: {exc}"
            ) from exc
    return tuple(output)


def internal_detectron_subjects(
    internal_payload: Mapping[str, Any],
) -> tuple[SubjectError, ...]:
    """Read the canonical Detectron subject errors from the internal artefact."""

    return internal_method_subjects(internal_payload, DETECTRON_METHOD_ID)


def compare_subject_estimates(
    observed: Sequence[SubjectError],
    expected: Sequence[SubjectError],
    *,
    reference: str,
    tolerance: float = 1e-9,
) -> ParityCheck:
    """Compare two participant-level estimate sets field by field."""

    left = {row.participant_id: row for row in observed}
    right = {row.participant_id: row for row in expected}
    mismatches: list[str] = []
    if len(left) != len(observed):
        mismatches.append("observed estimates repeat a participant id")
    if len(right) != len(expected):
        mismatches.append("expected estimates repeat a participant id")
    max_difference = 0.0
    for participant_id in sorted(set(left) | set(right)):
        if participant_id not in left or participant_id not in right:
            mismatches.append(f"{participant_id}: missing on one side")
            continue
        a = left[participant_id]
        b = right[participant_id]
        if a.n_clips != b.n_clips:
            mismatches.append(f"{participant_id}: n_clips {a.n_clips} != {b.n_clips}")
        for field in (
            "estimated_cadence_steps_min",
            "reference_cadence_steps_min",
            "abs_error_steps_min",
        ):
            difference = abs(getattr(a, field) - getattr(b, field))
            max_difference = max(max_difference, difference)
            if difference > tolerance:
                mismatches.append(f"{participant_id}: {field} differs by {difference:.3e}")
    return ParityCheck(
        reference=reference,
        n_subjects=len(left),
        match=not mismatches and set(left) == set(right),
        max_abs_difference_steps_min=max_difference,
        mismatches=tuple(mismatches),
    )
