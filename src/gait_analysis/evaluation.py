"""Internal TOAGA experiment: baselines, gates, bootstrap, and paired tests.

The analysis unit for the main comparison is one complete-case recording clip:
the clip must have an accepted cadence from all three pose models. Each method
produces one cadence per clip, the subject estimate is the median of that
subject's clip values in the evaluated set, and the primary endpoint is the
absolute error against the frozen Xsens subject cadence.

This module does not fit the reliability model or fuse cadences. It consumes
the canonical reliability and fusion artefacts, applies the pre-registered
coverage plan, and reports every gate even when it fails.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol

import numpy as np
from scipy.stats import rankdata, wilcoxon

from .errors import StageError
from .fusion import COMMON_MODE_RISK_FLAG
from .reliability import (
    ReliabilityPrediction,
    clustered_spearman_interval,
)
from .validation import (
    require_finite as _require_finite,
)
from .validation import (
    require_non_negative_finite as _require_non_negative_finite,
)

MODEL_ORDER = ("Alphapose", "Detectron", "OpenPose")
METHOD_CODES = ("B1", "B2", "B3", "B4", "B5", "B6", "P2", "Oracle")
COVERAGE_100_METHODS = METHOD_CODES
COVERAGE_80_METHODS = ("B1", "B2", "B3", "B4", "B5", "B6", "P2")
BOOTSTRAP_METHODS = COVERAGE_80_METHODS
COMPARISON_METHODS = ("B1", "B2", "B3", "B4", "B6", "P2")
REFERENCE_METHODS = ("B5", "B3")
SINGLE_MODEL_METHODS = ("B1", "B2", "B3")
COVERAGE_CURVE_METHODS = ("P2", "B5", "B3")
GateStatus = Literal["pass", "fail", "not_estimable"]
Verdict = Literal["better", "worse", "tied"]

METHOD_DEFINITIONS = {
    "B1": ("AlphaPose", "single-model baseline"),
    "B2": ("OpenPose", "single-model baseline"),
    "B3": ("Detectron", "strong single-model baseline"),
    "B4": ("Mean3", "arithmetic mean of the three models"),
    "B5": ("Median3", "median of the three models"),
    "B6": ("Confidence-weighted", "raw ankle-confidence weighted mean"),
    "P2": ("Ours", "ridge reliability, weighted median, ESS/common-mode gate"),
    "Oracle": ("Oracle", "per-clip minimum-error model; upper bound only"),
}


def _require_probability(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be within [0, 1]")


@dataclass(frozen=True)
class EvaluationConfig:
    """Frozen evaluation settings.

    The gate thresholds are the pre-registered values from the specification;
    changing one changes the meaning of a reported gate, not a tuning choice.
    The bootstrap seed is fixed so the same artefact reproduces the same
    percentile intervals.
    """

    models: tuple[str, ...] = MODEL_ORDER
    expected_participants: int = 11
    expected_complete_case_clips: int = 88
    bootstrap_replicates: int = 10_000
    bootstrap_seed: int = 20261118
    bootstrap_confidence: float = 0.95
    alpha: float = 0.05
    confidence_error_threshold_steps_min: float = 5.0
    min_ess: float = 2.0
    coverage_target: float = 0.8
    g1_max_mae_steps_min: float = 1.20
    g2_max_mae_steps_min: float = 1.00
    g3_max_false_confidence_rate: float = 0.10
    g4_min_spearman: float = 0.30
    s1_max_mae_steps_min: float = 0.93
    s2_max_worst_subject_mae_steps_min: float = 3.00
    calibration_bins: int = 5
    coverage_curve_targets: tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.6)

    def __post_init__(self) -> None:
        if tuple(self.models) != MODEL_ORDER:
            raise ValueError(f"models must be exactly {MODEL_ORDER}")
        if self.expected_participants < 1:
            raise ValueError("expected_participants must be positive")
        if self.expected_complete_case_clips < 1:
            raise ValueError("expected_complete_case_clips must be positive")
        if self.bootstrap_replicates < 1:
            raise ValueError("bootstrap_replicates must be at least 1")
        if not 0.0 < self.bootstrap_confidence < 1.0:
            raise ValueError("bootstrap_confidence must be within (0, 1)")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be within (0, 1)")
        _require_non_negative_finite(
            "confidence_error_threshold_steps_min", self.confidence_error_threshold_steps_min
        )
        _require_non_negative_finite("min_ess", self.min_ess)
        if not 0.0 < self.coverage_target <= 1.0:
            raise ValueError("coverage_target must be within (0, 1]")
        for name in (
            "g1_max_mae_steps_min",
            "g2_max_mae_steps_min",
            "g3_max_false_confidence_rate",
            "g4_min_spearman",
            "s1_max_mae_steps_min",
            "s2_max_worst_subject_mae_steps_min",
        ):
            _require_non_negative_finite(name, float(getattr(self, name)))
        if self.calibration_bins < 2:
            raise ValueError("calibration_bins must be at least 2")
        if not self.coverage_curve_targets:
            raise ValueError("coverage_curve_targets must not be empty")
        for target in self.coverage_curve_targets:
            if not 0.0 < target <= 1.0:
                raise ValueError("coverage_curve_targets must be within (0, 1]")


@dataclass(frozen=True)
class FusionClipRecord:
    """The fusion fields the internal experiment consumes from one clip."""

    clip_key: str
    participant_id: str
    models: tuple[str, ...]
    cadence_steps_min: tuple[float, ...]
    fused_cadence_steps_min: float
    predicted_error_steps_min: float
    ess: float
    flags: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.clip_key or not self.participant_id:
            raise ValueError("clip and participant identifiers must not be empty")
        if len(self.models) != len(self.cadence_steps_min) or not self.models:
            raise ValueError("fusion model and cadence lengths must agree")
        if len(set(self.models)) != len(self.models):
            raise ValueError("fusion models must be unique")
        if not all(math.isfinite(value) for value in self.cadence_steps_min):
            raise ValueError("fusion cadences must be finite")
        if not all(value in MODEL_ORDER for value in self.models):
            raise ValueError("fusion model name is outside the known model set")
        _require_finite("fused_cadence_steps_min", self.fused_cadence_steps_min)
        if (
            not min(self.cadence_steps_min)
            <= self.fused_cadence_steps_min
            <= max(self.cadence_steps_min)
        ):
            raise ValueError("fused cadence must lie within the model cadences")
        _require_non_negative_finite("predicted_error_steps_min", self.predicted_error_steps_min)
        if not math.isfinite(self.ess) or self.ess < 1.0 - 1e-9:
            raise ValueError("effective sample size must be at least 1")
        if len(set(self.flags)) != len(self.flags):
            raise ValueError("clip flags must be unique")

    def is_complete_case(self, models: Sequence[str] = MODEL_ORDER) -> bool:
        return set(self.models) == set(models)

    def cadence_for(self, model: str) -> float:
        try:
            return self.cadence_steps_min[self.models.index(model)]
        except ValueError as exc:
            raise StageError("evaluation", f"{self.clip_key} has no cadence for {model}") from exc


@dataclass(frozen=True)
class CoveragePlan:
    """The frozen selective operating point copied from the fusion artefact."""

    n_clips: int
    target_retained: int
    actual_coverage: float
    primary_coverage: float
    coverage_shortfall: bool
    unstable: bool
    primary_presentation: Literal["subject_mae", "coverage_error_curve"]
    retained_clip_keys: tuple[str, ...]
    primary_clip_keys: tuple[str, ...]
    excluded_subjects: tuple[str, ...]
    subject_exclusion_fraction: float

    def __post_init__(self) -> None:
        if self.n_clips < 1:
            raise ValueError("n_clips must be positive")
        if not 0 <= self.target_retained <= self.n_clips:
            raise ValueError("target_retained must be within [0, n_clips]")
        _require_probability("actual_coverage", self.actual_coverage)
        _require_probability("primary_coverage", self.primary_coverage)
        _require_probability("subject_exclusion_fraction", self.subject_exclusion_fraction)
        if len(set(self.retained_clip_keys)) != len(self.retained_clip_keys):
            raise ValueError("retained clip keys must be unique")
        if len(set(self.primary_clip_keys)) != len(self.primary_clip_keys):
            raise ValueError("primary clip keys must be unique")
        if not set(self.primary_clip_keys) <= set(self.retained_clip_keys):
            raise ValueError("primary clip keys must be a subset of retained clip keys")
        if self.primary_presentation not in ("subject_mae", "coverage_error_curve"):
            raise ValueError("unknown primary presentation")


@dataclass(frozen=True)
class EvaluationUnit:
    """One complete-case clip with every method's cadence and the reference."""

    clip_key: str
    participant_id: str
    reference_cadence_steps_min: float
    values: tuple[tuple[str, float], ...]
    predicted_error_steps_min: float
    ess: float
    flags: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.clip_key or not self.participant_id:
            raise ValueError("clip and participant identifiers must not be empty")
        _require_finite("reference_cadence_steps_min", self.reference_cadence_steps_min)
        if tuple(code for code, _ in self.values) != METHOD_CODES:
            raise ValueError(f"method values must follow {METHOD_CODES}")
        if not all(math.isfinite(value) for _, value in self.values):
            raise ValueError("method cadences must be finite")
        _require_non_negative_finite("predicted_error_steps_min", self.predicted_error_steps_min)
        if not math.isfinite(self.ess) or self.ess < 1.0 - 1e-9:
            raise ValueError("effective sample size must be at least 1")

    def value(self, method: str) -> float:
        for code, value in self.values:
            if code == method:
                return value
        raise StageError("evaluation", f"unknown method {method}")


@dataclass(frozen=True)
class SubjectError:
    participant_id: str
    n_clips: int
    estimated_cadence_steps_min: float
    reference_cadence_steps_min: float
    abs_error_steps_min: float


@dataclass(frozen=True)
class ParticipantClipValue:
    """One clip value contributed to a participant-level median estimate.

    Calibration and the weight exploration both aggregate clips to one value
    per participant. Keeping the aggregation in one typed function prevents the
    two analyses from silently using different denominators or a different
    median rule.
    """

    clip_key: str
    participant_id: str
    cadence_steps_min: float
    reference_cadence_steps_min: float

    def __post_init__(self) -> None:
        if not self.clip_key or not self.participant_id:
            raise ValueError("clip and participant identifiers must not be empty")
        _require_finite("cadence_steps_min", self.cadence_steps_min)
        _require_finite("reference_cadence_steps_min", self.reference_cadence_steps_min)


def participant_estimates(
    clips: Sequence[ParticipantClipValue],
) -> tuple[SubjectError, ...]:
    """Median clip cadence per participant, sorted by participant id.

    The reference cadence must be identical across every clip of a participant;
    a conflict is a data error rather than something to average away. Duplicate
    clip keys are rejected so a clip cannot be counted twice.
    """

    if not clips:
        raise StageError("evaluation", "participant aggregation needs at least one clip")
    grouped: dict[str, list[float]] = {}
    references: dict[str, float] = {}
    seen: set[str] = set()
    for clip in clips:
        if clip.clip_key in seen:
            raise StageError(
                "evaluation",
                f"duplicate clip key in participant aggregation: {clip.clip_key}",
            )
        seen.add(clip.clip_key)
        grouped.setdefault(clip.participant_id, []).append(clip.cadence_steps_min)
        reference = references.setdefault(clip.participant_id, clip.reference_cadence_steps_min)
        if not math.isclose(
            reference,
            clip.reference_cadence_steps_min,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise StageError(
                "evaluation",
                f"{clip.participant_id} has conflicting reference cadences",
            )

    estimates: list[SubjectError] = []
    for participant_id in sorted(grouped):
        values = grouped[participant_id]
        estimate = float(np.median(values))
        reference = references[participant_id]
        estimates.append(
            SubjectError(
                participant_id=participant_id,
                n_clips=len(values),
                estimated_cadence_steps_min=estimate,
                reference_cadence_steps_min=reference,
                abs_error_steps_min=abs(estimate - reference),
            )
        )
    return tuple(estimates)


@dataclass(frozen=True)
class MethodMetrics:
    method: str
    label: str
    description: str
    n_subjects: int
    n_clips: int
    mae_steps_min: float
    pearson_r: float | None
    bland_altman_bias_steps_min: float | None
    bland_altman_loa_low_steps_min: float | None
    bland_altman_loa_high_steps_min: float | None
    worst_subject_mae_steps_min: float
    subject_errors: tuple[SubjectError, ...]


@dataclass(frozen=True)
class Interval:
    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    n_valid: int


@dataclass(frozen=True)
class MethodBootstrap:
    method: str
    mae_steps_min: Interval
    pearson_r: Interval
    worst_subject_mae_steps_min: Interval


@dataclass(frozen=True)
class ComparisonBootstrap:
    method: str
    reference_method: str
    mae_difference_steps_min: Interval
    pearson_r_difference: Interval


@dataclass(frozen=True)
class PairedTest:
    method: str
    reference_method: str
    n_pairs: int
    n_nonzero: int
    median_abs_error_difference_steps_min: float
    wilcoxon_statistic: float
    p_value: float
    p_value_holm: float | None
    reject_after_holm: bool | None
    rank_biserial: float
    note: str | None


@dataclass(frozen=True)
class CalibrationBin:
    bin_index: int
    n: int
    sigma_min_steps_min: float
    sigma_max_steps_min: float
    sigma_median_steps_min: float
    abs_error_median_steps_min: float
    abs_error_q1_steps_min: float
    abs_error_q3_steps_min: float


@dataclass(frozen=True)
class CalibrationReport:
    n_predictions: int
    n_participants: int
    overall_spearman: float | None
    within_subject_spearman: float | None
    g4_min_spearman: float
    bins: tuple[CalibrationBin, ...]
    subject_clustered_overall: Interval
    subject_clustered_within: Interval


@dataclass(frozen=True)
class FalseConfidenceReport:
    n_complete_case_clips: int
    denominator_clips: int
    numerator_clips: int
    rate: float | None
    threshold_steps_min: float
    min_ess: float
    denominator_clip_keys: tuple[str, ...]


@dataclass(frozen=True)
class GateResult:
    gate: str
    hypothesis: str
    description: str
    status: GateStatus
    value: float | None
    threshold: float
    comparator: Literal["<=", ">="]
    unit: str
    n: int
    reason: str | None


@dataclass(frozen=True)
class CoverageErrorPoint:
    kind: Literal["ranked", "all_clips", "gate_primary_set"]
    coverage: float
    n_clips: int
    n_subjects: int
    p2_mae_steps_min: float
    median3_mae_steps_min: float
    detectron_mae_steps_min: float
    p2_minus_median3_steps_min: float


@dataclass(frozen=True)
class CoverageCurve:
    universe_n_clips: int
    universe_n_subjects: int
    eligible_n_clips: int
    points: tuple[CoverageErrorPoint, ...]


@dataclass(frozen=True)
class HeadToHead:
    """Subject-level comparison against one pre-registered baseline."""

    method: str
    reference_method: str
    n_subjects: int
    mae_difference_steps_min: float
    wins: int
    ties: int
    losses: int
    verdict: Verdict


@dataclass(frozen=True)
class ConfidenceWeighting:
    n_complete_case_clips: int
    n_equal_weight_fallback: int
    fallback_clip_keys: tuple[str, ...]
    rule: str


@dataclass(frozen=True)
class DecisionSummary:
    code: str
    conclusion: str
    action: str
    positioning_code: str
    positioning_note: str


@dataclass(frozen=True)
class InternalReport:
    run_id: str
    config: EvaluationConfig
    models: tuple[str, ...]
    n_clips_all: int
    n_complete_case_clips: int
    n_complete_case_subjects: int
    complete_case_clip_keys: tuple[str, ...]
    complete_case_participants: tuple[str, ...]
    missing_by_model: tuple[tuple[str, int], ...]
    coverage_100: tuple[MethodMetrics, ...]
    coverage_80: tuple[MethodMetrics, ...]
    coverage_80_available: bool
    coverage_80_reason: str | None
    comparisons_100: tuple[PairedTest, ...]
    comparisons_80: tuple[PairedTest, ...]
    head_to_head: tuple[HeadToHead, ...]
    method_bootstrap_100: tuple[MethodBootstrap, ...]
    method_bootstrap_80: tuple[MethodBootstrap, ...]
    comparison_bootstrap_100: tuple[ComparisonBootstrap, ...]
    comparison_bootstrap_80: tuple[ComparisonBootstrap, ...]
    confidence_weighting: ConfidenceWeighting
    false_confidence: FalseConfidenceReport
    calibration: CalibrationReport
    gates: tuple[GateResult, ...]
    coverage_curve: CoverageCurve
    coverage_plan: CoveragePlan
    coverage_80_unstable: bool
    primary_presentation: Literal["subject_mae", "coverage_error_curve"]
    decision: DecisionSummary
    oracle_policy: str


def load_fusion_clips(payload: Mapping[str, Any]) -> tuple[FusionClipRecord, ...]:
    """Rebuild typed fusion clip rows from the fusion artefact payload."""

    rows = payload.get("clips")
    if not isinstance(rows, (list, tuple)):
        raise StageError("evaluation", "fusion artefact has no clips list")
    clips: list[FusionClipRecord] = []
    for row in rows:
        try:
            data = dict(row)
            clips.append(
                FusionClipRecord(
                    clip_key=str(data["clip_key"]),
                    participant_id=str(data["participant_id"]),
                    models=tuple(str(model) for model in data["models"]),
                    cadence_steps_min=tuple(float(value) for value in data["cadence_steps_min"]),
                    fused_cadence_steps_min=float(data["fused_cadence_steps_min"]),
                    predicted_error_steps_min=float(data["predicted_error_steps_min"]),
                    ess=float(data["ess"]),
                    flags=tuple(str(flag) for flag in data.get("flags", ())),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError("evaluation", f"malformed fusion clip row: {exc}") from exc
    keys = [clip.clip_key for clip in clips]
    if len(set(keys)) != len(keys):
        raise StageError("evaluation", "fusion artefact contains duplicate clip keys")
    return tuple(sorted(clips, key=lambda clip: clip.clip_key))


def load_coverage_plan(payload: Mapping[str, Any]) -> CoveragePlan:
    """Rebuild the frozen 80% coverage plan from the fusion artefact."""

    row = payload.get("coverage_80")
    if not isinstance(row, Mapping):
        raise StageError("evaluation", "fusion artefact has no coverage_80 object")
    try:
        return CoveragePlan(
            n_clips=int(row["n_clips"]),
            target_retained=int(row["target_retained"]),
            actual_coverage=float(row["actual_coverage"]),
            primary_coverage=float(row["primary_coverage"]),
            coverage_shortfall=bool(row["coverage_shortfall"]),
            unstable=bool(row["unstable"]),
            primary_presentation=str(row["primary_presentation"]),  # type: ignore[arg-type]
            retained_clip_keys=tuple(str(key) for key in row["retained_clip_keys"]),
            primary_clip_keys=tuple(str(key) for key in row["primary_clip_keys"]),
            excluded_subjects=tuple(str(value) for value in row["excluded_subjects"]),
            subject_exclusion_fraction=float(row["subject_exclusion_fraction"]),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise StageError("evaluation", f"malformed coverage_80 object: {exc}") from exc


def build_units(
    clips: Sequence[FusionClipRecord],
    predictions: Sequence[ReliabilityPrediction],
    config: EvaluationConfig = EvaluationConfig(),
) -> tuple[tuple[EvaluationUnit, ...], ConfidenceWeighting]:
    """Build one method-complete row per complete-case clip.

    Every method sees the same clip set. A clip without all three model
    cadences is excluded from the primary comparison rather than giving one
    method a different denominator.
    """

    complete = tuple(clip for clip in clips if clip.is_complete_case(config.models))
    if not complete:
        raise StageError("evaluation", "no complete-case clips")

    prediction_by_key: dict[tuple[str, str], ReliabilityPrediction] = {}
    for row in predictions:
        key = (row.clip_key, row.model)
        if key in prediction_by_key:
            raise StageError("evaluation", f"duplicate reliability prediction: {key}")
        prediction_by_key[key] = row

    references: dict[str, float] = {}
    units: list[EvaluationUnit] = []
    fallback_keys: list[str] = []
    for clip in complete:
        cadence = {model: clip.cadence_for(model) for model in config.models}
        confidences: list[float | None] = []
        for model in config.models:
            prediction = prediction_by_key.get((clip.clip_key, model))
            if prediction is None:
                raise StageError(
                    "evaluation",
                    f"{clip.clip_key} is missing the reliability prediction for {model}",
                )
            if prediction.participant_id != clip.participant_id:
                raise StageError(
                    "evaluation",
                    f"{clip.clip_key} participant disagrees with its reliability prediction",
                )
            if not math.isclose(
                prediction.cadence_steps_min,
                cadence[model],
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise StageError(
                    "evaluation",
                    f"{clip.clip_key} cadence disagrees between fusion and reliability",
                )
            reference = references.setdefault(
                clip.participant_id, prediction.reference_cadence_steps_min
            )
            if not math.isclose(
                reference,
                prediction.reference_cadence_steps_min,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise StageError(
                    "evaluation",
                    f"{clip.participant_id} has conflicting reference cadences",
                )
            confidences.append(prediction.features.ankle_confidence_mean)

        if any(value is None for value in confidences):
            weights = np.full(len(config.models), 1.0 / len(config.models))
            fallback_keys.append(clip.clip_key)
        else:
            values = np.asarray([float(value) for value in confidences], dtype=float)
            total = float(values.sum())
            if total <= 0.0:
                weights = np.full(len(config.models), 1.0 / len(config.models))
                fallback_keys.append(clip.clip_key)
            else:
                weights = values / total

        cadences = np.asarray([cadence[model] for model in config.models], dtype=float)
        oracle_model = min(
            config.models,
            key=lambda model: (
                abs(cadence[model] - references[clip.participant_id]),
                config.models.index(model),
            ),
        )
        values = (
            ("B1", cadence["Alphapose"]),
            ("B2", cadence["OpenPose"]),
            ("B3", cadence["Detectron"]),
            ("B4", float(cadences.mean())),
            ("B5", float(np.median(cadences))),
            ("B6", float(np.dot(weights, cadences))),
            ("P2", clip.fused_cadence_steps_min),
            ("Oracle", cadence[oracle_model]),
        )
        units.append(
            EvaluationUnit(
                clip_key=clip.clip_key,
                participant_id=clip.participant_id,
                reference_cadence_steps_min=references[clip.participant_id],
                values=values,
                predicted_error_steps_min=clip.predicted_error_steps_min,
                ess=clip.ess,
                flags=clip.flags,
            )
        )

    confidence = ConfidenceWeighting(
        n_complete_case_clips=len(complete),
        n_equal_weight_fallback=len(fallback_keys),
        fallback_clip_keys=tuple(sorted(fallback_keys)),
        rule=(
            "normalise the three raw ankle-confidence means; if any model lacks "
            "confidence or the total confidence is not positive, use equal weights "
            "for that clip and record it"
        ),
    )
    return tuple(sorted(units, key=lambda unit: unit.clip_key)), confidence


def _subject_estimates(
    units: Sequence[EvaluationUnit], method: str
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, tuple[int, ...]]:
    """Return sorted participants, their median clip cadence, reference, and n clips."""

    estimates = participant_estimates(
        [
            ParticipantClipValue(
                clip_key=unit.clip_key,
                participant_id=unit.participant_id,
                cadence_steps_min=unit.value(method),
                reference_cadence_steps_min=unit.reference_cadence_steps_min,
            )
            for unit in units
        ]
    )
    participants = tuple(row.participant_id for row in estimates)
    return (
        participants,
        np.asarray([row.estimated_cadence_steps_min for row in estimates], dtype=float),
        np.asarray([row.reference_cadence_steps_min for row in estimates], dtype=float),
        tuple(row.n_clips for row in estimates),
    )


def compute_metrics(
    units: Sequence[EvaluationUnit],
    method: str,
    config: EvaluationConfig = EvaluationConfig(),
) -> MethodMetrics:
    """Subject-level MAE, Pearson r, Bland-Altman limits, and worst subject."""

    if not units:
        raise StageError("evaluation", f"no evaluation units for {method}")
    participants, estimates, references_array, clip_counts = _subject_estimates(units, method)
    subject_errors = [
        SubjectError(
            participant_id=participant_id,
            n_clips=n_clips,
            estimated_cadence_steps_min=float(estimate),
            reference_cadence_steps_min=float(reference),
            abs_error_steps_min=abs(float(estimate) - float(reference)),
        )
        for participant_id, estimate, reference, n_clips in zip(
            participants, estimates, references_array, clip_counts, strict=True
        )
    ]
    errors = np.asarray([row.abs_error_steps_min for row in subject_errors], dtype=float)
    differences = estimates - references_array
    bias = float(differences.mean()) if differences.size else None
    if differences.size >= 2:
        sd = float(differences.std(ddof=1))
        loa_low = bias - 1.96 * sd if bias is not None else None
        loa_high = bias + 1.96 * sd if bias is not None else None
    else:
        loa_low = None
        loa_high = None
    label, description = METHOD_DEFINITIONS[method]
    return MethodMetrics(
        method=method,
        label=label,
        description=description,
        n_subjects=len(subject_errors),
        n_clips=len(units),
        mae_steps_min=float(errors.mean()),
        pearson_r=_pearson(estimates, references_array),
        bland_altman_bias_steps_min=bias,
        bland_altman_loa_low_steps_min=loa_low,
        bland_altman_loa_high_steps_min=loa_high,
        worst_subject_mae_steps_min=float(errors.max()),
        subject_errors=tuple(subject_errors),
    )


def _pearson(values: np.ndarray, targets: np.ndarray) -> float | None:
    if values.size < 3 or targets.size != values.size:
        return None
    if np.all(values == values[0]) or np.all(targets == targets[0]):
        return None
    statistic = float(np.corrcoef(values, targets)[0, 1])
    return statistic if math.isfinite(statistic) else None


def head_to_head(units: Sequence[EvaluationUnit], method: str, reference_method: str) -> HeadToHead:
    """Compare two methods by subject-level absolute error."""

    participants, estimates, references, _ = _subject_estimates(units, method)
    ref_participants, ref_estimates, ref_references, _ = _subject_estimates(units, reference_method)
    if participants != ref_participants:
        raise StageError("evaluation", "head-to-head methods cover different subjects")
    if not np.allclose(references, ref_references, rtol=0.0, atol=1e-12):
        raise StageError("evaluation", "head-to-head methods have conflicting references")
    errors = np.abs(estimates - references)
    ref_errors = np.abs(ref_estimates - ref_references)
    tied = np.isclose(errors, ref_errors, rtol=0.0, atol=1e-12)
    non_tied = ~tied
    wins = int(np.sum(errors[non_tied] < ref_errors[non_tied]))
    losses = int(np.sum(errors[non_tied] > ref_errors[non_tied]))
    difference = float(errors.mean() - ref_errors.mean())
    if math.isclose(difference, 0.0, abs_tol=1e-12):
        verdict: Verdict = "tied"
    elif difference < 0.0:
        verdict = "better"
    else:
        verdict = "worse"
    return HeadToHead(
        method=method,
        reference_method=reference_method,
        n_subjects=len(participants),
        mae_difference_steps_min=difference,
        wins=wins,
        ties=int(tied.sum()),
        losses=losses,
        verdict=verdict,
    )


def holm_adjust(p_values: Sequence[float]) -> tuple[float, ...]:
    """Holm step-down adjustment, returned in the input order."""

    raw = np.asarray(p_values, dtype=float)
    if raw.ndim != 1:
        raise StageError("evaluation", "Holm input must be one-dimensional")
    if not np.isfinite(raw).all() or np.any(raw < 0.0) or np.any(raw > 1.0):
        raise StageError("evaluation", "Holm p-values must be finite and within [0, 1]")
    if raw.size == 0:
        return ()
    order = np.argsort(raw, kind="stable")
    adjusted = np.empty(raw.size, dtype=float)
    running = 0.0
    for position, index in enumerate(order):
        value = float(raw[index]) * (raw.size - position)
        running = max(running, value)
        adjusted[index] = min(1.0, running)
    return tuple(float(value) for value in adjusted)


def _holm_family(comparisons: Sequence[PairedTest], alpha: float) -> tuple[PairedTest, ...]:
    adjusted = holm_adjust([row.p_value for row in comparisons])
    return tuple(
        replace(
            row,
            p_value_holm=p_value,
            reject_after_holm=(p_value <= alpha),
        )
        for row, p_value in zip(comparisons, adjusted, strict=True)
    )


def paired_wilcoxon(
    units: Sequence[EvaluationUnit],
    method: str,
    reference_method: str,
) -> PairedTest:
    """Two-sided exact Wilcoxon signed-rank test on subject absolute errors."""

    errors = _subject_errors(units, method)
    reference_errors = _subject_errors(units, reference_method)
    participants = sorted(set(errors) & set(reference_errors))
    if set(errors) != set(reference_errors):
        raise StageError("evaluation", "paired methods cover different subjects")
    differences = np.asarray(
        [errors[participant] - reference_errors[participant] for participant in participants],
        dtype=float,
    )
    nonzero = differences[differences != 0.0]
    if nonzero.size == 0:
        return PairedTest(
            method=method,
            reference_method=reference_method,
            n_pairs=len(participants),
            n_nonzero=0,
            median_abs_error_difference_steps_min=0.0,
            wilcoxon_statistic=0.0,
            p_value=1.0,
            p_value_holm=None,
            reject_after_holm=None,
            rank_biserial=0.0,
            note="all paired differences are zero; p=1.0 by convention",
        )

    result = wilcoxon(
        differences,
        zero_method="wilcox",
        alternative="two-sided",
        method="exact",
    )
    ranks = rankdata(np.abs(nonzero))
    positive = float(ranks[nonzero > 0.0].sum())
    negative = float(ranks[nonzero < 0.0].sum())
    total = positive + negative
    effect = (positive - negative) / total if total > 0.0 else 0.0
    return PairedTest(
        method=method,
        reference_method=reference_method,
        n_pairs=len(participants),
        n_nonzero=int(nonzero.size),
        median_abs_error_difference_steps_min=float(np.median(differences)),
        wilcoxon_statistic=float(result.statistic),
        p_value=float(result.pvalue),
        p_value_holm=None,
        reject_after_holm=None,
        rank_biserial=effect,
        note=(
            None
            if int(nonzero.size) == len(participants)
            else f"{len(participants) - int(nonzero.size)} zero differences dropped"
        ),
    )


def _subject_errors(units: Sequence[EvaluationUnit], method: str) -> dict[str, float]:
    participants, estimates, references, _ = _subject_estimates(units, method)
    return {
        participant_id: abs(float(estimate) - float(reference))
        for participant_id, estimate, reference in zip(
            participants, estimates, references, strict=True
        )
    }


def _aligned_subject_arrays(
    units: Sequence[EvaluationUnit],
    methods: Sequence[str],
) -> tuple[tuple[str, ...], np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return participants, references, and per-method estimates/errors.

    Every method must cover the same participants with the same reference
    cadence; otherwise the bootstrap pairs would silently mix different
    denominators.
    """

    if not methods:
        raise StageError("evaluation", "bootstrap needs at least one method")
    rows = {method: _subject_estimates(units, method) for method in methods}
    participants = rows[methods[0]][0]
    references = rows[methods[0]][2]
    estimates: dict[str, np.ndarray] = {}
    errors: dict[str, np.ndarray] = {}
    for method in methods:
        method_participants, method_estimates, method_references, _ = rows[method]
        if method_participants != participants:
            raise StageError("evaluation", "bootstrap methods cover different subjects")
        if not np.allclose(method_references, references, rtol=0.0, atol=1e-12):
            raise StageError("evaluation", "bootstrap methods have conflicting reference cadences")
        estimates[method] = method_estimates
        errors[method] = np.abs(method_estimates - references)
    return participants, references, estimates, errors


def bootstrap_methods(
    units: Sequence[EvaluationUnit],
    methods: Sequence[str],
    config: EvaluationConfig = EvaluationConfig(),
) -> tuple[MethodBootstrap, ...]:
    """Subject-level percentile bootstrap for MAE, r, and worst-subject MAE."""

    participants, references, estimates, errors = _aligned_subject_arrays(units, methods)
    if len(participants) < 2:
        raise StageError("evaluation", "bootstrap needs at least two subjects")
    n = len(participants)
    rng = np.random.default_rng(config.bootstrap_seed)
    samples = rng.integers(0, n, size=(config.bootstrap_replicates, n))
    mae_samples = {method: errors[method][samples].mean(axis=1) for method in methods}
    worst_samples = {method: errors[method][samples].max(axis=1) for method in methods}
    r_samples = {
        method: _vectorised_pearson(estimates[method][samples], references[samples])
        for method in methods
    }

    output: list[MethodBootstrap] = []
    for method in methods:
        point = compute_metrics(units, method, config)
        output.append(
            MethodBootstrap(
                method=method,
                mae_steps_min=_interval(
                    point.mae_steps_min,
                    mae_samples[method],
                    config.bootstrap_confidence,
                ),
                pearson_r=_interval(
                    point.pearson_r,
                    r_samples[method],
                    config.bootstrap_confidence,
                ),
                worst_subject_mae_steps_min=_interval(
                    point.worst_subject_mae_steps_min,
                    worst_samples[method],
                    config.bootstrap_confidence,
                ),
            )
        )
    return tuple(output)


def bootstrap_comparisons(
    units: Sequence[EvaluationUnit],
    methods: Sequence[str],
    reference_methods: Sequence[str],
    config: EvaluationConfig = EvaluationConfig(),
) -> tuple[ComparisonBootstrap, ...]:
    """Bootstrap MAE and r differences against the pre-registered references."""

    references = tuple(reference_methods)
    if not references:
        raise StageError("evaluation", "bootstrap needs at least one reference method")
    all_methods = tuple(dict.fromkeys((*methods, *references)))
    participants, reference_values, estimates, errors = _aligned_subject_arrays(units, all_methods)
    if len(participants) < 2:
        raise StageError("evaluation", "bootstrap needs at least two subjects")
    n = len(participants)
    rng = np.random.default_rng(config.bootstrap_seed)
    samples = rng.integers(0, n, size=(config.bootstrap_replicates, n))
    r_values = {
        method: _vectorised_pearson(estimates[method][samples], reference_values[samples])
        for method in all_methods
    }
    mae_samples = {method: errors[method][samples].mean(axis=1) for method in all_methods}

    output: list[ComparisonBootstrap] = []
    for reference_method in references:
        reference_point = compute_metrics(units, reference_method, config)
        for method in methods:
            if method == reference_method:
                continue
            point = compute_metrics(units, method, config)
            output.append(
                ComparisonBootstrap(
                    method=method,
                    reference_method=reference_method,
                    mae_difference_steps_min=_interval(
                        point.mae_steps_min - reference_point.mae_steps_min,
                        mae_samples[method] - mae_samples[reference_method],
                        config.bootstrap_confidence,
                    ),
                    pearson_r_difference=_interval(
                        None
                        if point.pearson_r is None or reference_point.pearson_r is None
                        else point.pearson_r - reference_point.pearson_r,
                        r_values[method] - r_values[reference_method],
                        config.bootstrap_confidence,
                    ),
                )
            )
    return tuple(output)


def _vectorised_pearson(values: np.ndarray, targets: np.ndarray) -> np.ndarray:
    if values.ndim != 2 or targets.shape != values.shape:
        raise StageError("evaluation", "bootstrap Pearson inputs must share a 2-D shape")
    left = values - values.mean(axis=1, keepdims=True)
    right = targets - targets.mean(axis=1, keepdims=True)
    numerator = (left * right).sum(axis=1)
    denominator = np.sqrt(np.square(left).sum(axis=1) * np.square(right).sum(axis=1))
    output = np.full(values.shape[0], np.nan)
    valid = denominator > 0.0
    output[valid] = numerator[valid] / denominator[valid]
    return output


def _interval(estimate: float | None, samples: np.ndarray, confidence: float) -> Interval:
    values = np.asarray(samples, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return Interval(estimate=estimate, ci_low=None, ci_high=None, n_valid=0)
    tail = (1.0 - confidence) / 2.0
    return Interval(
        estimate=estimate,
        ci_low=float(np.quantile(values, tail)),
        ci_high=float(np.quantile(values, 1.0 - tail)),
        n_valid=int(values.size),
    )


class CalibrationConfig(Protocol):
    """Fields the shared calibration report needs from any frozen config."""

    bootstrap_replicates: int
    bootstrap_seed: int
    bootstrap_confidence: float
    calibration_bins: int
    g4_min_spearman: float


def calibration_report(
    predictions: Sequence[ReliabilityPrediction],
    config: CalibrationConfig = EvaluationConfig(),
) -> CalibrationReport:
    """Calibration rho, within-subject rho, bins, and clustered intervals."""

    rows = list(predictions)
    if not rows:
        raise StageError("evaluation", "calibration needs at least one prediction")
    sigma = np.asarray([row.sigma_hat_steps_min for row in rows], dtype=float)
    errors = np.asarray([row.abs_error_steps_min for row in rows], dtype=float)
    participants = np.asarray([row.participant_id for row in rows], dtype=object)
    overall = clustered_spearman_interval(
        sigma,
        errors,
        participants,
        config,
        within_subject=False,
    )
    within = clustered_spearman_interval(
        sigma,
        errors,
        participants,
        config,
        within_subject=True,
    )

    return CalibrationReport(
        n_predictions=len(rows),
        n_participants=len(set(participants.tolist())),
        overall_spearman=overall.estimate,
        within_subject_spearman=within.estimate,
        g4_min_spearman=config.g4_min_spearman,
        bins=_calibration_bins(sigma, errors, config.calibration_bins),
        subject_clustered_overall=Interval(
            estimate=overall.estimate,
            ci_low=overall.ci_low,
            ci_high=overall.ci_high,
            n_valid=overall.n_valid,
        ),
        subject_clustered_within=Interval(
            estimate=within.estimate,
            ci_low=within.ci_low,
            ci_high=within.ci_high,
            n_valid=within.n_valid,
        ),
    )


def _calibration_bins(
    sigma: np.ndarray, errors: np.ndarray, n_bins: int
) -> tuple[CalibrationBin, ...]:
    order = np.argsort(sigma, kind="stable")
    chunks = np.array_split(order, n_bins)
    bins: list[CalibrationBin] = []
    for bin_index, indices in enumerate(chunks):
        if indices.size == 0:
            continue
        predicted = sigma[indices]
        observed = errors[indices]
        bins.append(
            CalibrationBin(
                bin_index=bin_index,
                n=int(indices.size),
                sigma_min_steps_min=float(predicted.min()),
                sigma_max_steps_min=float(predicted.max()),
                sigma_median_steps_min=float(np.median(predicted)),
                abs_error_median_steps_min=float(np.median(observed)),
                abs_error_q1_steps_min=float(np.quantile(observed, 0.25)),
                abs_error_q3_steps_min=float(np.quantile(observed, 0.75)),
            )
        )
    return tuple(bins)


def all_models_exceed_error_threshold(
    abs_errors_steps_min: Sequence[float],
    threshold_steps_min: float,
) -> bool:
    """Whether every model absolute error is strictly above the threshold.

    This is the shared "all models are wrong" predicate behind the false
    confidence denominator and the agreement common-mode definition. The
    comparison is strict, so an error exactly on the threshold is not a
    failure.
    """

    if not math.isfinite(threshold_steps_min) or threshold_steps_min < 0.0:
        raise ValueError("threshold_steps_min must be a finite non-negative number")
    errors = tuple(float(value) for value in abs_errors_steps_min)
    if not errors:
        return False
    for value in errors:
        _require_non_negative_finite("abs_error_steps_min", value)
    return all(value > threshold_steps_min for value in errors)


def false_confidence_report(
    units: Sequence[EvaluationUnit],
    config: EvaluationConfig = EvaluationConfig(),
) -> FalseConfidenceReport:
    """Share of all-model-wrong clips that the gate still calls reliable."""

    denominator = [
        unit
        for unit in units
        if all_models_exceed_error_threshold(
            tuple(
                abs(unit.value(method) - unit.reference_cadence_steps_min)
                for method in SINGLE_MODEL_METHODS
            ),
            config.confidence_error_threshold_steps_min,
        )
    ]
    numerator = sum(
        1
        for unit in denominator
        if unit.ess >= config.min_ess and COMMON_MODE_RISK_FLAG not in unit.flags
    )
    rate = numerator / len(denominator) if denominator else None
    return FalseConfidenceReport(
        n_complete_case_clips=len(units),
        denominator_clips=len(denominator),
        numerator_clips=numerator,
        rate=rate,
        threshold_steps_min=config.confidence_error_threshold_steps_min,
        min_ess=config.min_ess,
        denominator_clip_keys=tuple(unit.clip_key for unit in denominator),
    )


def coverage_error_curve(
    units: Sequence[EvaluationUnit],
    primary_units: Sequence[EvaluationUnit],
    excluded_subjects: Sequence[str],
    config: EvaluationConfig = EvaluationConfig(),
) -> CoverageCurve:
    """Coverage-error trade-off on the subjects kept for primary statistics."""

    excluded = set(excluded_subjects)
    universe = [unit for unit in units if unit.participant_id not in excluded]
    if not universe:
        raise StageError("evaluation", "coverage curve has no subjects")
    eligible = [
        unit
        for unit in universe
        if unit.ess >= config.min_ess and COMMON_MODE_RISK_FLAG not in unit.flags
    ]
    eligible.sort(key=lambda unit: (unit.predicted_error_steps_min, unit.clip_key))
    if not eligible:
        raise StageError("evaluation", "coverage curve has no gate-eligible clips")

    points: list[CoverageErrorPoint] = []
    for target in config.coverage_curve_targets:
        count = min(
            len(eligible),
            max(1, int(math.floor(target * len(universe) + 1e-9))),
        )
        selected = eligible[:count]
        points.append(
            _coverage_point(
                kind="ranked",
                selected=selected,
                universe_size=len(universe),
                config=config,
            )
        )
    points.append(
        _coverage_point(
            kind="all_clips",
            selected=universe,
            universe_size=len(universe),
            config=config,
        )
    )
    points.append(
        _coverage_point(
            kind="gate_primary_set",
            selected=list(primary_units),
            universe_size=len(universe),
            config=config,
        )
    )
    points.sort(key=lambda point: (-point.coverage, point.kind))
    return CoverageCurve(
        universe_n_clips=len(universe),
        universe_n_subjects=len({unit.participant_id for unit in universe}),
        eligible_n_clips=len(eligible),
        points=tuple(points),
    )


def _coverage_point(
    *,
    kind: Literal["ranked", "all_clips", "gate_primary_set"],
    selected: Sequence[EvaluationUnit],
    universe_size: int,
    config: EvaluationConfig,
) -> CoverageErrorPoint:
    metrics = {
        method: compute_metrics(selected, method, config) for method in COVERAGE_CURVE_METHODS
    }
    return CoverageErrorPoint(
        kind=kind,
        coverage=len(selected) / universe_size,
        n_clips=len(selected),
        n_subjects=metrics["P2"].n_subjects,
        p2_mae_steps_min=metrics["P2"].mae_steps_min,
        median3_mae_steps_min=metrics["B5"].mae_steps_min,
        detectron_mae_steps_min=metrics["B3"].mae_steps_min,
        p2_minus_median3_steps_min=(metrics["P2"].mae_steps_min - metrics["B5"].mae_steps_min),
    )


def _gate(
    *,
    gate: str,
    hypothesis: str,
    description: str,
    value: float | None,
    threshold: float,
    comparator: Literal["<=", ">="],
    unit: str,
    n: int,
    available: bool = True,
    unavailable_reason: str | None = None,
) -> GateResult:
    if not available or value is None:
        return GateResult(
            gate=gate,
            hypothesis=hypothesis,
            description=description,
            status="not_estimable",
            value=None,
            threshold=threshold,
            comparator=comparator,
            unit=unit,
            n=n,
            reason=unavailable_reason,
        )
    passed = value <= threshold if comparator == "<=" else value >= threshold
    return GateResult(
        gate=gate,
        hypothesis=hypothesis,
        description=description,
        status="pass" if passed else "fail",
        value=value,
        threshold=threshold,
        comparator=comparator,
        unit=unit,
        n=n,
        reason=None,
    )


def _positioning(head_to_head: Sequence[HeadToHead]) -> tuple[str, str]:
    """Classify the pre-registered P2-versus-baselines scenarios from D17."""

    rows = {row.reference_method: row for row in head_to_head}
    median = rows.get("B5")
    detectron = rows.get("B3")
    if median is None or detectron is None:
        return (
            "not_classified",
            "Head-to-head comparison against Median3 and Detectron is unavailable.",
        )
    if median.verdict == "worse":
        return (
            "p2_loses_median3",
            "Report the negative result for fusion against Median3; do not tune or select "
            "favourable metrics.",
        )
    if median.verdict == "better" and detectron.verdict == "worse":
        return (
            "p2_beats_median3_loses_detectron",
            "Position P2 as close to the best model when the best model is unknown, with "
            "abstain; do not claim to beat Detectron.",
        )
    if median.verdict == "better" and detectron.verdict in ("better", "tied"):
        return (
            "p2_beats_or_ties_both_baselines",
            "P2 is at least as good as Median3 and Detectron by subject-level MAE.",
        )
    if median.verdict == "tied":
        return (
            "p2_ties_median3",
            "P2 ties Median3 by subject-level MAE; report the comparison without claiming "
            "an improvement.",
        )
    return (
        "not_classified",
        "The head-to-head pattern is not covered by the pre-registered decision table.",
    )


def _decision(gates: Sequence[GateResult], head_to_head: Sequence[HeadToHead]) -> DecisionSummary:
    status = {row.gate: row.status for row in gates}
    positioning_code, positioning_note = _positioning(head_to_head)

    def summary(code: str, conclusion: str, action: str) -> DecisionSummary:
        return DecisionSummary(
            code=code,
            conclusion=conclusion,
            action=action,
            positioning_code=positioning_code,
            positioning_note=positioning_note,
        )

    if status.get("G1") == "pass" and status.get("G2") == "pass":
        if status.get("G3") == "pass" and status.get("G4") == "pass":
            return summary(
                "method_supported",
                "P2 meets the fusion, selective, safety, and calibration gates.",
                "Report P2 as the main contribution and report S1-S3 as stretch results.",
            )
        return summary(
            "fusion_supported_safety_or_calibration_gap",
            "P2 meets the fusion and selective gates but not every safety/calibration gate.",
            "Keep P2 as the fusion result and report the failed gate without adjustment.",
        )
    if status.get("G1") == "pass" and status.get("G2") == "not_estimable":
        return summary(
            "fusion_effective_selective_not_estimable",
            "Fusion is effective, but the selective operating point is not estimable.",
            "Keep G1 and report the coverage-error curve; do not claim selective prediction.",
        )
    if status.get("G1") == "fail" and status.get("G4") == "pass":
        return summary(
            "fusion_insufficient_reliability_retained",
            "Reliability predicts error, but the fusion strategy does not reach G1.",
            "Keep the reliability estimate as a contribution; report fusion as insufficient.",
        )
    if status.get("G1") == "fail" and status.get("G4") == "fail":
        return summary(
            "core_hypothesis_not_supported",
            "Neither fusion nor reliability calibration reaches its gate.",
            "Report the negative result and why confidence and consensus did not predict error.",
        )
    if status.get("G1") == "pass":
        return summary(
            "fusion_effective_selective_not_supported",
            "Fusion is effective, but the selective operating point is not supported.",
            "Keep G1 and analyse the gate ranking and coverage-error curve.",
        )
    return summary(
        "not_classified",
        "The gate combination is not covered by the pre-registered decision table.",
        "Report every gate and the coverage shortfall without changing thresholds.",
    )


def evaluate_internal(
    fusion_clips: Sequence[FusionClipRecord],
    coverage: CoveragePlan,
    predictions: Sequence[ReliabilityPrediction],
    run_id: str,
    config: EvaluationConfig = EvaluationConfig(),
) -> InternalReport:
    """Run every internal comparison and gate on the frozen source artefacts."""

    if not run_id:
        raise StageError("evaluation", "run_id must not be empty")
    clips = tuple(fusion_clips)
    if not clips:
        raise StageError("evaluation", "no fusion clips")
    units, confidence = build_units(clips, predictions, config)
    complete_keys = {unit.clip_key for unit in units}
    participants = tuple(sorted({unit.participant_id for unit in units}))
    if len(participants) != config.expected_participants:
        raise StageError(
            "evaluation",
            f"expected {config.expected_participants} complete-case participants, "
            f"got {len(participants)}",
        )
    if len(units) != config.expected_complete_case_clips:
        raise StageError(
            "evaluation",
            f"expected {config.expected_complete_case_clips} complete-case clips, got {len(units)}",
        )

    primary_keys = set(coverage.primary_clip_keys) & complete_keys
    primary_units = tuple(unit for unit in units if unit.clip_key in primary_keys)
    if not primary_units:
        raise StageError("evaluation", "coverage plan leaves no complete-case primary clips")

    coverage_100 = tuple(compute_metrics(units, method, config) for method in COVERAGE_100_METHODS)
    coverage_80 = tuple(
        compute_metrics(primary_units, method, config) for method in COVERAGE_80_METHODS
    )
    metrics_100 = {row.method: row for row in coverage_100}
    metrics_80 = {row.method: row for row in coverage_80}

    comparisons_100 = _holm_family(
        (
            paired_wilcoxon(units, "P2", "B5"),
            paired_wilcoxon(units, "P2", "B3"),
        ),
        config.alpha,
    )
    comparisons_80 = _holm_family(
        (
            paired_wilcoxon(primary_units, "P2", "B5"),
            paired_wilcoxon(primary_units, "P2", "B3"),
        ),
        config.alpha,
    )

    method_bootstrap_100 = bootstrap_methods(units, BOOTSTRAP_METHODS, config)
    method_bootstrap_80 = bootstrap_methods(primary_units, BOOTSTRAP_METHODS, config)
    comparison_bootstrap_100 = bootstrap_comparisons(
        units, COMPARISON_METHODS, REFERENCE_METHODS, config
    )
    comparison_bootstrap_80 = bootstrap_comparisons(
        primary_units, COMPARISON_METHODS, REFERENCE_METHODS, config
    )
    head_to_head_rows = tuple(
        head_to_head(units, "P2", reference) for reference in REFERENCE_METHODS
    )
    calibration = calibration_report(predictions, config)
    false_confidence = false_confidence_report(units, config)
    curve = coverage_error_curve(units, primary_units, coverage.excluded_subjects, config)

    coverage_available = not coverage.coverage_shortfall
    if coverage_available:
        coverage_reason = None
    else:
        coverage_reason = (
            "coverage_shortfall: "
            f"{len(coverage.primary_clip_keys)} of {coverage.n_clips} clips retained "
            f"(primary_coverage={coverage.primary_coverage:.2f}, "
            f"target={config.coverage_target:.2f})"
        )

    gates = (
        _gate(
            gate="G1",
            hypothesis="H1",
            description="P2 subject-level MAE at 100% coverage",
            value=metrics_100["P2"].mae_steps_min,
            threshold=config.g1_max_mae_steps_min,
            comparator="<=",
            unit="steps/min",
            n=metrics_100["P2"].n_subjects,
        ),
        _gate(
            gate="G2",
            hypothesis="H1b-2",
            description="P2 subject-level MAE at the selective operating point",
            value=metrics_80["P2"].mae_steps_min,
            threshold=config.g2_max_mae_steps_min,
            comparator="<=",
            unit="steps/min",
            n=metrics_80["P2"].n_subjects,
            available=coverage_available,
            unavailable_reason=coverage_reason,
        ),
        _gate(
            gate="G3",
            hypothesis="safety",
            description="false-confidence rate when all three models are wrong",
            value=false_confidence.rate,
            threshold=config.g3_max_false_confidence_rate,
            comparator="<=",
            unit="rate",
            n=false_confidence.denominator_clips,
            available=false_confidence.denominator_clips > 0,
            unavailable_reason=(
                "no complete-case clip has all three model errors above the threshold"
                if false_confidence.denominator_clips == 0
                else None
            ),
        ),
        _gate(
            gate="G4",
            hypothesis="H1b-1",
            description="Spearman rho between predicted and absolute error",
            value=calibration.overall_spearman,
            threshold=config.g4_min_spearman,
            comparator=">=",
            unit="rho",
            n=calibration.n_predictions,
            available=calibration.overall_spearman is not None,
            unavailable_reason=(
                "calibration rho is undefined" if calibration.overall_spearman is None else None
            ),
        ),
        _gate(
            gate="S1",
            hypothesis="stretch",
            description="P2 selective MAE reaches the Detectron 100% reference",
            value=metrics_80["P2"].mae_steps_min,
            threshold=config.s1_max_mae_steps_min,
            comparator="<=",
            unit="steps/min",
            n=metrics_80["P2"].n_subjects,
            available=coverage_available,
            unavailable_reason=coverage_reason,
        ),
        _gate(
            gate="S2",
            hypothesis="stretch",
            description="P2 worst subject MAE at the selective operating point",
            value=metrics_80["P2"].worst_subject_mae_steps_min,
            threshold=config.s2_max_worst_subject_mae_steps_min,
            comparator="<=",
            unit="steps/min",
            n=metrics_80["P2"].n_subjects,
            available=coverage_available,
            unavailable_reason=coverage_reason,
        ),
    )

    missing_by_model = tuple(
        (model, sum(model not in clip.models for clip in clips)) for model in config.models
    )
    return InternalReport(
        run_id=run_id,
        config=config,
        models=config.models,
        n_clips_all=len(clips),
        n_complete_case_clips=len(units),
        n_complete_case_subjects=len(participants),
        complete_case_clip_keys=tuple(sorted(complete_keys)),
        complete_case_participants=participants,
        missing_by_model=missing_by_model,
        coverage_100=coverage_100,
        coverage_80=coverage_80,
        coverage_80_available=coverage_available,
        coverage_80_reason=coverage_reason,
        comparisons_100=comparisons_100,
        comparisons_80=comparisons_80,
        head_to_head=head_to_head_rows,
        method_bootstrap_100=method_bootstrap_100,
        method_bootstrap_80=method_bootstrap_80,
        comparison_bootstrap_100=comparison_bootstrap_100,
        comparison_bootstrap_80=comparison_bootstrap_80,
        confidence_weighting=confidence,
        false_confidence=false_confidence,
        calibration=calibration,
        gates=gates,
        coverage_curve=curve,
        coverage_plan=coverage,
        coverage_80_unstable=coverage.unstable,
        primary_presentation=coverage.primary_presentation,
        decision=_decision(gates, head_to_head_rows),
        oracle_policy="oracle is an upper bound at 100% coverage and is excluded from 80%",
    )
