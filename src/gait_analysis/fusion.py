"""Reliability-weighted clip fusion, effective sample size, and abstention.

The analysis unit is a unique recording clip. Each model that produced an
accepted cadence for that clip contributes one ``sigma_hat`` estimate; the
fusion stage converts those estimates into weights, takes a weighted median of
the model cadences, and records how much independent model evidence remains
(ESS). It also combines pose-derived common-mode signals so that a clip can be
excluded when several signals degrade together rather than when a single model
merely disagrees.

Nothing here re-runs the reliability model. Inputs are the out-of-fold
predictions from :mod:`gait_analysis.reliability` plus per-model pose
observations. Common-mode quartile thresholds are fitted inside each
leave-one-subject-out training fold, so a test participant never contributes to
its own thresholds.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .errors import StageError
from .events import clip_key as make_clip_key
from .pose import PoseSequence
from .reliability import ReliabilityPrediction

COMMON_MODE_JOINTS = ("LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle")
JITTER_JOINTS = ("LHip", "RHip", "LAnkle", "RAnkle")
POSE_COMMON_MODE_SIGNALS = ("occlusion", "jitter", "bone_length_cv")
COMMON_MODE_SIGNALS = ("sharpness", *POSE_COMMON_MODE_SIGNALS)
COMMON_MODE_MIN_ESS_FLAG = "ess_below_minimum"
COMMON_MODE_RISK_FLAG = "common_mode_risk"
COMMON_MODE_SIGNAL_UNAVAILABLE_FLAG = "common_mode_signal_unavailable"
SHARPNESS_UNAVAILABLE_FLAG = "sharpness_unavailable"


def _require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")


def _require_non_negative_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")


@dataclass(frozen=True)
class FusionConfig:
    """Fixed fusion and selection parameters.

    ``epsilon`` is in squared cadence units and keeps a near-perfect model from
    taking all the weight. ``min_ess`` is the pre-registered abstain threshold.
    ``selection_coverage`` is the share of *all* clips targeted at the selective
    operating point, before clips are removed for low ESS or common-mode risk.
    """

    epsilon: float = 1.0
    min_ess: float = 2.0
    common_mode_min_signals: int = 2
    low_confidence_threshold: float = 0.30
    selection_coverage: float = 0.8
    subject_min_retention: float = 0.5
    max_excluded_subject_fraction: float = 0.2
    min_training_clips_for_thresholds: int = 4
    min_bone_frames: int = 10

    def __post_init__(self) -> None:
        _require_positive_finite("epsilon", self.epsilon)
        _require_positive_finite("min_ess", self.min_ess)
        if not 1 <= self.common_mode_min_signals <= len(COMMON_MODE_SIGNALS):
            raise ValueError(
                "common_mode_min_signals must be within the number of common-mode signals"
            )
        if not 0.0 <= self.low_confidence_threshold <= 1.0:
            raise ValueError("low_confidence_threshold must be within [0, 1]")
        if not 0.0 < self.selection_coverage <= 1.0:
            raise ValueError("selection_coverage must be within (0, 1]")
        if not 0.0 <= self.subject_min_retention <= 1.0:
            raise ValueError("subject_min_retention must be within [0, 1]")
        if not 0.0 <= self.max_excluded_subject_fraction <= 1.0:
            raise ValueError("max_excluded_subject_fraction must be within [0, 1]")
        if self.min_training_clips_for_thresholds < 2:
            raise ValueError("min_training_clips_for_thresholds must be at least 2")
        if self.min_bone_frames < 2:
            raise ValueError("min_bone_frames must be at least 2")


@dataclass(frozen=True)
class CommonModeSignals:
    """Clip-level signals that do not depend on cross-model agreement.

    ``sharpness_laplacian_variance`` is ``None`` when the clip has no video
    input. ``jitter_normalised_per_s2`` is a median absolute second derivative
    of the hip and ankle trajectories, divided by a pixel leg scale, so its
    unit is body-length per second squared. ``bone_length_cv_mean`` is the mean
    of the left and right within-side coefficients of variation of the
    hip-knee-ankle distance; averaging keeps anatomical left/right length
    differences out of the consistency signal.
    """

    sharpness_laplacian_variance: float | None
    occlusion_fraction: float
    jitter_normalised_per_s2: float
    bone_length_cv_mean: float

    def __post_init__(self) -> None:
        if self.sharpness_laplacian_variance is not None:
            _require_non_negative_finite(
                "sharpness_laplacian_variance", self.sharpness_laplacian_variance
            )
        if not 0.0 <= self.occlusion_fraction <= 1.0:
            raise ValueError("occlusion_fraction must be within [0, 1]")
        _require_non_negative_finite("jitter_normalised_per_s2", self.jitter_normalised_per_s2)
        _require_non_negative_finite("bone_length_cv_mean", self.bone_length_cv_mean)


@dataclass(frozen=True)
class CommonModeObservation:
    """One pose model's common-mode signals for one released clip."""

    clip_id: str
    clip_key: str
    model: str
    signals: CommonModeSignals


@dataclass(frozen=True)
class SignalThreshold:
    """Frozen standardisation and quartile threshold for one signal.

    Values are standardised with the training-fold mean and SD before the
    quartile comparison. Storing the centre and scale keeps the threshold
    reproducible on held-out or external clips.
    """

    center: float
    scale: float
    threshold: float
    high_is_bad: bool

    def __post_init__(self) -> None:
        if not math.isfinite(self.center) or not math.isfinite(self.threshold):
            raise ValueError("signal threshold parameters must be finite")
        _require_positive_finite("signal threshold scale", self.scale)

    def is_worst(self, value: float) -> bool:
        if not math.isfinite(value):
            raise ValueError("signal value must be finite")
        standardised = (value - self.center) / self.scale
        if self.high_is_bad:
            return standardised >= self.threshold
        return standardised <= self.threshold


@dataclass(frozen=True)
class CommonModeThresholds:
    """Training-fold thresholds used to flag one participant's clips.

    A ``None`` threshold means the training fold had no usable variation for
    that signal, so the signal is not used for this participant. The realised
    set is recorded in ``available_signals`` instead of silently flagging every
    held-out clip against a zero-width quartile.
    """

    sharpness: SignalThreshold | None
    occlusion: SignalThreshold | None
    jitter: SignalThreshold | None
    bone_length_cv: SignalThreshold | None
    n_training_clips: int

    def __post_init__(self) -> None:
        if self.n_training_clips < 2:
            raise ValueError("n_training_clips must be at least 2")

    @property
    def available_signals(self) -> tuple[str, ...]:
        available: list[str] = []
        if self.sharpness is not None:
            available.append("sharpness")
        if self.occlusion is not None:
            available.append("occlusion")
        if self.jitter is not None:
            available.append("jitter")
        if self.bone_length_cv is not None:
            available.append("bone_length_cv")
        return tuple(available)

    @property
    def pose_signal_unavailable(self) -> bool:
        return any(
            threshold is None for threshold in (self.occlusion, self.jitter, self.bone_length_cv)
        )


@dataclass(frozen=True)
class ClipFusion:
    """Fused cadence and evidence diagnostics for one unique clip.

    ``predicted_error_steps_min`` is the weight-averaged ``sigma_hat`` of the
    contributing models. It orders clips at the selective operating point; it
    is a reliability rank, not a calibrated error for the fused cadence.
    """

    clip_key: str
    participant_id: str
    models: tuple[str, ...]
    cadence_steps_min: tuple[float, ...]
    sigma_hat_steps_min: tuple[float, ...]
    weights: tuple[float, ...]
    fused_cadence_steps_min: float
    predicted_error_steps_min: float
    ess: float
    flags: tuple[str, ...]
    common_mode: CommonModeSignals
    common_mode_worst_signals: tuple[str, ...]
    common_mode_available_signals: tuple[str, ...]
    common_mode_min_signals: int

    def __post_init__(self) -> None:
        lengths = {
            len(self.models),
            len(self.cadence_steps_min),
            len(self.sigma_hat_steps_min),
            len(self.weights),
        }
        if len(lengths) != 1 or not self.models:
            raise ValueError("fusion model, cadence, sigma, and weight lengths must agree")
        if len(set(self.models)) != len(self.models):
            raise ValueError("fusion models must be unique")
        if not math.isclose(sum(self.weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("fusion weights must sum to 1")
        if not all(math.isfinite(value) for value in self.cadence_steps_min):
            raise ValueError("fusion cadences must be finite")
        if not all(math.isfinite(value) and value >= 0.0 for value in self.sigma_hat_steps_min):
            raise ValueError("fusion sigma estimates must be finite and non-negative")
        if not all(math.isfinite(value) and value >= 0.0 for value in self.weights):
            raise ValueError("fusion weights must be finite and non-negative")
        if not math.isfinite(self.fused_cadence_steps_min):
            raise ValueError("fused cadence must be finite")
        if (
            not min(self.cadence_steps_min)
            <= self.fused_cadence_steps_min
            <= max(self.cadence_steps_min)
        ):
            raise ValueError("fused cadence must lie within the model cadences")
        if (
            not math.isfinite(self.predicted_error_steps_min)
            or self.predicted_error_steps_min < 0.0
        ):
            raise ValueError("predicted error must be finite and non-negative")
        if not math.isfinite(self.ess) or self.ess < 1.0 - 1e-9:
            raise ValueError("effective sample size must be at least 1")
        if set(self.common_mode_worst_signals) - set(COMMON_MODE_SIGNALS):
            raise ValueError("unknown common-mode signal name")
        if set(self.common_mode_available_signals) - set(COMMON_MODE_SIGNALS):
            raise ValueError("unknown available common-mode signal name")
        if len(set(self.common_mode_available_signals)) != len(self.common_mode_available_signals):
            raise ValueError("available common-mode signals must be unique")
        if set(self.common_mode_worst_signals) - set(self.common_mode_available_signals):
            raise ValueError("worst common-mode signals must be available for the clip")
        if not 1 <= self.common_mode_min_signals <= len(COMMON_MODE_SIGNALS):
            raise ValueError("common_mode_min_signals is outside the signal set")
        if self.common_mode_risk != (
            len(self.common_mode_worst_signals) >= self.common_mode_min_signals
        ):
            raise ValueError("common_mode_risk flag disagrees with the worst-signal count")
        sharpness_available = (
            self.common_mode.sharpness_laplacian_variance is not None
            and "sharpness" in self.common_mode_available_signals
        )
        if (SHARPNESS_UNAVAILABLE_FLAG in self.flags) == sharpness_available:
            raise ValueError("sharpness_unavailable flag disagrees with sharpness availability")
        pose_signal_unavailable = any(
            signal not in self.common_mode_available_signals for signal in POSE_COMMON_MODE_SIGNALS
        )
        if (COMMON_MODE_SIGNAL_UNAVAILABLE_FLAG in self.flags) != pose_signal_unavailable:
            raise ValueError(
                "common_mode_signal_unavailable flag disagrees with pose-signal availability"
            )

    @property
    def ess_below_minimum(self) -> bool:
        return COMMON_MODE_MIN_ESS_FLAG in self.flags

    @property
    def common_mode_risk(self) -> bool:
        return COMMON_MODE_RISK_FLAG in self.flags

    @property
    def excluded_at_80_percent(self) -> bool:
        """Whether the selective operating point removes this clip."""

        return self.ess_below_minimum or self.common_mode_risk


@dataclass(frozen=True)
class SubjectRetention:
    participant_id: str
    n_clips: int
    n_retained: int
    retained_fraction: float
    excluded: bool

    def __post_init__(self) -> None:
        if not self.participant_id:
            raise ValueError("participant_id must not be empty")
        if self.n_clips < 1:
            raise ValueError("n_clips must be positive")
        if not 0 <= self.n_retained <= self.n_clips:
            raise ValueError("n_retained must be within [0, n_clips]")
        if not math.isclose(
            self.retained_fraction,
            self.n_retained / self.n_clips,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("retained_fraction does not match n_retained / n_clips")


@dataclass(frozen=True)
class CoverageSelection:
    """One shared retained set for every method at the selective operating point."""

    coverage: float
    target_retained: int
    actual_coverage: float
    coverage_shortfall: bool
    primary_coverage: float
    n_clips: int
    n_eligible: int
    retained_clip_keys: tuple[str, ...]
    primary_clip_keys: tuple[str, ...]
    ess_excluded_clip_keys: tuple[str, ...]
    common_mode_excluded_clip_keys: tuple[str, ...]
    subject_retention: tuple[SubjectRetention, ...]
    excluded_subjects: tuple[str, ...]
    subject_exclusion_fraction: float
    unstable: bool
    primary_presentation: Literal["subject_mae", "coverage_error_curve"]

    def __post_init__(self) -> None:
        if self.n_clips < 1:
            raise ValueError("n_clips must be positive")
        if not 0 <= self.target_retained <= self.n_clips:
            raise ValueError("target_retained must be within [0, n_clips]")
        if not 0 <= self.n_eligible <= self.n_clips:
            raise ValueError("n_eligible must be within [0, n_clips]")
        if len(set(self.retained_clip_keys)) != len(self.retained_clip_keys):
            raise ValueError("retained clip keys must be unique")
        if len(self.retained_clip_keys) > self.target_retained:
            raise ValueError("retained set must not exceed the target")
        if len(set(self.primary_clip_keys)) != len(self.primary_clip_keys):
            raise ValueError("primary clip keys must be unique")
        if not set(self.primary_clip_keys) <= set(self.retained_clip_keys):
            raise ValueError("primary clip keys must be a subset of retained clip keys")
        if not 0 <= self.subject_exclusion_fraction <= 1.0:
            raise ValueError("subject_exclusion_fraction must be within [0, 1]")
        if len(set(self.excluded_subjects)) != len(self.excluded_subjects):
            raise ValueError("excluded subjects must be unique")
        retention_subjects = [row.participant_id for row in self.subject_retention]
        if len(set(retention_subjects)) != len(retention_subjects):
            raise ValueError("subject retention rows must be unique")
        retention_excluded = {row.participant_id for row in self.subject_retention if row.excluded}
        if retention_excluded != set(self.excluded_subjects):
            raise ValueError("excluded subjects disagree with the retention rows")
        if retention_subjects and not math.isclose(
            self.subject_exclusion_fraction,
            len(self.excluded_subjects) / len(retention_subjects),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("subject_exclusion_fraction disagrees with the retention rows")
        if not math.isclose(
            self.actual_coverage,
            len(self.retained_clip_keys) / self.n_clips,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("actual_coverage does not match the retained set")
        if not math.isclose(
            self.primary_coverage,
            len(self.primary_clip_keys) / self.n_clips,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("primary_coverage does not match the primary set")
        if self.coverage_shortfall != (len(self.retained_clip_keys) < self.target_retained):
            raise ValueError("coverage_shortfall disagrees with the retained set")
        if self.coverage_shortfall and not self.unstable:
            raise ValueError("a coverage shortfall must mark the selection unstable")


@dataclass(frozen=True)
class ParticipantThresholds:
    participant_id: str
    thresholds: CommonModeThresholds


@dataclass(frozen=True)
class FusionResult:
    clips: tuple[ClipFusion, ...]
    thresholds: tuple[ParticipantThresholds, ...]
    coverage: CoverageSelection
    config: FusionConfig

    @property
    def n_clips(self) -> int:
        return len(self.clips)

    @property
    def n_participants(self) -> int:
        return len({clip.participant_id for clip in self.clips})


def fusion_weights(sigmas: Sequence[float], epsilon: float = 1.0) -> np.ndarray:
    """Normalised inverse-variance weights ``1 / (sigma^2 + epsilon)``."""

    _require_positive_finite("epsilon", epsilon)
    values = _as_finite_vector("sigma_hat", sigmas)
    if np.any(values < 0.0):
        raise StageError("fusion", "sigma_hat must be non-negative")
    raw = 1.0 / (values**2 + epsilon)
    return raw / raw.sum()


def weighted_median(values: Sequence[float], weights: Sequence[float]) -> float:
    """First value whose cumulative normalised weight reaches one half."""

    cadences = _as_finite_vector("cadence", values)
    weight_values = _as_finite_vector("weight", weights)
    if cadences.size != weight_values.size:
        raise StageError("fusion", "cadence and weight lengths differ")
    if np.any(weight_values < 0.0):
        raise StageError("fusion", "weights must be non-negative")
    total = float(weight_values.sum())
    if total <= 0.0:
        raise StageError("fusion", "weights must have a positive sum")
    order = np.argsort(cadences, kind="stable")
    cumulative = np.cumsum(weight_values[order])
    target = 0.5 * total
    index = int(np.argmax(cumulative >= target - 1e-12 * max(total, 1.0)))
    return float(cadences[order][index])


def effective_sample_size(weights: Sequence[float]) -> float:
    """Kish effective sample size ``(sum w)^2 / sum w^2``."""

    values = _as_finite_vector("weight", weights)
    if np.any(values < 0.0):
        raise StageError("fusion", "weights must be non-negative")
    squared_sum = float(np.square(values).sum())
    if squared_sum <= 0.0:
        raise StageError("fusion", "weights must have a positive sum")
    return float(values.sum() ** 2 / squared_sum)


def pose_common_mode_signals(
    sequence: PoseSequence,
    config: FusionConfig = FusionConfig(),
) -> CommonModeSignals:
    """Compute the three pose-derived common-mode signals for one model file.

    Sharpness is ``None`` because a pose CSV has no pixels. The caller must
    record ``sharpness_unavailable`` instead of pretending that the pose-only
    rule is the four-signal rule. External adapters that do have video-level
    sharpness can replace this field after the pose signals are computed.
    """

    return CommonModeSignals(
        sharpness_laplacian_variance=None,
        occlusion_fraction=_occlusion_fraction(sequence, config),
        jitter_normalised_per_s2=_jitter_normalised_per_s2(sequence),
        bone_length_cv_mean=_bone_length_cv_mean(sequence, config),
    )


def pose_common_mode_observation(
    sequence: PoseSequence,
    config: FusionConfig = FusionConfig(),
) -> CommonModeObservation:
    """Compute the three pose-derived common-mode signals for one model file."""

    return CommonModeObservation(
        clip_id=sequence.source_path.name,
        clip_key=make_clip_key(
            sequence.participant_id,
            sequence.camera_position,
            sequence.walking_direction,
            sequence.trial_index,
        ),
        model=sequence.model,
        signals=pose_common_mode_signals(sequence, config),
    )


def aggregate_common_mode(
    observations: Sequence[CommonModeObservation],
) -> CommonModeSignals:
    """Aggregate per-model signals to the clip with a median across models.

    A single failing tracker should not trigger a common-mode flag when the
    other trackers agree. The median keeps one bad model from dominating while
    still rising when most models degrade together. Sharpness is video-level,
    so it must be either present for every model or absent for every model.
    """

    rows = list(observations)
    if not rows:
        raise StageError("fusion", "cannot aggregate an empty common-mode observation set")
    clip_keys = {row.clip_key for row in rows}
    if len(clip_keys) != 1:
        raise StageError("fusion", "common-mode observations mix clip keys")
    models = [row.model for row in rows]
    if len(set(models)) != len(models):
        raise StageError("fusion", "duplicate common-mode model within one clip")

    sharpness_values = [row.signals.sharpness_laplacian_variance for row in rows]
    if all(value is None for value in sharpness_values):
        sharpness = None
    elif any(value is None for value in sharpness_values):
        raise StageError("fusion", "sharpness availability is mixed within one clip")
    else:
        sharpness = float(np.median(np.asarray(sharpness_values, dtype=float)))

    return CommonModeSignals(
        sharpness_laplacian_variance=sharpness,
        occlusion_fraction=float(np.median([row.signals.occlusion_fraction for row in rows])),
        jitter_normalised_per_s2=float(
            np.median([row.signals.jitter_normalised_per_s2 for row in rows])
        ),
        bone_length_cv_mean=float(np.median([row.signals.bone_length_cv_mean for row in rows])),
    )


def fit_common_mode_thresholds(
    signals: Sequence[CommonModeSignals],
    config: FusionConfig = FusionConfig(),
) -> CommonModeThresholds:
    """Fit standardisation and worst-quartile thresholds on a training fold."""

    rows = list(signals)
    if len(rows) < config.min_training_clips_for_thresholds:
        raise StageError(
            "fusion",
            "common-mode thresholds need at least "
            f"{config.min_training_clips_for_thresholds} training clips",
        )

    sharpness_values = [row.sharpness_laplacian_variance for row in rows]
    if all(value is None for value in sharpness_values):
        sharpness = None
    elif any(value is None for value in sharpness_values):
        raise StageError("fusion", "sharpness availability is mixed within the training fold")
    else:
        sharpness = _fit_signal_threshold(
            np.asarray(sharpness_values, dtype=float), high_is_bad=False, quartile=0.25
        )

    thresholds = CommonModeThresholds(
        sharpness=sharpness,
        occlusion=_fit_signal_threshold(
            np.asarray([row.occlusion_fraction for row in rows]), high_is_bad=True, quartile=0.75
        ),
        jitter=_fit_signal_threshold(
            np.asarray([row.jitter_normalised_per_s2 for row in rows]),
            high_is_bad=True,
            quartile=0.75,
        ),
        bone_length_cv=_fit_signal_threshold(
            np.asarray([row.bone_length_cv_mean for row in rows]),
            high_is_bad=True,
            quartile=0.75,
        ),
        n_training_clips=len(rows),
    )
    if len(thresholds.available_signals) < config.common_mode_min_signals:
        raise StageError(
            "fusion",
            "training fold has only "
            f"{len(thresholds.available_signals)} usable common-mode signals; "
            f"{config.common_mode_min_signals} are required",
        )
    return thresholds


def common_mode_worst_signals(
    signals: CommonModeSignals,
    thresholds: CommonModeThresholds,
) -> tuple[str, ...]:
    """Names of signals in the worst quartile, in a fixed order."""

    worst: list[str] = []
    if (
        thresholds.sharpness is not None
        and signals.sharpness_laplacian_variance is not None
        and thresholds.sharpness.is_worst(signals.sharpness_laplacian_variance)
    ):
        worst.append("sharpness")
    if thresholds.occlusion is not None and thresholds.occlusion.is_worst(
        signals.occlusion_fraction
    ):
        worst.append("occlusion")
    if thresholds.jitter is not None and thresholds.jitter.is_worst(
        signals.jitter_normalised_per_s2
    ):
        worst.append("jitter")
    if thresholds.bone_length_cv is not None and thresholds.bone_length_cv.is_worst(
        signals.bone_length_cv_mean
    ):
        worst.append("bone_length_cv")
    return tuple(worst)


def fuse_clip(
    predictions: Sequence[ReliabilityPrediction],
    observations: Sequence[CommonModeObservation],
    thresholds: CommonModeThresholds,
    config: FusionConfig = FusionConfig(),
) -> ClipFusion:
    """Fuse one clip from its per-model predictions and pose observations."""

    ordered = _ordered_predictions(predictions)
    model_names = tuple(row.model for row in ordered)

    observation_rows = list(observations)
    by_model = {row.model: row for row in observation_rows}
    if len(by_model) != len(observation_rows):
        raise StageError("fusion", "duplicate common-mode model within one clip")
    if set(by_model) != set(model_names):
        raise StageError(
            "fusion",
            f"common-mode models {sorted(by_model)} do not match fusion models "
            f"{sorted(model_names)}",
        )
    for prediction in ordered:
        observation = by_model[prediction.model]
        if observation.clip_id != prediction.clip_id:
            raise StageError(
                "fusion",
                f"common-mode clip_id {observation.clip_id} does not match "
                f"prediction clip_id {prediction.clip_id}",
            )
        if observation.clip_key != prediction.clip_key:
            raise StageError("fusion", "common-mode clip_key does not match prediction")

    return _fuse_ordered(
        ordered,
        aggregate_common_mode(observation_rows),
        thresholds,
        config,
    )


def fuse_clip_from_signals(
    predictions: Sequence[ReliabilityPrediction],
    common_mode: CommonModeSignals,
    thresholds: CommonModeThresholds,
    config: FusionConfig = FusionConfig(),
) -> ClipFusion:
    """Fuse one clip when only the aggregated common-mode signals are available.

    Transport artefacts store one aggregated signal row per clip, not the
    per-model pose trajectories. This entry point keeps the same weighting,
    ESS, and flag rules as :func:`fuse_clip` without requiring the original
    observations.
    """

    if not isinstance(common_mode, CommonModeSignals):
        raise StageError("fusion", "common_mode must be a CommonModeSignals value")
    return _fuse_ordered(_ordered_predictions(predictions), common_mode, thresholds, config)


def _ordered_predictions(
    predictions: Sequence[ReliabilityPrediction],
) -> list[ReliabilityPrediction]:
    rows = list(predictions)
    if not rows:
        raise StageError("fusion", "cannot fuse a clip without predictions")
    clip_keys = {row.clip_key for row in rows}
    if len(clip_keys) != 1:
        raise StageError("fusion", "predictions mix clip keys")
    participants = {row.participant_id for row in rows}
    if len(participants) != 1:
        raise StageError("fusion", "predictions mix participants")
    if len({row.model for row in rows}) != len(rows):
        raise StageError("fusion", "duplicate model prediction within one clip")
    return sorted(rows, key=lambda row: row.model)


def _fuse_ordered(
    ordered: Sequence[ReliabilityPrediction],
    common_mode: CommonModeSignals,
    thresholds: CommonModeThresholds,
    config: FusionConfig,
) -> ClipFusion:
    model_names = tuple(row.model for row in ordered)
    cadences = np.asarray([row.cadence_steps_min for row in ordered], dtype=float)
    sigmas = np.asarray([row.sigma_hat_steps_min for row in ordered], dtype=float)
    weights = fusion_weights(sigmas, config.epsilon)
    ess = effective_sample_size(weights)
    fused = weighted_median(cadences, weights)

    worst = common_mode_worst_signals(common_mode, thresholds)
    available = list(thresholds.available_signals)
    if common_mode.sharpness_laplacian_variance is None and "sharpness" in available:
        available.remove("sharpness")
    available_signals = tuple(signal for signal in COMMON_MODE_SIGNALS if signal in set(available))

    flags: set[str] = set()
    for row in ordered:
        flags.update(row.flags)
    if ess < config.min_ess:
        flags.add(COMMON_MODE_MIN_ESS_FLAG)
    if len(worst) >= config.common_mode_min_signals:
        flags.add(COMMON_MODE_RISK_FLAG)
    if common_mode.sharpness_laplacian_variance is None or thresholds.sharpness is None:
        flags.add(SHARPNESS_UNAVAILABLE_FLAG)
    if thresholds.pose_signal_unavailable:
        flags.add(COMMON_MODE_SIGNAL_UNAVAILABLE_FLAG)

    return ClipFusion(
        clip_key=ordered[0].clip_key,
        participant_id=ordered[0].participant_id,
        models=model_names,
        cadence_steps_min=tuple(float(value) for value in cadences),
        sigma_hat_steps_min=tuple(float(value) for value in sigmas),
        weights=tuple(float(value) for value in weights),
        fused_cadence_steps_min=fused,
        predicted_error_steps_min=float(np.dot(weights, sigmas)),
        ess=ess,
        flags=tuple(sorted(flags)),
        common_mode=common_mode,
        common_mode_worst_signals=worst,
        common_mode_available_signals=available_signals,
        common_mode_min_signals=config.common_mode_min_signals,
    )


def evaluate_fusion(
    predictions: Sequence[ReliabilityPrediction],
    observations: Sequence[CommonModeObservation],
    config: FusionConfig = FusionConfig(),
) -> FusionResult:
    """Run LOSO threshold fitting, per-clip fusion, and coverage selection."""

    grouped = _group_predictions(predictions)
    observations_by_clip = _group_observations(observations)
    if set(grouped) != set(observations_by_clip):
        missing = sorted(set(grouped) - set(observations_by_clip))
        extra = sorted(set(observations_by_clip) - set(grouped))
        raise StageError(
            "fusion",
            f"common-mode observation set does not match predictions; "
            f"missing={missing}, extra={extra}",
        )

    aggregated = {key: aggregate_common_mode(observations_by_clip[key]) for key in sorted(grouped)}
    participants = sorted({rows[0].participant_id for rows in grouped.values()})
    if len(participants) < 2:
        raise StageError("fusion", "leave-one-subject-out fusion needs at least two participants")

    thresholds: dict[str, CommonModeThresholds] = {}
    for participant_id in participants:
        training_signals = [
            aggregated[key]
            for key in sorted(aggregated)
            if grouped[key][0].participant_id != participant_id
        ]
        thresholds[participant_id] = fit_common_mode_thresholds(training_signals, config)

    clips = tuple(
        fuse_clip(
            grouped[key],
            observations_by_clip[key],
            thresholds[grouped[key][0].participant_id],
            config,
        )
        for key in sorted(grouped)
    )
    coverage = select_coverage(clips, config)
    return FusionResult(
        clips=clips,
        thresholds=tuple(
            ParticipantThresholds(participant_id, thresholds[participant_id])
            for participant_id in participants
        ),
        coverage=coverage,
        config=config,
    )


def select_coverage(
    clips: Sequence[ClipFusion],
    config: FusionConfig = FusionConfig(),
) -> CoverageSelection:
    """Build the shared retained set and the subject-retention diagnostics.

    The target is ``floor(coverage * n_clips)``. Clips with low ESS or a
    common-mode risk are not eligible, so the retained set can be smaller than
    the target when the gates remove more than the allowed share;
    ``coverage_shortfall`` records that the selective operating point was not
    reached, and ``actual_coverage`` records the realised share. The same set is
    returned once and must be applied to every method's cadence estimates.

    ``primary_clip_keys`` removes every clip that belongs to a subject retained
    below ``subject_min_retention``. Those subjects are excluded from the main
    statistics, so their clips must not keep counting towards the shared set.
    ``primary_coverage`` is the remaining share of all clips.
    """

    rows = list(clips)
    if not rows:
        raise StageError("fusion", "cannot select coverage from an empty clip set")
    keys = [row.clip_key for row in rows]
    if len(set(keys)) != len(keys):
        raise StageError("fusion", "duplicate clip key in coverage selection")

    target = max(1, int(math.floor(len(rows) * config.selection_coverage + 1e-9)))
    eligible = [row for row in rows if not row.excluded_at_80_percent]
    ess_excluded = sorted(row.clip_key for row in rows if row.ess_below_minimum)
    common_mode_excluded = sorted(row.clip_key for row in rows if row.common_mode_risk)
    ranked = sorted(
        eligible,
        key=lambda row: (row.predicted_error_steps_min, row.clip_key),
    )
    retained = tuple(row.clip_key for row in ranked[:target])
    retained_set = set(retained)

    participants = sorted({row.participant_id for row in rows})
    retention: list[SubjectRetention] = []
    for participant_id in participants:
        participant_clips = [row for row in rows if row.participant_id == participant_id]
        n_retained = sum(row.clip_key in retained_set for row in participant_clips)
        fraction = n_retained / len(participant_clips)
        retention.append(
            SubjectRetention(
                participant_id=participant_id,
                n_clips=len(participant_clips),
                n_retained=n_retained,
                retained_fraction=fraction,
                excluded=fraction < config.subject_min_retention,
            )
        )
    excluded_subjects = tuple(row.participant_id for row in retention if row.excluded)
    excluded_subject_set = set(excluded_subjects)
    primary = tuple(
        key
        for key, row in zip(retained, ranked[:target], strict=True)
        if row.participant_id not in excluded_subject_set
    )
    exclusion_fraction = len(excluded_subjects) / len(participants)
    actual_coverage = len(retained) / len(rows)
    coverage_shortfall = len(retained) < target
    unstable = coverage_shortfall or exclusion_fraction > config.max_excluded_subject_fraction

    return CoverageSelection(
        coverage=config.selection_coverage,
        target_retained=target,
        actual_coverage=actual_coverage,
        coverage_shortfall=coverage_shortfall,
        primary_coverage=len(primary) / len(rows),
        n_clips=len(rows),
        n_eligible=len(eligible),
        retained_clip_keys=retained,
        primary_clip_keys=primary,
        ess_excluded_clip_keys=tuple(ess_excluded),
        common_mode_excluded_clip_keys=tuple(common_mode_excluded),
        subject_retention=tuple(retention),
        excluded_subjects=excluded_subjects,
        subject_exclusion_fraction=exclusion_fraction,
        unstable=unstable,
        primary_presentation="coverage_error_curve" if unstable else "subject_mae",
    )


def _group_predictions(
    predictions: Sequence[ReliabilityPrediction],
) -> dict[str, tuple[ReliabilityPrediction, ...]]:
    grouped: dict[str, list[ReliabilityPrediction]] = {}
    seen: set[tuple[str, str]] = set()
    for row in predictions:
        if not math.isfinite(row.cadence_steps_min):
            raise StageError("fusion", f"non-finite cadence for clip {row.clip_id}")
        if not math.isfinite(row.sigma_hat_steps_min) or row.sigma_hat_steps_min < 0.0:
            raise StageError("fusion", f"invalid sigma_hat for clip {row.clip_id}")
        identity = (row.clip_key, row.model)
        if identity in seen:
            raise StageError("fusion", f"duplicate prediction for {identity}")
        seen.add(identity)
        grouped.setdefault(row.clip_key, []).append(row)
    if not grouped:
        raise StageError("fusion", "no reliability predictions to fuse")
    result: dict[str, tuple[ReliabilityPrediction, ...]] = {}
    for key, rows in grouped.items():
        if len({row.participant_id for row in rows}) != 1:
            raise StageError("fusion", f"clip {key} mixes participants")
        result[key] = tuple(sorted(rows, key=lambda row: row.model))
    return result


def _group_observations(
    observations: Sequence[CommonModeObservation],
) -> dict[str, tuple[CommonModeObservation, ...]]:
    grouped: dict[str, list[CommonModeObservation]] = {}
    for row in observations:
        grouped.setdefault(row.clip_key, []).append(row)
    if not grouped:
        raise StageError("fusion", "no common-mode observations to fuse")
    return {key: tuple(rows) for key, rows in grouped.items()}


def _fit_signal_threshold(
    values: np.ndarray,
    *,
    high_is_bad: bool,
    quartile: float,
) -> SignalThreshold | None:
    """Fit one threshold, or return ``None`` when the fold has no variation.

    A zero-width quartile would classify every held-out value as worst because
    the comparison is inclusive. Treating such a signal as unavailable keeps a
    constant training signal from flagging every test clip.
    """

    data = np.asarray(values, dtype=float)
    if data.ndim != 1 or data.size < 2:
        raise StageError("fusion", "a signal threshold needs at least two values")
    if not np.isfinite(data).all():
        raise StageError("fusion", "a signal threshold input contains non-finite values")
    center = float(data.mean())
    scale = float(data.std())
    if not math.isfinite(scale) or scale <= 0.0:
        return None
    standardised = (data - center) / scale
    return SignalThreshold(
        center=center,
        scale=scale,
        threshold=float(np.quantile(standardised, quartile)),
        high_is_bad=high_is_bad,
    )


def _occlusion_fraction(sequence: PoseSequence, config: FusionConfig) -> float:
    occluded = np.zeros(sequence.n_frames, dtype=bool)
    for joint in COMMON_MODE_JOINTS:
        x, y = _joint_xy(sequence, joint)
        bad = ~np.isfinite(x) | ~np.isfinite(y)
        confidence = sequence.values.get(f"{joint}_conf")
        if confidence is not None:
            values = np.asarray(confidence, dtype=float)
            _require_column_length(sequence, f"{joint}_conf", values)
            bad |= ~np.isfinite(values) | (values < config.low_confidence_threshold)
        occluded |= bad
    return float(np.mean(occluded))


def _jitter_normalised_per_s2(sequence: PoseSequence) -> float:
    """Median absolute hip/ankle acceleration in body-length per second squared.

    The non-uniform second derivative is used, so a dropped frame does not
    create a false acceleration spike. The result is divided by the median
    hip-to-ankle pixel distance, which removes camera scale and body size from
    the comparison.
    """

    time_s = np.asarray(sequence.time_s, dtype=float)
    if time_s.shape != (sequence.n_frames,) or not np.isfinite(time_s).all():
        raise StageError("fusion", f"{sequence.source_path.name} has invalid timestamps")
    steps = np.diff(time_s)
    if np.any(steps <= 0.0):
        raise StageError("fusion", f"{sequence.source_path.name} timestamps are not increasing")
    if steps.size < 2:
        raise StageError("fusion", f"{sequence.source_path.name} is too short for jitter")
    h1 = steps[:-1]
    h2 = steps[1:]
    denominator = h1 * h2 * (h1 + h2)

    accelerations: list[np.ndarray] = []
    for joint in JITTER_JOINTS:
        for axis in ("x", "y"):
            values = _axis_series(sequence, f"{joint}_{axis}")
            finite_triples = (
                np.isfinite(values[:-2]) & np.isfinite(values[1:-1]) & np.isfinite(values[2:])
            )
            if finite_triples.any():
                second_difference = 2.0 * (
                    h2 * values[:-2] - (h1 + h2) * values[1:-1] + h1 * values[2:]
                )
                acceleration = second_difference[finite_triples] / denominator[finite_triples]
                accelerations.append(np.abs(acceleration))
    if not accelerations:
        raise StageError("fusion", f"{sequence.source_path.name} has no finite jitter triples")
    scale = _leg_scale(sequence)
    return float(np.median(np.concatenate(accelerations)) / scale)


def _bone_length_cv_mean(sequence: PoseSequence, config: FusionConfig) -> float:
    """Mean of the left and right within-side hip-knee-ankle length CVs.

    Each side's CV divides that side's standard deviation by its own mean, so
    a real anatomical left/right length difference does not count as
    inconsistency. A side with fewer than ``min_bone_frames`` finite lengths is
    skipped; when both sides are unusable the clip fails closed.
    """

    coefficients: list[float] = []
    for hip, knee, ankle in (
        ("LHip", "LKnee", "LAnkle"),
        ("RHip", "RKnee", "RAnkle"),
    ):
        hip_x, hip_y = _joint_xy(sequence, hip)
        knee_x, knee_y = _joint_xy(sequence, knee)
        ankle_x, ankle_y = _joint_xy(sequence, ankle)
        thigh = np.hypot(hip_x - knee_x, hip_y - knee_y)
        shank = np.hypot(knee_x - ankle_x, knee_y - ankle_y)
        length = thigh + shank
        finite = np.isfinite(length) & (length > 0.0)
        if int(finite.sum()) < config.min_bone_frames:
            continue
        values = length[finite]
        mean = float(values.mean())
        if not math.isfinite(mean) or mean <= 0.0:
            continue
        coefficients.append(float(values.std() / mean))
    if not coefficients:
        raise StageError("fusion", f"{sequence.source_path.name} has no usable bone-length series")
    return float(np.mean(coefficients))


def _leg_scale(sequence: PoseSequence) -> float:
    distances: list[np.ndarray] = []
    for hip, ankle in (("LHip", "LAnkle"), ("RHip", "RAnkle")):
        hip_x, hip_y = _joint_xy(sequence, hip)
        ankle_x, ankle_y = _joint_xy(sequence, ankle)
        distance = np.hypot(hip_x - ankle_x, hip_y - ankle_y)
        finite = np.isfinite(distance) & (distance > 0.0)
        if finite.any():
            distances.append(distance[finite])
    if not distances:
        raise StageError("fusion", f"{sequence.source_path.name} has no finite leg scale")
    return float(np.median(np.concatenate(distances)))


def _joint_xy(sequence: PoseSequence, joint: str) -> tuple[np.ndarray, np.ndarray]:
    x = _axis_series(sequence, f"{joint}_x")
    y = _axis_series(sequence, f"{joint}_y")
    return x, y


def _axis_series(sequence: PoseSequence, column: str) -> np.ndarray:
    values = sequence.values.get(column)
    if values is None:
        raise StageError("fusion", f"{sequence.source_path.name} lacks {column}")
    array = np.asarray(values, dtype=float)
    _require_column_length(sequence, column, array)
    return array


def _require_column_length(sequence: PoseSequence, column: str, values: np.ndarray) -> None:
    if values.shape != sequence.time_s.shape:
        raise StageError(
            "fusion", f"{sequence.source_path.name} column {column} does not match time"
        )


def _as_finite_vector(name: str, values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size == 0:
        raise StageError("fusion", f"{name} must be a non-empty one-dimensional sequence")
    if not np.isfinite(array).all():
        raise StageError("fusion", f"{name} contains non-finite values")
    return array
