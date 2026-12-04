"""Clip-level reliability features, ridge error prediction, and calibration.

The analysis unit is one accepted clip from one pose model. Four observable
features predict the absolute cadence error against the participant-level
reference: cross-model deviation, mean ankle confidence, missing/low-confidence
frame rate, and ACF periodicity. Standardisation and missing-value imputation
are estimated on the training fold only, and leave-one-subject-out folds never
share a participant between train and test.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy.stats import spearmanr

from .errors import StageError, StageName
from .events import ClipCadence

FEATURE_FIELDS = (
    "cross_model_deviation_steps_min",
    "ankle_confidence_mean",
    "missing_rate",
    "acf_peak",
)
FEATURE_NAMES = FEATURE_FIELDS

FLAG_SINGLE_MODEL = "single_model"
FLAG_CONFIDENCE_UNAVAILABLE = "confidence_unavailable"
FLAG_ACF_UNAVAILABLE = "acf_unavailable"
FEATURE_FLAGS = (FLAG_SINGLE_MODEL, FLAG_CONFIDENCE_UNAVAILABLE, FLAG_ACF_UNAVAILABLE)


@dataclass(frozen=True)
class ReliabilityConfig:
    """Fixed ridge settings; no inner-loop tuning on eleven participants.

    ``ridge_alpha`` penalises standardised coefficients only; the intercept is
    the training-fold target mean and is not penalised. ``g4_min_spearman`` is
    the pre-registered calibration threshold ``rho >= 0.30`` and is recorded in
    the artefact rather than used to select features.
    """

    ridge_alpha: float = 1.0
    g4_min_spearman: float = 0.30

    def __post_init__(self) -> None:
        if not math.isfinite(self.ridge_alpha) or self.ridge_alpha <= 0.0:
            raise ValueError("ridge_alpha must be a finite positive number")
        if not 0.0 <= self.g4_min_spearman <= 1.0:
            raise ValueError("g4_min_spearman must be within [0, 1]")


@dataclass(frozen=True)
class ReliabilityFeatures:
    """One accepted clip-model observation and its four reliability features.

    A ``None`` feature is always paired with the matching flag; the flags travel
    with the prediction so imputation is visible instead of silently changing
    the input vector. ``ankle_confidence_mean`` requires confidence on both
    ankles: a one-sided mean is not comparable with a two-sided mean, so a side
    without confidence sets the feature to ``None`` and adds
    ``confidence_unavailable``. ``missing_rate`` still averages the observed
    per-side invalid fractions, and the flag marks that the rate may omit
    low-confidence frames on the side without confidence.
    """

    clip_id: str
    clip_key: str
    participant_id: str
    model: str
    cadence_steps_min: float
    cross_model_deviation_steps_min: float | None
    ankle_confidence_mean: float | None
    missing_rate: float
    acf_peak: float | None
    flags: tuple[str, ...]

    def as_feature_vector(self) -> tuple[float | None, ...]:
        return tuple(getattr(self, name) for name in FEATURE_FIELDS)


@dataclass(frozen=True)
class RidgeModel:
    """Ridge regression on standardised features with an unpenalised intercept."""

    coefficients: np.ndarray
    intercept: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray

    def predict(self, features: np.ndarray) -> np.ndarray:
        standardised = (np.asarray(features, dtype=float) - self.feature_mean) / self.feature_scale
        return standardised @ self.coefficients + self.intercept


@dataclass(frozen=True)
class LosoFold:
    """One leave-one-subject-out fold with integer row indices."""

    test_participant_id: str
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]


@dataclass(frozen=True)
class ReliabilityPrediction:
    clip_id: str
    clip_key: str
    participant_id: str
    model: str
    cadence_steps_min: float
    reference_cadence_steps_min: float
    abs_error_steps_min: float
    target_log_error: float
    sigma_hat_steps_min: float
    features: ReliabilityFeatures
    imputed_features: tuple[str, ...]
    flags: tuple[str, ...]


@dataclass(frozen=True)
class ReliabilityReport:
    run_id: str
    predictions: tuple[ReliabilityPrediction, ...]
    overall_spearman: float | None
    within_subject_spearman: float | None
    n_predictions: int
    n_participants: int
    n_clips: int
    flag_counts: Mapping[str, int]
    config: ReliabilityConfig

    @property
    def meets_g4(self) -> bool:
        return (
            self.overall_spearman is not None
            and self.overall_spearman >= self.config.g4_min_spearman
        )


def load_reliability_predictions(
    payload: Mapping[str, Any],
) -> tuple[ReliabilityPrediction, ...]:
    """Rebuild typed predictions from a reliability artefact payload."""

    rows = payload.get("predictions")
    if not isinstance(rows, (list, tuple)):
        raise StageError("reliability", "reliability artefact has no predictions list")
    predictions: list[ReliabilityPrediction] = []
    for row in rows:
        try:
            data = dict(row)
            feature_data = dict(data["features"])
            feature_data["flags"] = tuple(feature_data.get("flags", ()))
            data["features"] = ReliabilityFeatures(**feature_data)
            data["imputed_features"] = tuple(data.get("imputed_features", ()))
            data["flags"] = tuple(data.get("flags", ()))
            predictions.append(ReliabilityPrediction(**data))
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError("reliability", f"malformed reliability row: {exc}") from exc
    return tuple(predictions)


def build_features(clips: Sequence[ClipCadence]) -> list[ReliabilityFeatures]:
    """Extract reliability features from accepted clip results.

    Rejected clips carry no cadence and are not part of the error model. The
    cross-model deviation uses the median of the *other* models on the same
    recording; a recording seen by one model gets ``None`` and
    ``single_model`` rather than a fabricated deviation.
    """

    accepted = [
        clip for clip in clips if clip.status == "ok" and clip.cadence_steps_min is not None
    ]
    grouped: dict[str, list[ClipCadence]] = {}
    for clip in accepted:
        grouped.setdefault(clip.clip_key, []).append(clip)

    rows: list[ReliabilityFeatures] = []
    for clip in accepted:
        cadence_value = clip.cadence_steps_min
        if cadence_value is None:  # guarded by the filter above
            continue
        cadence = float(cadence_value)
        if not math.isfinite(cadence):
            raise StageError("reliability", f"non-finite cadence for clip {clip.clip_id}")
        others = [
            float(other.cadence_steps_min)
            for other in grouped[clip.clip_key]
            if other.model != clip.model and other.cadence_steps_min is not None
        ]
        deviation = abs(cadence - float(np.median(others))) if others else None

        confidences = [
            float(value)
            for value in (clip.features.left_conf_mean, clip.features.right_conf_mean)
            if value is not None and math.isfinite(float(value))
        ]
        confidence = float(np.mean(confidences)) if len(confidences) == 2 else None

        missing_rate = float(
            np.mean(
                [
                    clip.features.left_invalid_source_frac,
                    clip.features.right_invalid_source_frac,
                ]
            )
        )
        acf_peak = clip.acf_peak if math.isfinite(clip.acf_peak) else None

        flags: list[str] = []
        if deviation is None:
            flags.append(FLAG_SINGLE_MODEL)
        if confidence is None:
            flags.append(FLAG_CONFIDENCE_UNAVAILABLE)
        if acf_peak is None:
            flags.append(FLAG_ACF_UNAVAILABLE)

        rows.append(
            ReliabilityFeatures(
                clip_id=clip.clip_id,
                clip_key=clip.clip_key,
                participant_id=clip.participant_id,
                model=clip.model,
                cadence_steps_min=cadence,
                cross_model_deviation_steps_min=deviation,
                ankle_confidence_mean=confidence,
                missing_rate=missing_rate,
                acf_peak=acf_peak,
                flags=tuple(flags),
            )
        )
    return rows


def loso_folds(features: Sequence[ReliabilityFeatures]) -> list[LosoFold]:
    """One fold per participant; no participant appears in both sides."""

    participants = sorted({row.participant_id for row in features})
    if len(participants) < 2:
        raise StageError("reliability", "leave-one-subject-out needs at least two participants")
    folds: list[LosoFold] = []
    for participant_id in participants:
        train = tuple(
            index for index, row in enumerate(features) if row.participant_id != participant_id
        )
        test = tuple(
            index for index, row in enumerate(features) if row.participant_id == participant_id
        )
        if not test:
            raise StageError("reliability", f"no test rows for participant {participant_id}")
        folds.append(LosoFold(participant_id, train, test))
    return folds


def fit_ridge(features: np.ndarray, targets: np.ndarray, alpha: float) -> RidgeModel:
    """Closed-form ridge solution on training-standardised features."""

    x = np.asarray(features, dtype=float)
    y = np.asarray(targets, dtype=float)
    if x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]:
        raise StageError("reliability", "features must be 2-D and match the target length")
    if x.shape[0] == 0:
        raise StageError("reliability", "cannot fit ridge regression without training rows")
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise StageError("reliability", "alpha must be a finite positive number")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise StageError("reliability", "training matrix has missing or non-finite values")

    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    standardised = (x - mean) / scale
    intercept = float(y.mean())
    gram = standardised.T @ standardised + alpha * np.eye(standardised.shape[1])
    coefficients = np.linalg.solve(gram, standardised.T @ (y - intercept))
    return RidgeModel(
        coefficients=coefficients,
        intercept=intercept,
        feature_mean=mean,
        feature_scale=scale,
    )


def fit_predict(
    train_features: Sequence[ReliabilityFeatures],
    test_features: Sequence[ReliabilityFeatures],
    reference_cadence: Mapping[str, float],
    config: ReliabilityConfig,
) -> tuple[ReliabilityPrediction, ...]:
    """Fit one ridge model on training rows and predict held-out rows.

    The training rows must be participant-disjoint from the test rows. The
    caller also owns the camera split; this function only enforces the
    participant boundary so a target participant can never leak into the fit.
    """

    train_rows = list(train_features)
    test_rows = list(test_features)
    if not train_rows:
        raise StageError("reliability", "cannot fit a reliability model without training rows")
    if not test_rows:
        raise StageError("reliability", "cannot predict without held-out rows")
    train_participants = {row.participant_id for row in train_rows}
    overlap = train_participants & {row.participant_id for row in test_rows}
    if overlap:
        raise StageError(
            "reliability",
            "training and test rows share participants: " + ", ".join(sorted(overlap)),
        )

    medians = _training_medians(train_rows)
    x_train, _ = _design_matrix(train_rows, medians)
    y_train = np.asarray(
        [_target(row, reference_cadence) for row in train_rows],
        dtype=float,
    )
    model = fit_ridge(x_train, y_train, config.ridge_alpha)
    x_test, test_missing = _design_matrix(test_rows, medians)
    y_hat = model.predict(x_test)
    sigma = np.maximum(np.exp(y_hat) - 1.0, 0.0)
    return tuple(
        _prediction(row, float(sigma_value), missing_mask, reference_cadence)
        for row, sigma_value, missing_mask in zip(test_rows, sigma, test_missing, strict=True)
    )


def loso_predict(
    features: Sequence[ReliabilityFeatures],
    reference_cadence: Mapping[str, float],
    config: ReliabilityConfig,
) -> tuple[ReliabilityPrediction, ...]:
    """Predict ``sigma_hat`` for every row with leave-one-subject-out training."""

    rows = list(features)
    folds = loso_folds(rows)
    predictions: list[ReliabilityPrediction] = []
    for fold in folds:
        predictions.extend(
            fit_predict(
                [rows[index] for index in fold.train_indices],
                [rows[index] for index in fold.test_indices],
                reference_cadence,
                config,
            )
        )
    return tuple(sorted(predictions, key=lambda row: (row.participant_id, row.model, row.clip_id)))


def _prediction(
    row: ReliabilityFeatures,
    sigma: float,
    missing_mask: np.ndarray,
    reference_cadence: Mapping[str, float],
) -> ReliabilityPrediction:
    reference = _reference(row, reference_cadence)
    return ReliabilityPrediction(
        clip_id=row.clip_id,
        clip_key=row.clip_key,
        participant_id=row.participant_id,
        model=row.model,
        cadence_steps_min=row.cadence_steps_min,
        reference_cadence_steps_min=reference,
        abs_error_steps_min=abs(row.cadence_steps_min - reference),
        target_log_error=_target(row, reference_cadence),
        sigma_hat_steps_min=sigma,
        features=row,
        imputed_features=tuple(
            name for name, missing in zip(FEATURE_FIELDS, missing_mask, strict=True) if missing
        ),
        flags=row.flags,
    )


def evaluate(
    features: Sequence[ReliabilityFeatures],
    reference_cadence: Mapping[str, float],
    run_id: str,
    config: ReliabilityConfig,
) -> ReliabilityReport:
    """Run LOSO prediction and both calibration views on one feature table."""

    predictions = loso_predict(features, reference_cadence, config)
    sigma = np.asarray([row.sigma_hat_steps_min for row in predictions], dtype=float)
    errors = np.asarray([row.abs_error_steps_min for row in predictions], dtype=float)
    participants = np.asarray([row.participant_id for row in predictions], dtype=object)

    flag_counts = {flag: 0 for flag in FEATURE_FLAGS}
    for row in predictions:
        for flag in row.flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1

    return ReliabilityReport(
        run_id=run_id,
        predictions=predictions,
        overall_spearman=spearman(sigma, errors),
        within_subject_spearman=within_subject_spearman(sigma, errors, participants),
        n_predictions=len(predictions),
        n_participants=len({row.participant_id for row in predictions}),
        n_clips=len({row.clip_key for row in predictions}),
        flag_counts=flag_counts,
        config=config,
    )


def spearman(values: np.ndarray, targets: np.ndarray) -> float | None:
    """Spearman rho, or ``None`` when either side is constant or too short."""

    left = np.asarray(values, dtype=float)
    right = np.asarray(targets, dtype=float)
    if left.size != right.size:
        raise StageError("reliability", "Spearman inputs differ in length")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise StageError("reliability", "Spearman inputs contain non-finite values")
    if left.size < 2:
        return None
    if np.all(left == left[0]) or np.all(right == right[0]):
        return None
    statistic = spearmanr(left, right).statistic
    return float(statistic) if math.isfinite(float(statistic)) else None


def within_subject_spearman(
    values: np.ndarray,
    targets: np.ndarray,
    participants: np.ndarray,
    *,
    stage: StageName = "reliability",
) -> float | None:
    """Spearman rho after subtracting each participant's mean from both sides.

    Pooled calibration can be driven by between-participant differences in
    difficulty. Centering within participant asks whether the reliability
    ranking works for the same person's clips.
    """

    left = np.asarray(values, dtype=float)
    right = np.asarray(targets, dtype=float)
    groups = np.asarray(participants)
    if not (left.size == right.size == groups.size):
        raise StageError(stage, "within-subject inputs differ in length")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise StageError(stage, "within-subject inputs contain non-finite values")
    if left.size < 3:
        return None
    left_centred = np.empty_like(left)
    right_centred = np.empty_like(right)
    for participant_id in sorted(set(groups.tolist())):
        mask = groups == participant_id
        left_centred[mask] = left[mask] - left[mask].mean()
        right_centred[mask] = right[mask] - right[mask].mean()
    return spearman(left_centred, right_centred)


class BootstrapConfig(Protocol):
    """The bootstrap fields shared by calibration and agreement configs."""

    bootstrap_replicates: int
    bootstrap_seed: int
    bootstrap_confidence: float


@dataclass(frozen=True)
class ClusteredSpearman:
    """A Spearman estimate with a participant-clustered percentile interval."""

    estimate: float | None
    ci_low: float | None
    ci_high: float | None
    n_valid: int


def clustered_spearman_interval(
    values: np.ndarray,
    targets: np.ndarray,
    participants: np.ndarray,
    config: BootstrapConfig,
    *,
    within_subject: bool,
    stage: StageName = "reliability",
) -> ClusteredSpearman:
    """Bootstrap a Spearman estimate by resampling participants as clusters.

    Centring, when requested, uses each participant's full-sample mean before
    the cluster draws. That keeps the estimator identical to
    :func:`within_subject_spearman` and avoids recomputing group means from a
    duplicate-expanded bootstrap sample.

    A percentile interval needs at least two valid replicates; a single
    replicate would produce a zero-width interval that looks authoritative.
    """

    left = np.asarray(values, dtype=float)
    right = np.asarray(targets, dtype=float)
    groups = np.asarray(participants)
    if not (left.size == right.size == groups.size):
        raise StageError(stage, "clustered Spearman inputs differ in length")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise StageError(stage, "clustered Spearman inputs contain non-finite values")
    estimate = (
        within_subject_spearman(left, right, groups, stage=stage)
        if within_subject
        else spearman(left, right)
    )
    if estimate is None:
        return ClusteredSpearman(estimate=None, ci_low=None, ci_high=None, n_valid=0)

    if within_subject:
        left_centred = np.empty_like(left)
        right_centred = np.empty_like(right)
        for participant_id in sorted(set(groups.tolist())):
            mask = groups == participant_id
            left_centred[mask] = left[mask] - left[mask].mean()
            right_centred[mask] = right[mask] - right[mask].mean()
        sample_left, sample_right = left_centred, right_centred
    else:
        sample_left, sample_right = left, right

    group_index: dict[str, int] = {}
    for participant_id in groups.tolist():
        group_index.setdefault(participant_id, len(group_index))
    if len(group_index) < 2:
        return ClusteredSpearman(estimate=estimate, ci_low=None, ci_high=None, n_valid=0)
    rows_by_group: list[list[int]] = [[] for _ in group_index]
    for row_index, participant_id in enumerate(groups.tolist()):
        rows_by_group[group_index[participant_id]].append(row_index)

    rng = np.random.default_rng(config.bootstrap_seed)
    draws = rng.integers(0, len(group_index), size=(config.bootstrap_replicates, len(group_index)))
    samples: list[float] = []
    for draw in draws:
        selected = np.concatenate([np.asarray(rows_by_group[index], dtype=int) for index in draw])
        value = spearman(sample_left[selected], sample_right[selected])
        if value is not None:
            samples.append(value)
    if not samples:
        return ClusteredSpearman(estimate=estimate, ci_low=None, ci_high=None, n_valid=0)
    if len(samples) < 2:
        return ClusteredSpearman(estimate=estimate, ci_low=None, ci_high=None, n_valid=len(samples))
    sample_values = np.asarray(samples, dtype=float)
    tail = (1.0 - config.bootstrap_confidence) / 2.0
    return ClusteredSpearman(
        estimate=estimate,
        ci_low=float(np.quantile(sample_values, tail)),
        ci_high=float(np.quantile(sample_values, 1.0 - tail)),
        n_valid=int(sample_values.size),
    )


def _training_medians(rows: Sequence[ReliabilityFeatures]) -> np.ndarray:
    matrix = np.asarray(
        [
            [np.nan if value is None else float(value) for value in row.as_feature_vector()]
            for row in rows
        ],
        dtype=float,
    )
    medians = np.nanmedian(matrix, axis=0)
    if np.any(np.isnan(medians)):
        missing = [
            name for name, value in zip(FEATURE_NAMES, medians, strict=True) if np.isnan(value)
        ]
        raise StageError(
            "reliability",
            f"training fold has no observed value for: {', '.join(missing)}",
        )
    return medians


def _design_matrix(
    rows: Sequence[ReliabilityFeatures],
    medians: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(
        [
            [np.nan if value is None else float(value) for value in row.as_feature_vector()]
            for row in rows
        ],
        dtype=float,
    )
    missing = np.isnan(matrix)
    matrix[missing] = np.take(medians, np.where(missing)[1])
    return matrix, missing


def _reference(row: ReliabilityFeatures, reference_cadence: Mapping[str, float]) -> float:
    """Look up a clip-level reference first, then a participant-level one.

    TOAGA has one Xsens reference per participant, while external datasets can
    have a different reference for each clip (for example one speed condition
    per clip). A clip key is therefore the more specific identity and wins when
    both are present.
    """

    for key in (row.clip_key, row.participant_id):
        if key in reference_cadence:
            value = float(reference_cadence[key])
            if not math.isfinite(value):
                raise StageError(
                    "reliability",
                    f"non-finite reference cadence for {key}",
                )
            return value
    raise StageError(
        "reliability",
        f"no reference cadence for clip {row.clip_key} or participant {row.participant_id}",
    )


def _target(row: ReliabilityFeatures, reference_cadence: Mapping[str, float]) -> float:
    reference = _reference(row, reference_cadence)
    return math.log(abs(row.cadence_steps_min - reference) + 1.0)
