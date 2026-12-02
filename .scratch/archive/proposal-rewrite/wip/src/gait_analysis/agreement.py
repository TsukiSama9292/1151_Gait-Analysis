"""Agreement-gated two-model fusion.

The pre-registered PoC fused three pose models with reliability weights and did
not beat the strongest single model. A simpler post-hoc rule is evaluated here:

* if the two strong models agree within ``threshold_steps_min``, average them;
* otherwise use the stronger base model.

The threshold is selected on training subjects only in a leave-one-subject-out
(LOSO) loop, so the held-out subject never contributes to threshold selection.
This module is deliberately small and pure: it takes cadence maps, not files.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Literal, Mapping, Sequence

import numpy as np

from .errors import StageError

Aggregation = Literal["mean", "median"]

DEFAULT_THRESHOLD_GRID: tuple[float, ...] = tuple(
    float(value) for value in np.arange(0.5, 10.5, 0.5)
) + (12.0, 15.0, 20.0)


@dataclass(frozen=True)
class AgreementGateConfig:
    """Frozen choices for the two-model agreement gate."""

    base_model: str = "Detectron"
    partner_model: str = "Alphapose"
    threshold_steps_min: float = 3.5
    aggregation: Aggregation = "mean"

    def __post_init__(self) -> None:
        if not self.base_model or not self.partner_model:
            raise ValueError("base_model and partner_model must be non-empty")
        if self.base_model == self.partner_model:
            raise ValueError("base_model and partner_model must differ")
        if not math.isfinite(self.threshold_steps_min) or self.threshold_steps_min <= 0.0:
            raise ValueError("threshold_steps_min must be a finite positive number")
        if self.aggregation not in ("mean", "median"):
            raise ValueError("aggregation must be 'mean' or 'median'")


@dataclass(frozen=True)
class AgreementFold:
    """One held-out subject's prediction and the threshold chosen for it."""

    participant_id: str
    selected_threshold_steps_min: float
    estimate_steps_min: float
    reference_steps_min: float
    abs_error_steps_min: float
    n_clips: int
    n_averaged_clips: int


@dataclass(frozen=True)
class AgreementLOSOReport:
    """Subject-level LOSO result of the agreement-gated policy."""

    folds: tuple[AgreementFold, ...]
    mae_steps_min: float
    rmse_steps_min: float
    pearson_r: float | None
    worst_subject_mae_steps_min: float
    n_subjects: int
    n_clips: int
    threshold_counts: Mapping[float, int]
    mean_averaged_fraction: float

    @property
    def selected_thresholds(self) -> tuple[float, ...]:
        return tuple(fold.selected_threshold_steps_min for fold in self.folds)


def gate_estimate(
    cadences: Mapping[str, float],
    config: AgreementGateConfig = AgreementGateConfig(),
) -> float:
    """Return the agreement-gated cadence for one clip.

    The base model is required. A missing partner falls back to the base model
    instead of inventing an agreement.
    """

    if config.base_model not in cadences:
        raise StageError("fusion", f"missing base model {config.base_model!r}")

    base = float(cadences[config.base_model])
    if not math.isfinite(base):
        raise StageError("fusion", f"non-finite base cadence for {config.base_model!r}")

    partner_value = cadences.get(config.partner_model)
    if partner_value is None:
        return base
    partner = float(partner_value)
    if not math.isfinite(partner):
        raise StageError("fusion", f"non-finite partner cadence for {config.partner_model!r}")

    if abs(base - partner) > config.threshold_steps_min:
        return base

    if config.aggregation == "median":
        return float(np.median([base, partner]))
    return float(np.mean([base, partner]))


def estimate_subjects(
    clips_by_subject: Mapping[str, Sequence[Mapping[str, float]]],
    config: AgreementGateConfig = AgreementGateConfig(),
) -> dict[str, float]:
    """Aggregate gated clip estimates to a subject-level median."""

    estimates: dict[str, float] = {}
    for participant, clips in clips_by_subject.items():
        values = [gate_estimate(clip, config) for clip in clips]
        if not values:
            continue
        estimates[participant] = float(np.median(values))
    return estimates


def select_threshold_loso(
    clips_by_subject: Mapping[str, Sequence[Mapping[str, float]]],
    reference: Mapping[str, float],
    *,
    grid: Sequence[float] = DEFAULT_THRESHOLD_GRID,
    config: AgreementGateConfig = AgreementGateConfig(),
) -> AgreementLOSOReport:
    """Select one threshold per held-out subject on the remaining subjects.

    The held-out subject is excluded from the threshold search. Ties are broken
    toward the smaller threshold, which is the more conservative rule: it
    averages only when the two models are very close.
    """

    subjects = sorted(participant for participant in reference if participant in clips_by_subject)
    if len(subjects) < 2:
        raise StageError("fusion", "agreement gate needs at least two subjects")
    thresholds = tuple(float(value) for value in grid)
    if not thresholds or any(not math.isfinite(value) or value <= 0.0 for value in thresholds):
        raise ValueError("grid must contain finite positive thresholds")

    folds: list[AgreementFold] = []
    for held_out in subjects:
        train = [participant for participant in subjects if participant != held_out]
        best_threshold = min(
            thresholds,
            key=lambda threshold: (
                _subject_mae(
                    estimate_subjects(
                        {participant: clips_by_subject[participant] for participant in train},
                        replace(config, threshold_steps_min=threshold),
                    ),
                    reference,
                    train,
                ),
                threshold,
            ),
        )
        held_config = replace(config, threshold_steps_min=best_threshold)
        held_values = [
            gate_estimate(clip, held_config) for clip in clips_by_subject[held_out]
        ]
        estimate = float(np.median(held_values))
        reference_value = float(reference[held_out])
        folds.append(
            AgreementFold(
                participant_id=held_out,
                selected_threshold_steps_min=best_threshold,
                estimate_steps_min=estimate,
                reference_steps_min=reference_value,
                abs_error_steps_min=abs(estimate - reference_value),
                n_clips=len(held_values),
                n_averaged_clips=_count_averaged(clips_by_subject[held_out], held_config),
            )
        )

    errors = np.asarray([fold.abs_error_steps_min for fold in folds], dtype=float)
    estimates = np.asarray([fold.estimate_steps_min for fold in folds], dtype=float)
    references = np.asarray([fold.reference_steps_min for fold in folds], dtype=float)
    return AgreementLOSOReport(
        folds=tuple(folds),
        mae_steps_min=float(np.mean(errors)),
        rmse_steps_min=float(np.sqrt(np.mean(errors**2))),
        pearson_r=_pearson(estimates, references),
        worst_subject_mae_steps_min=float(np.max(errors)),
        n_subjects=len(folds),
        n_clips=sum(fold.n_clips for fold in folds),
        threshold_counts=dict(Counter(fold.selected_threshold_steps_min for fold in folds)),
        mean_averaged_fraction=float(
            np.mean([fold.n_averaged_clips / fold.n_clips for fold in folds])
        ),
    )


def bootstrap_mae_ci(
    folds: Sequence[AgreementFold],
    *,
    samples: int = 10_000,
    seed: int = 20261202,
) -> tuple[float | None, float | None]:
    """Subject-level percentile bootstrap CI for the LOSO MAE."""

    if samples <= 0 or len(folds) < 2:
        return (None, None)
    errors = np.asarray([fold.abs_error_steps_min for fold in folds], dtype=float)
    rng = np.random.default_rng(seed)
    values = [
        float(np.mean(errors[rng.integers(0, errors.size, errors.size)]))
        for _ in range(samples)
    ]
    low, high = np.percentile(values, [2.5, 97.5])
    return (float(low), float(high))


def _subject_mae(
    estimates: Mapping[str, float],
    reference: Mapping[str, float],
    subjects: Sequence[str],
) -> float:
    values = [abs(estimates[participant] - reference[participant]) for participant in subjects]
    if not values:
        return math.inf
    return float(np.mean(values))


def _count_averaged(
    clips: Sequence[Mapping[str, float]],
    config: AgreementGateConfig,
) -> int:
    count = 0
    for clip in clips:
        if config.base_model not in clip or config.partner_model not in clip:
            continue
        if abs(float(clip[config.base_model]) - float(clip[config.partner_model])) <= (
            config.threshold_steps_min
        ):
            count += 1
    return count


def _pearson(predicted: np.ndarray, reference: np.ndarray) -> float | None:
    if predicted.size < 2:
        return None
    if float(np.std(predicted)) == 0.0 or float(np.std(reference)) == 0.0:
        return None
    value = float(np.corrcoef(predicted, reference)[0, 1])
    return value if math.isfinite(value) else None
