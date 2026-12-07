"""Fixed-weight exploration across the three pose models.

The exploratory question is narrow: can one fixed, non-negative weight vector
for AlphaPose, Detectron, and OpenPose improve the participant-level cadence
estimate? Weights live on the two-dimensional simplex, the primary search is a
5% grid (231 candidates), the reference search is a 1% grid (5,151), and a
genetic algorithm is an independent cross-check rather than a finer search.

Every fold selects weights on ten participants and evaluates the eleventh, so
the held-out participant never influences the selected weights. Grid and
genetic search share the same folds, the same aggregation, and the same metric:
the mean over participants of the absolute difference between the participant
median cadence and the frozen reference.

The weighted out-of-fold predictions also receive true jackknife+ intervals,
not CV+ intervals. Those intervals have a finite-sample guarantee of at least
``1 - 2 * alpha``, not ``1 - alpha``; the report must say so. This module never
upgrades the weight exploration into a primary claim.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .calibration import (
    BinomialInterval,
    ConformalCalibrationConfig,
    bootstrap_mean_interval,
    clopper_pearson,
)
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

COMPLETE_MODELS = MODEL_ORDER
FITNESS_DECIMALS = 12
WeightMethod = Literal["grid", "ga"]
ComparisonDecision = Literal[
    "exploratory_advantage",
    "budget_confounded",
    "no_clear_difference",
    "exploratory_signal",
    "negative_signal",
    "no_evidence",
]


@dataclass(frozen=True)
class ModelWeights:
    """One fixed weight vector on the three-model simplex."""

    alphapose: float
    detectron: float
    openpose: float

    def __post_init__(self) -> None:
        for name, value in (
            ("alphapose", self.alphapose),
            ("detectron", self.detectron),
            ("openpose", self.openpose),
        ):
            _require_non_negative_finite(name, value)
        if not math.isclose(
            self.alphapose + self.detectron + self.openpose,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError("model weights must sum to 1")

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.alphapose, self.detectron, self.openpose)

    def preference_key(self) -> tuple[float, float, float]:
        """Deterministic tie-break: Detectron, then AlphaPose, then OpenPose."""

        return (-self.detectron, -self.alphapose, self.openpose)


@dataclass(frozen=True)
class TripletClip:
    """One clip whose three model cadences are all available."""

    clip_key: str
    participant_id: str
    cadences_steps_min: tuple[float, float, float]
    reference_cadence_steps_min: float

    def __post_init__(self) -> None:
        if not self.clip_key or not self.participant_id:
            raise ValueError("clip and participant identifiers must not be empty")
        if len(self.cadences_steps_min) != len(COMPLETE_MODELS):
            raise ValueError("a triplet clip needs one cadence per complete model")
        for cadence in self.cadences_steps_min:
            _require_non_negative_finite("cadence_steps_min", cadence)
        _require_non_negative_finite(
            "reference_cadence_steps_min", self.reference_cadence_steps_min
        )


@dataclass(frozen=True)
class TripletSet:
    """Complete-case clips plus the size of the source clip universe."""

    clips: tuple[TripletClip, ...]
    participants: tuple[str, ...]
    n_unique_clips: int
    excluded_clip_keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.clips:
            raise ValueError("a triplet set needs at least one clip")
        if self.n_unique_clips < len(self.clips):
            raise ValueError("the source universe cannot be smaller than the triplet set")
        if len({clip.clip_key for clip in self.clips}) != len(self.clips):
            raise ValueError("triplet clip keys must be unique")
        observed = tuple(sorted({clip.participant_id for clip in self.clips}))
        if self.participants != observed:
            raise ValueError("participants must be the sorted participant ids in the clips")
        if len(set(self.excluded_clip_keys)) != len(self.excluded_clip_keys):
            raise ValueError("excluded clip keys must be unique")
        if len(self.excluded_clip_keys) != self.n_unique_clips - len(self.clips):
            raise ValueError("every source clip must be either included or excluded")
        if not set(self.excluded_clip_keys).isdisjoint({clip.clip_key for clip in self.clips}):
            raise ValueError("a clip cannot be both included and excluded")

    @property
    def n_clips(self) -> int:
        return len(self.clips)


@dataclass(frozen=True)
class WeightExplorationConfig:
    """Frozen weight-exploration settings.

    The grid steps, genetic parameters, comparison threshold, and seeds were
    fixed before the analysis. They are not tuning knobs.
    """

    expected_participants: int = 11
    expected_clips: int = 88
    expected_unique_clips: int = 100
    grid_step_percent: int = 5
    reference_grid_step_percent: int = 1
    ga_population: int = 40
    ga_generations: int = 50
    ga_tournament_size: int = 3
    ga_crossover_rate: float = 0.9
    ga_mutation_rate: float = 0.1
    ga_mutation_scale: float = 0.1
    ga_elitism: int = 2
    ga_seeds: tuple[int, ...] = (20261205, 20261206, 20261207, 20261208, 20261209)
    budget_population: int = 21
    budget_generations: int = 11
    budget_seeds: tuple[int, ...] = (20261205,)
    bootstrap_replicates: int = 10_000
    bootstrap_seed: int = 20261205
    confidence: float = 0.95
    coverage_targets: tuple[float, ...] = (0.8, 0.9)
    advantage_threshold_steps_min: float = 0.10

    def __post_init__(self) -> None:
        if (
            self.expected_participants < 1
            or self.expected_clips < 1
            or self.expected_unique_clips < self.expected_clips
        ):
            raise ValueError("expected counts must be positive and consistent")
        for name, step in (
            ("grid_step_percent", self.grid_step_percent),
            ("reference_grid_step_percent", self.reference_grid_step_percent),
        ):
            if not 1 <= step <= 100 or 100 % step:
                raise ValueError(f"{name} must divide 100")
        if self.reference_grid_step_percent >= self.grid_step_percent:
            raise ValueError("the reference grid must be finer than the primary grid")
        if self.ga_population < 2 or self.ga_generations < 1:
            raise ValueError("genetic search needs a population and at least one generation")
        if not 1 <= self.ga_elitism < self.ga_population:
            raise ValueError("ga_elitism must be within [1, ga_population)")
        if not 2 <= self.ga_tournament_size <= self.ga_population:
            raise ValueError("ga_tournament_size must be within [2, ga_population]")
        for name, rate in (
            ("ga_crossover_rate", self.ga_crossover_rate),
            ("ga_mutation_rate", self.ga_mutation_rate),
        ):
            if not 0.0 <= rate <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")
        if not 0.0 < self.ga_mutation_scale <= 1.0:
            raise ValueError("ga_mutation_scale must be within (0, 1]")
        if not self.ga_seeds or len(set(self.ga_seeds)) != len(self.ga_seeds):
            raise ValueError("ga_seeds must be non-empty and unique")
        if any(seed < 0 for seed in self.ga_seeds):
            raise ValueError("ga_seeds must be non-negative")
        if self.budget_population < 2 or self.budget_generations < 1:
            raise ValueError("budget-aligned search needs a population and generations")
        if not 1 <= self.ga_elitism < self.budget_population:
            raise ValueError("ga_elitism must be within the budget population")
        if not self.budget_seeds or len(set(self.budget_seeds)) != len(self.budget_seeds):
            raise ValueError("budget_seeds must be non-empty and unique")
        if any(seed < 0 for seed in self.budget_seeds):
            raise ValueError("budget_seeds must be non-negative")
        if self.bootstrap_replicates < 1:
            raise ValueError("bootstrap_replicates must be at least 1")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be within (0, 1)")
        if not self.coverage_targets:
            raise ValueError("at least one coverage target is required")
        if tuple(sorted(self.coverage_targets)) != tuple(self.coverage_targets):
            raise ValueError("coverage targets must be ascending")
        for target in self.coverage_targets:
            if not 0.0 < target < 1.0:
                raise ValueError("coverage targets must be within (0, 1)")
        if self.advantage_threshold_steps_min < 0.0:
            raise ValueError("advantage_threshold_steps_min must be non-negative")


FROZEN_WEIGHT_PROTOCOL = WeightExplorationConfig()


@dataclass(frozen=True)
class GridSelection:
    weights: ModelWeights
    train_mean_abs_error_steps_min: float

    def __post_init__(self) -> None:
        _require_non_negative_finite(
            "train_mean_abs_error_steps_min", self.train_mean_abs_error_steps_min
        )


@dataclass(frozen=True)
class GeneticRun:
    weights: ModelWeights
    train_mean_abs_error_steps_min: float
    seed: int
    evaluations: int
    population: int
    generations: int

    def __post_init__(self) -> None:
        _require_non_negative_finite(
            "train_mean_abs_error_steps_min", self.train_mean_abs_error_steps_min
        )
        if self.seed < 0:
            raise ValueError("seed must be non-negative")
        if self.evaluations < 1 or self.population < 2 or self.generations < 1:
            raise ValueError("genetic run budget is invalid")


@dataclass(frozen=True)
class GeneticSelection:
    selected: GeneticRun
    runs: tuple[GeneticRun, ...]

    def __post_init__(self) -> None:
        if not self.runs:
            raise ValueError("a genetic selection needs at least one run")
        if self.selected not in self.runs:
            raise ValueError("the selected run must be one of the recorded runs")
        if (
            self.selected.train_mean_abs_error_steps_min
            > min(run.train_mean_abs_error_steps_min for run in self.runs) + 1e-12
        ):
            raise ValueError("the selected run must have the best training error")


@dataclass(frozen=True)
class FoldResult:
    held_out_participant: str
    train_participants: tuple[str, ...]
    weights: ModelWeights
    train_mean_abs_error_steps_min: float
    test_abs_error_steps_min: float
    seed: int | None = None

    def __post_init__(self) -> None:
        if not self.held_out_participant:
            raise ValueError("held_out_participant must not be empty")
        if not self.train_participants:
            raise ValueError("a fold needs training participants")
        if len(set(self.train_participants)) != len(self.train_participants):
            raise ValueError("training participants must be unique")
        if self.held_out_participant in self.train_participants:
            raise ValueError("the held-out participant cannot appear in training")
        _require_non_negative_finite(
            "train_mean_abs_error_steps_min", self.train_mean_abs_error_steps_min
        )
        _require_non_negative_finite("test_abs_error_steps_min", self.test_abs_error_steps_min)
        if self.seed is not None and self.seed < 0:
            raise ValueError("seed must be non-negative")


@dataclass(frozen=True)
class SearchBudget:
    """The search effort actually spent inside one nested fold."""

    population: int
    generations: int
    seeds: tuple[int, ...]
    elitism: int

    def __post_init__(self) -> None:
        if self.population < 2 or self.generations < 1:
            raise ValueError("search budget needs a population and at least one generation")
        if not 1 <= self.elitism < self.population:
            raise ValueError("elitism must fit inside the population")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("search budget seeds must be non-empty and unique")
        if any(seed < 0 for seed in self.seeds):
            raise ValueError("search budget seeds must be non-negative")

    @property
    def evaluations_per_restart(self) -> int:
        return self.population + self.generations * (self.population - self.elitism)

    @property
    def evaluations_per_fold(self) -> int:
        return self.evaluations_per_restart * len(self.seeds)


@dataclass(frozen=True)
class NestedResult:
    method: WeightMethod
    folds: tuple[FoldResult, ...]
    mean_test_abs_error_steps_min: float
    median_test_abs_error_steps_min: float
    worst_test_abs_error_steps_min: float
    budget: SearchBudget | None = None

    def __post_init__(self) -> None:
        if self.method not in ("grid", "ga"):
            raise ValueError("method must be 'grid' or 'ga'")
        if not self.folds:
            raise ValueError("a nested result needs at least one fold")
        if len({fold.held_out_participant for fold in self.folds}) != len(self.folds):
            raise ValueError("each participant can be held out only once")
        if self.method == "grid" and any(fold.seed is not None for fold in self.folds):
            raise ValueError("grid folds must not carry a genetic seed")
        if self.method == "grid" and self.budget is not None:
            raise ValueError("grid folds must not carry a genetic search budget")
        if self.method == "ga" and any(fold.seed is None for fold in self.folds):
            raise ValueError("genetic folds must record the selected seed")
        if self.method == "ga" and self.budget is None:
            raise ValueError("genetic folds must record their search budget")
        if self.budget is not None:
            selected_seeds = {fold.seed for fold in self.folds if fold.seed is not None}
            if not selected_seeds.issubset(set(self.budget.seeds)):
                raise ValueError("the search budget seeds must cover the selected fold seeds")
        for name, value in (
            ("mean_test_abs_error_steps_min", self.mean_test_abs_error_steps_min),
            ("median_test_abs_error_steps_min", self.median_test_abs_error_steps_min),
            ("worst_test_abs_error_steps_min", self.worst_test_abs_error_steps_min),
        ):
            _require_non_negative_finite(name, value)
        errors = [fold.test_abs_error_steps_min for fold in self.folds]
        if not math.isclose(
            self.mean_test_abs_error_steps_min,
            float(np.mean(errors)),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("mean test error must equal the fold-average test error")
        if not math.isclose(
            self.median_test_abs_error_steps_min,
            float(np.median(errors)),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("median test error must equal the fold median test error")
        if not math.isclose(
            self.worst_test_abs_error_steps_min,
            float(np.max(errors)),
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("worst test error must equal the fold maximum test error")


@dataclass(frozen=True)
class MeanDifference:
    """Participant-level bootstrap for the mean of paired differences."""

    mean_difference_steps_min: float
    ci_low_steps_min: float
    ci_high_steps_min: float
    n: int
    replicates: int
    confidence: float

    def __post_init__(self) -> None:
        _require_finite("mean_difference_steps_min", self.mean_difference_steps_min)
        _require_finite("ci_low_steps_min", self.ci_low_steps_min)
        _require_finite("ci_high_steps_min", self.ci_high_steps_min)
        if self.n < 2:
            raise ValueError("a paired bootstrap needs at least two participants")
        if self.replicates < 1:
            raise ValueError("replicates must be positive")
        if not 0.0 < self.confidence < 1.0:
            raise ValueError("confidence must be within (0, 1)")
        if self.ci_low_steps_min > self.ci_high_steps_min:
            raise ValueError("bootstrap interval low bound exceeds high bound")


@dataclass(frozen=True)
class ReproductionCheck:
    match: bool
    checked_folds: int
    max_abs_difference_steps_min: float
    mismatches: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_non_negative_finite(
            "max_abs_difference_steps_min", self.max_abs_difference_steps_min
        )
        if self.checked_folds < 1:
            raise ValueError("a reproduction check must inspect at least one fold")
        if self.match and self.mismatches:
            raise ValueError("a matching reproduction check cannot carry mismatches")
        if not self.match and not self.mismatches:
            raise ValueError("a failed reproduction check must explain the mismatch")


@dataclass(frozen=True)
class JackknifePlusInterval:
    """One jackknife+ interval for a participant-level weighted estimate."""

    participant_id: str
    n_clips: int
    estimated_cadence_steps_min: float
    reference_cadence_steps_min: float
    abs_error_steps_min: float
    low_steps_min: float
    high_steps_min: float
    width_steps_min: float
    covered: bool

    def __post_init__(self) -> None:
        if not self.participant_id:
            raise ValueError("participant_id must not be empty")
        if self.n_clips < 1:
            raise ValueError("n_clips must be positive")
        _require_finite("estimated_cadence_steps_min", self.estimated_cadence_steps_min)
        _require_finite("reference_cadence_steps_min", self.reference_cadence_steps_min)
        _require_non_negative_finite("abs_error_steps_min", self.abs_error_steps_min)
        _require_finite("low_steps_min", self.low_steps_min)
        _require_finite("high_steps_min", self.high_steps_min)
        if self.low_steps_min > self.high_steps_min:
            raise ValueError("interval low bound exceeds high bound")
        if not math.isclose(
            self.width_steps_min,
            self.high_steps_min - self.low_steps_min,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise ValueError("width must equal high minus low")
        expected_covered = (
            self.low_steps_min <= self.reference_cadence_steps_min <= self.high_steps_min
        )
        if self.covered != expected_covered:
            raise ValueError("covered must reflect whether the reference lies inside the interval")


@dataclass(frozen=True)
class CrossPredictions:
    """Every fold model's prediction for every participant.

    ``predictions[i][j]`` is participant ``i``'s cadence under the weights
    selected without participant ``j``. ``residuals[j]`` is the absolute error
    of that fold model on its held-out participant. Jackknife+ needs the full
    matrix, not only the diagonal, because the interval for participant ``i``
    uses every fold model's prediction for ``i``.
    """

    participants: tuple[str, ...]
    fold_participants: tuple[str, ...]
    predictions: tuple[tuple[float, ...], ...]
    residuals: tuple[float, ...]
    references: tuple[float, ...]
    n_clips: tuple[int, ...]

    def __post_init__(self) -> None:
        n = len(self.participants)
        if n < 2:
            raise ValueError("cross predictions need at least two participants")
        if self.participants != tuple(sorted(self.participants)):
            raise ValueError("participants must be sorted")
        if len(set(self.participants)) != n:
            raise ValueError("participants must be unique")
        if self.fold_participants != self.participants:
            raise ValueError("every participant must define exactly one fold")
        if len(self.predictions) != n or any(len(row) != n for row in self.predictions):
            raise ValueError("the prediction matrix must be square")
        if len(self.residuals) != n or len(self.references) != n or len(self.n_clips) != n:
            raise ValueError("cross prediction vectors must match the participant count")
        for row in self.predictions:
            for value in row:
                _require_finite("prediction", value)
        for value in self.residuals:
            _require_non_negative_finite("residual", value)
        for value in self.references:
            _require_finite("reference", value)
        for value in self.n_clips:
            if value < 1:
                raise ValueError("n_clips must be positive")
        for index, residual in enumerate(self.residuals):
            expected = abs(self.predictions[index][index] - self.references[index])
            if not math.isclose(residual, expected, rel_tol=0.0, abs_tol=1e-9):
                raise ValueError("residuals must match the held-out diagonal predictions")


@dataclass(frozen=True)
class TargetWeightCalibration:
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
    width_bootstrap_interval: Interval | None
    width_bootstrap_degenerate: bool
    width_bootstrap_note: str
    intervals: tuple[JackknifePlusInterval, ...]
    guarantee: str
    note: str
    estimable: bool

    def __post_init__(self) -> None:
        if not 0.0 < self.coverage_target < 1.0:
            raise ValueError("coverage_target must be within (0, 1)")
        if not math.isclose(self.alpha, 1.0 - self.coverage_target, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError("alpha must equal one minus the coverage target")
        if not isinstance(self.width_bootstrap_degenerate, bool):
            raise ValueError("width_bootstrap_degenerate must be a boolean")
        if not self.width_bootstrap_note:
            raise ValueError("a width bootstrap needs a note")
        if self.estimable:
            if (
                self.hits is None
                or self.coverage is None
                or self.mean_width_steps_min is None
                or self.width_bootstrap_interval is None
            ):
                raise ValueError("an estimable target needs hits, coverage, and width")
            if self.n_participants != len(self.intervals):
                raise ValueError("n_participants must equal the number of intervals")
            if self.hits != sum(1 for row in self.intervals if row.covered is True):
                raise ValueError("hits must equal the number of covered intervals")
            if not math.isclose(
                self.coverage,
                self.hits / self.n_participants,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("coverage must equal hits divided by participants")
        else:
            if self.intervals:
                raise ValueError("a not-estimable target cannot carry intervals")
            if any(
                value is not None
                for value in (
                    self.hits,
                    self.coverage,
                    self.coverage_interval,
                    self.mean_width_steps_min,
                    self.median_width_steps_min,
                    self.min_width_steps_min,
                    self.max_width_steps_min,
                    self.width_bootstrap_interval,
                )
            ):
                raise ValueError("a not-estimable target cannot carry coverage or width")


@dataclass(frozen=True)
class WeightCalibration:
    method: WeightMethod
    targets: tuple[TargetWeightCalibration, ...]

    def __post_init__(self) -> None:
        if self.method not in ("grid", "ga"):
            raise ValueError("method must be 'grid' or 'ga'")
        if not self.targets:
            raise ValueError("calibration needs at least one target")


def simplex_grid(step_percent: int) -> tuple[ModelWeights, ...]:
    """Every grid point on the three-model simplex at the requested step."""

    if not 1 <= step_percent <= 100 or 100 % step_percent:
        raise ValueError("step_percent must divide 100")
    divisions = 100 // step_percent
    candidates: list[ModelWeights] = []
    for alphapose in range(divisions + 1):
        for detectron in range(divisions - alphapose + 1):
            openpose = divisions - alphapose - detectron
            candidates.append(
                ModelWeights(
                    alphapose / divisions,
                    detectron / divisions,
                    openpose / divisions,
                )
            )
    return tuple(candidates)


def _rank_key(fitness: float, weights: ModelWeights) -> tuple[float, float, float, float]:
    return (round(float(fitness), FITNESS_DECIMALS), *weights.preference_key())


def select_best_candidate(
    fitness: Sequence[float],
    candidates: Sequence[ModelWeights],
) -> GridSelection:
    """Pick the lowest training error, then apply the frozen tie-break."""

    if not candidates:
        raise ValueError("candidate list must not be empty")
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate list must not repeat a weight vector")
    if len(fitness) != len(candidates):
        raise ValueError("fitness and candidate lengths disagree")
    values = [float(value) for value in fitness]
    for value in values:
        _require_non_negative_finite("fitness", value)
    index = min(range(len(candidates)), key=lambda i: _rank_key(values[i], candidates[i]))
    return GridSelection(
        weights=candidates[index],
        train_mean_abs_error_steps_min=values[index],
    )


def weighted_subject_errors(
    clips: Sequence[TripletClip],
    weights: ModelWeights,
    participants: Sequence[str] | None = None,
) -> tuple[SubjectError, ...]:
    """Participant median after one fixed weighted mean per clip."""

    selected = None if participants is None else set(participants)
    if selected is not None:
        known = {clip.participant_id for clip in clips}
        unknown = selected - known
        if unknown:
            raise StageError("weights", f"unknown participants: {sorted(unknown)}")
    values = [
        ParticipantClipValue(
            clip_key=clip.clip_key,
            participant_id=clip.participant_id,
            cadence_steps_min=float(np.dot(weights.as_tuple(), clip.cadences_steps_min)),
            reference_cadence_steps_min=clip.reference_cadence_steps_min,
        )
        for clip in clips
        if selected is None or clip.participant_id in selected
    ]
    if not values:
        raise StageError("weights", "weighted aggregation needs at least one clip")
    return participant_estimates(values)


def mean_absolute_error_steps_min(subjects: Sequence[SubjectError]) -> float:
    if not subjects:
        raise ValueError("mean absolute error needs at least one participant")
    return float(np.mean([row.abs_error_steps_min for row in subjects]))


class _ParticipantData:
    """Per-participant clip matrices for fast repeated fitness evaluation."""

    def __init__(self, clips: Sequence[TripletClip]) -> None:
        grouped: dict[str, list[tuple[float, float, float]]] = {}
        references: dict[str, float] = {}
        seen_clips: set[str] = set()
        for clip in clips:
            if clip.clip_key in seen_clips:
                raise StageError("weights", f"duplicate clip key: {clip.clip_key}")
            seen_clips.add(clip.clip_key)
            grouped.setdefault(clip.participant_id, []).append(clip.cadences_steps_min)
            previous = references.setdefault(clip.participant_id, clip.reference_cadence_steps_min)
            if not math.isclose(
                previous,
                clip.reference_cadence_steps_min,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise StageError(
                    "weights",
                    f"{clip.participant_id} has conflicting reference cadences",
                )
        self.matrices = {
            participant_id: np.asarray(rows, dtype=float)
            for participant_id, rows in grouped.items()
        }
        self.references = references

    def participants(self) -> tuple[str, ...]:
        return tuple(sorted(self.matrices))

    def check(self, participants: Sequence[str]) -> tuple[str, ...]:
        selected = tuple(participants)
        if not selected:
            raise StageError("weights", "a fold needs at least one participant")
        if len(set(selected)) != len(selected):
            raise StageError("weights", "fold participants must be unique")
        unknown = set(selected) - set(self.matrices)
        if unknown:
            raise StageError("weights", f"unknown participants: {sorted(unknown)}")
        return selected

    def fitness(self, participants: Sequence[str], weights_matrix: np.ndarray) -> np.ndarray:
        errors = np.empty((len(participants), weights_matrix.shape[0]), dtype=float)
        for index, participant_id in enumerate(participants):
            medians = np.median(
                self.matrices[participant_id] @ weights_matrix.T,
                axis=0,
            )
            errors[index] = np.abs(medians - self.references[participant_id])
        return errors.mean(axis=0)

    def estimate(self, participant_id: str, weights: ModelWeights) -> float:
        if participant_id not in self.matrices:
            raise StageError("weights", f"unknown participant: {participant_id}")
        values = self.matrices[participant_id] @ np.asarray(weights.as_tuple(), dtype=float)
        return float(np.median(values))

    def test_error(self, participant_id: str, weights: ModelWeights) -> float:
        return float(abs(self.estimate(participant_id, weights) - self.references[participant_id]))


def _fitness(
    data: _ParticipantData,
    participants: Sequence[str],
    candidates: Sequence[ModelWeights],
) -> np.ndarray:
    matrix = np.asarray([candidate.as_tuple() for candidate in candidates], dtype=float)
    return data.fitness(participants, matrix)


def nested_loo_grid(
    clips: Sequence[TripletClip],
    candidates: Sequence[ModelWeights],
    participants: Sequence[str] | None = None,
) -> NestedResult:
    """Nested leave-one-participant-out grid search."""

    if not candidates:
        raise ValueError("candidate list must not be empty")
    if len(set(candidates)) != len(candidates):
        raise ValueError("candidate list must not repeat a weight vector")
    data = _ParticipantData(clips)
    selected = data.check(participants if participants is not None else data.participants())
    if len(selected) < 2:
        raise StageError(
            "weights", "nested leave-one-participant-out needs at least two participants"
        )
    folds: list[FoldResult] = []
    for held_out in selected:
        train = tuple(participant for participant in selected if participant != held_out)
        fitness = _fitness(data, train, candidates)
        choice = select_best_candidate(fitness, candidates)
        folds.append(
            FoldResult(
                held_out_participant=held_out,
                train_participants=train,
                weights=choice.weights,
                train_mean_abs_error_steps_min=choice.train_mean_abs_error_steps_min,
                test_abs_error_steps_min=data.test_error(held_out, choice.weights),
            )
        )
    return _nested_result("grid", folds)


def _nested_result(
    method: WeightMethod,
    folds: Sequence[FoldResult],
    *,
    budget: SearchBudget | None = None,
) -> NestedResult:
    errors = [fold.test_abs_error_steps_min for fold in folds]
    return NestedResult(
        method=method,
        folds=tuple(folds),
        mean_test_abs_error_steps_min=float(np.mean(errors)),
        median_test_abs_error_steps_min=float(np.median(errors)),
        worst_test_abs_error_steps_min=float(np.max(errors)),
        budget=budget,
    )


def _normalise_rows(matrix: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(matrix, dtype=float), 0.0, None)
    totals = clipped.sum(axis=1, keepdims=True)
    uniform = np.full_like(clipped, 1.0 / clipped.shape[1])
    return np.where(totals > 0.0, clipped / totals, uniform)


def _normalise_vector(vector: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(vector, dtype=float), 0.0, None)
    total = float(clipped.sum())
    if total <= 0.0:
        return np.full(clipped.shape, 1.0 / clipped.size)
    return clipped / total


def _tournament(
    matrix: np.ndarray,
    fitness: np.ndarray,
    rng: np.random.Generator,
    size: int,
) -> np.ndarray:
    indices = rng.integers(0, matrix.shape[0], size=size)
    best = min(
        (int(index) for index in indices),
        key=lambda index: _rank_key(fitness[index], ModelWeights(*matrix[index])),
    )
    return matrix[best]


def genetic_search(
    clips: Sequence[TripletClip],
    config: WeightExplorationConfig,
    *,
    seed: int,
    population: int,
    generations: int,
    participants: Sequence[str] | None = None,
) -> GeneticRun:
    """One genetic search run with the frozen operators.

    Initialisation is Dirichlet(1, 1, 1). Arithmetic crossover mixes two
    tournament winners, mutation moves a child a fixed fraction toward a fresh
    Dirichlet point, and every child is renormalised to the simplex. Elites are
    copied unchanged, so a generation evaluates ``population - elitism``
    candidates.
    """

    if seed < 0:
        raise ValueError("seed must be non-negative")
    if population < 2 or generations < 1:
        raise ValueError("population and generations are too small")
    if not 1 <= config.ga_elitism < population:
        raise ValueError("ga_elitism must fit inside the population")
    data = _ParticipantData(clips)
    selected = data.check(participants if participants is not None else data.participants())
    rng = np.random.default_rng(seed)
    matrix = _normalise_rows(rng.dirichlet(np.ones(3), size=population))
    fitness = data.fitness(selected, matrix)
    evaluations = population

    for _ in range(generations):
        order = sorted(
            range(population),
            key=lambda index: _rank_key(fitness[index], ModelWeights(*matrix[index])),
        )
        elite_indices = order[: config.ga_elitism]
        elites = matrix[elite_indices]
        children: list[np.ndarray] = []
        while len(children) < population - config.ga_elitism:
            first = _tournament(matrix, fitness, rng, config.ga_tournament_size)
            second = _tournament(matrix, fitness, rng, config.ga_tournament_size)
            if rng.random() < config.ga_crossover_rate:
                mix = float(rng.random())
                child = mix * first + (1.0 - mix) * second
            else:
                child = first.copy()
            if rng.random() < config.ga_mutation_rate:
                direction = rng.dirichlet(np.ones(3))
                child = (1.0 - config.ga_mutation_scale) * child + (
                    config.ga_mutation_scale * direction
                )
            children.append(_normalise_vector(child))
        child_matrix = np.vstack(children)
        child_fitness = data.fitness(selected, child_matrix)
        evaluations += len(children)
        matrix = np.vstack([elites, child_matrix])
        fitness = np.concatenate([fitness[elite_indices], child_fitness])

    best = min(
        range(population),
        key=lambda index: _rank_key(fitness[index], ModelWeights(*matrix[index])),
    )
    return GeneticRun(
        weights=ModelWeights(*(float(value) for value in matrix[best])),
        train_mean_abs_error_steps_min=float(fitness[best]),
        seed=seed,
        evaluations=evaluations,
        population=population,
        generations=generations,
    )


def select_best_genetic_run(runs: Sequence[GeneticRun]) -> GeneticRun:
    """Pick the lowest training error, then apply the frozen tie-break."""

    if not runs:
        raise ValueError("at least one genetic run is required")
    return min(
        runs,
        key=lambda run: _rank_key(
            run.train_mean_abs_error_steps_min,
            run.weights,
        ),
    )


def genetic_restarts(
    clips: Sequence[TripletClip],
    config: WeightExplorationConfig,
    *,
    seeds: Sequence[int],
    population: int,
    generations: int,
    participants: Sequence[str] | None = None,
) -> GeneticSelection:
    """Run every fixed seed and keep the best training candidate."""

    runs = tuple(
        genetic_search(
            clips,
            config,
            seed=seed,
            population=population,
            generations=generations,
            participants=participants,
        )
        for seed in seeds
    )
    if not runs:
        raise ValueError("at least one seed is required")
    return GeneticSelection(selected=select_best_genetic_run(runs), runs=runs)


def nested_loo_ga(
    clips: Sequence[TripletClip],
    config: WeightExplorationConfig,
    *,
    population: int,
    generations: int,
    seeds: Sequence[int],
    participants: Sequence[str] | None = None,
) -> NestedResult:
    """Nested leave-one-participant-out genetic search."""

    data = _ParticipantData(clips)
    selected = data.check(participants if participants is not None else data.participants())
    if len(selected) < 2:
        raise StageError(
            "weights", "nested leave-one-participant-out needs at least two participants"
        )
    budget = SearchBudget(
        population=population,
        generations=generations,
        seeds=tuple(seeds),
        elitism=config.ga_elitism,
    )
    folds: list[FoldResult] = []
    for held_out in selected:
        train = tuple(participant for participant in selected if participant != held_out)
        choice = genetic_restarts(
            clips,
            config,
            seeds=seeds,
            population=population,
            generations=generations,
            participants=train,
        )
        folds.append(
            FoldResult(
                held_out_participant=held_out,
                train_participants=train,
                weights=choice.selected.weights,
                train_mean_abs_error_steps_min=(choice.selected.train_mean_abs_error_steps_min),
                test_abs_error_steps_min=data.test_error(held_out, choice.selected.weights),
                seed=choice.selected.seed,
            )
        )
    return _nested_result("ga", folds, budget=budget)


def out_of_fold_subjects(
    clips: Sequence[TripletClip],
    folds: Sequence[FoldResult],
) -> tuple[SubjectError, ...]:
    """One held-out participant estimate per fold, ready for calibration."""

    if not folds:
        raise StageError("weights", "out-of-fold aggregation needs at least one fold")
    if len({fold.held_out_participant for fold in folds}) != len(folds):
        raise StageError("weights", "each participant can be held out only once")
    rows = [
        weighted_subject_errors(
            clips,
            fold.weights,
            participants=[fold.held_out_participant],
        )[0]
        for fold in folds
    ]
    return tuple(sorted(rows, key=lambda row: row.participant_id))


def bootstrap_mean_difference(
    first: Sequence[float],
    second: Sequence[float],
    config: WeightExplorationConfig,
) -> MeanDifference:
    """Participant-level percentile bootstrap for ``mean(first - second)``.

    Positive values mean the first input is larger. When both inputs are
    absolute errors, a positive difference therefore favours the second input;
    call sites keep the baseline error first so the sign has one meaning.
    The bootstrap resamples participants, never clips, so a participant with
    many clips cannot dominate the interval.
    """

    left = np.asarray([float(value) for value in first], dtype=float)
    right = np.asarray([float(value) for value in second], dtype=float)
    if left.shape != right.shape:
        raise ValueError("paired differences need equal-length inputs")
    if left.size < 2:
        raise ValueError("a paired bootstrap needs at least two participants")
    for value in np.concatenate([left, right]):
        _require_non_negative_finite("absolute error", float(value))
    differences = left - right
    rng = np.random.default_rng(config.bootstrap_seed)
    samples = rng.integers(
        0,
        differences.size,
        size=(config.bootstrap_replicates, differences.size),
    )
    means = differences[samples].mean(axis=1)
    tail = (1.0 - config.confidence) / 2.0
    return MeanDifference(
        mean_difference_steps_min=float(differences.mean()),
        ci_low_steps_min=float(np.quantile(means, tail)),
        ci_high_steps_min=float(np.quantile(means, 1.0 - tail)),
        n=int(differences.size),
        replicates=config.bootstrap_replicates,
        confidence=config.confidence,
    )


def advantage_decision(
    difference: MeanDifference,
    threshold_steps_min: float,
) -> ComparisonDecision:
    """The pre-registered grid-versus-genetic comparison rule."""

    if threshold_steps_min < 0.0:
        raise ValueError("threshold_steps_min must be non-negative")
    if (
        difference.mean_difference_steps_min >= threshold_steps_min
        and difference.ci_low_steps_min > 0.0
    ):
        return "exploratory_advantage"
    return "no_clear_difference"


def signal_decision(difference: MeanDifference) -> ComparisonDecision:
    """Exploratory direction for a weighted-versus-baseline comparison."""

    if difference.ci_low_steps_min > 0.0:
        return "exploratory_signal"
    if difference.ci_high_steps_min < 0.0:
        return "negative_signal"
    return "no_evidence"


@dataclass(frozen=True)
class MethodSelection:
    """The pre-registered method choice and the strength of its claim."""

    selected_method: WeightMethod
    algorithm_claim: ComparisonDecision
    note: str

    def __post_init__(self) -> None:
        if self.selected_method not in ("grid", "ga"):
            raise ValueError("selected_method must be 'grid' or 'ga'")
        if self.algorithm_claim not in (
            "exploratory_advantage",
            "budget_confounded",
            "no_clear_difference",
        ):
            raise ValueError("algorithm_claim must be an exploratory decision")
        if not self.note:
            raise ValueError("a method selection needs a report-facing note")


def select_weight_method(
    grid_vs_genetic: MeanDifference,
    grid_vs_budget: MeanDifference,
    config: WeightExplorationConfig,
) -> MethodSelection:
    """Apply the pre-registered rule, then the budget-alignment caveat.

    The selected estimator follows the primary grid-versus-genetic comparison
    only. The budget-aligned run is a robustness check on the *algorithm*
    claim: if the advantage disappears at equal budget, the report says the
    advantage may come from search effort, not from the algorithm, but the
    exploratory point estimate still uses the method that won the primary
    comparison.
    """

    primary = advantage_decision(grid_vs_genetic, config.advantage_threshold_steps_min)
    if primary != "exploratory_advantage":
        return MethodSelection(
            selected_method="grid",
            algorithm_claim="no_clear_difference",
            note="基因演算法沒有達到事先設定的優勢門檻，選比較簡單的格子搜尋。",
        )
    budget = advantage_decision(grid_vs_budget, config.advantage_threshold_steps_min)
    if budget == "exploratory_advantage":
        return MethodSelection(
            selected_method="ga",
            algorithm_claim="exploratory_advantage",
            note=(
                "基因演算法在主要比較與預算對齊檢查都達到事先設定的改善門檻；"
                "仍只作次要探索，不改變主要結論。"
            ),
        )
    return MethodSelection(
        selected_method="ga",
        algorithm_claim="budget_confounded",
        note=(
            "基因演算法在主要比較達到門檻，但預算對齊後優勢未達門檻；"
            "優勢可能來自搜尋預算，不是演算法本身。"
        ),
    )


def _jackknife_ranks(n_participants: int, alpha: float) -> tuple[int, int]:
    """Lower and upper order-statistic ranks for a jackknife+ interval."""

    if n_participants < 2:
        raise ValueError("jackknife+ needs at least two participants")
    if not 0.0 < alpha < 0.5:
        raise ValueError("alpha must be within (0, 0.5)")
    lower = math.floor((n_participants + 1) * alpha + 1e-12)
    upper = math.ceil((n_participants + 1) * (1.0 - alpha) - 1e-12)
    if lower < 1 or upper > n_participants:
        raise StageError(
            "weights",
            "jackknife+ interval is not estimable with "
            f"{n_participants} participants at coverage {1.0 - alpha:.2f}",
        )
    return lower, upper


def out_of_fold_predictions(
    clips: Sequence[TripletClip],
    folds: Sequence[FoldResult],
) -> CrossPredictions:
    """Build the full fold-model-by-participant prediction matrix."""

    data = _ParticipantData(clips)
    participants = data.participants()
    ordered = tuple(sorted(folds, key=lambda fold: fold.held_out_participant))
    if tuple(fold.held_out_participant for fold in ordered) != participants:
        raise StageError(
            "weights",
            "out-of-fold predictions need exactly one fold per participant",
        )
    predictions = tuple(
        tuple(data.estimate(participant, fold.weights) for fold in ordered)
        for participant in participants
    )
    residuals = tuple(data.test_error(fold.held_out_participant, fold.weights) for fold in ordered)
    references = tuple(data.references[participant] for participant in participants)
    n_clips = tuple(len(data.matrices[participant]) for participant in participants)
    return CrossPredictions(
        participants=participants,
        fold_participants=participants,
        predictions=predictions,
        residuals=residuals,
        references=references,
        n_clips=n_clips,
    )


def jackknife_plus_calibration(
    predictions: CrossPredictions,
    config: WeightExplorationConfig,
    *,
    method: WeightMethod = "grid",
) -> WeightCalibration:
    """Jackknife+ intervals for the nested out-of-fold estimates.

    For participant ``i`` the interval is built from every fold model's
    prediction for ``i`` and that fold's held-out residual, using the
    order-statistic ranks from Barber et al. (2021). Under exchangeability the
    guarantee is at least ``1 - 2 * alpha``, not ``1 - alpha``. The selected
    method's calibration is post-selection description, so it is not an
    unconditional guarantee.
    """

    if method not in ("grid", "ga"):
        raise ValueError("method must be 'grid' or 'ga'")
    n_participants = len(predictions.participants)
    bootstrap_config = _bootstrap_config(config)
    targets: list[TargetWeightCalibration] = []
    for coverage_target in config.coverage_targets:
        alpha = 1.0 - coverage_target
        try:
            lower_rank, upper_rank = _jackknife_ranks(n_participants, alpha)
        except StageError as exc:
            targets.append(
                TargetWeightCalibration(
                    coverage_target=coverage_target,
                    alpha=alpha,
                    n_participants=n_participants,
                    hits=None,
                    coverage=None,
                    coverage_interval=None,
                    mean_width_steps_min=None,
                    median_width_steps_min=None,
                    min_width_steps_min=None,
                    max_width_steps_min=None,
                    width_bootstrap_interval=None,
                    width_bootstrap_degenerate=False,
                    width_bootstrap_note="not estimable；沒有可用的寬度 bootstrap。",
                    intervals=(),
                    guarantee="在可交換性假設下，至少 1 − 2α",
                    note=(
                        f"{exc}；因此此目標 not_estimable，不報覆蓋率或寬度。"
                        f"此目標的 1−2α = {1.0 - 2.0 * alpha:.0%}，"
                        f"不是名目上的 {coverage_target:.0%} 保證。"
                    ),
                    estimable=False,
                )
            )
            continue
        intervals: list[JackknifePlusInterval] = []
        for index, participant_id in enumerate(predictions.participants):
            lows = sorted(
                predictions.predictions[index][fold] - predictions.residuals[fold]
                for fold in range(n_participants)
            )
            highs = sorted(
                predictions.predictions[index][fold] + predictions.residuals[fold]
                for fold in range(n_participants)
            )
            low = lows[lower_rank - 1]
            high = highs[upper_rank - 1]
            reference = predictions.references[index]
            estimated = predictions.predictions[index][index]
            intervals.append(
                JackknifePlusInterval(
                    participant_id=participant_id,
                    n_clips=predictions.n_clips[index],
                    estimated_cadence_steps_min=estimated,
                    reference_cadence_steps_min=reference,
                    abs_error_steps_min=abs(estimated - reference),
                    low_steps_min=low,
                    high_steps_min=high,
                    width_steps_min=high - low,
                    covered=low <= reference <= high,
                )
            )
        hits = sum(1 for row in intervals if row.covered)
        widths = [row.width_steps_min for row in intervals]
        degenerate = bool(np.max(widths) - np.min(widths) <= 1e-12)
        width_bootstrap_note = (
            "所有留一區間寬度相同；bootstrap 分布退化，區間等於點估計，不提供額外的寬度不確定性。"
            if degenerate
            else (
                "受試者層級 bootstrap 95% 區間，"
                f"{config.bootstrap_replicates:,} 次重抽樣、固定種子 {config.bootstrap_seed}。"
            )
        )
        targets.append(
            TargetWeightCalibration(
                coverage_target=coverage_target,
                alpha=alpha,
                n_participants=n_participants,
                hits=hits,
                coverage=hits / n_participants,
                coverage_interval=clopper_pearson(hits, n_participants, config.confidence),
                mean_width_steps_min=float(np.mean(widths)),
                median_width_steps_min=float(np.median(widths)),
                min_width_steps_min=float(np.min(widths)),
                max_width_steps_min=float(np.max(widths)),
                width_bootstrap_interval=bootstrap_mean_interval(widths, bootstrap_config),
                width_bootstrap_degenerate=degenerate,
                width_bootstrap_note=width_bootstrap_note,
                intervals=tuple(intervals),
                guarantee="在可交換性假設下，至少 1 − 2α",
                note=(
                    "此方法的 jackknife+ 使用每個 fold 模型對每位受試者的預測與留一殘差；"
                    f"保證至少 1 − 2α（此目標 {1.0 - 2.0 * alpha:.0%}），"
                    f"不是名目上的 {coverage_target:.0%} 保證。"
                    "若這個方法是被選中的方法，它的校準是事後選擇的描述，不是事先保證。"
                ),
                estimable=True,
            )
        )
    return WeightCalibration(method=method, targets=tuple(targets))


def _bootstrap_config(config: WeightExplorationConfig) -> ConformalCalibrationConfig:
    return ConformalCalibrationConfig(
        bootstrap_replicates=config.bootstrap_replicates,
        bootstrap_seed=config.bootstrap_seed,
        confidence=config.confidence,
    )


def verify_fold_reproduction(
    clips: Sequence[TripletClip],
    folds: Sequence[FoldResult],
    participants: Sequence[str] | None = None,
) -> ReproductionCheck:
    """Recompute every fold error and verify the fold definition.

    This checks arithmetic from the stored weights, not that a fresh search
    would select the same weights. Search reproducibility is covered by the
    fixed-seed genetic tests and by rerunning the runner.
    """

    data = _ParticipantData(clips)
    expected = tuple(sorted(participants)) if participants is not None else data.participants()
    if len(set(expected)) != len(expected):
        raise ValueError("expected participants must be unique")
    expected_set = set(expected)
    mismatches: list[str] = []
    maximum = 0.0
    held_out = {fold.held_out_participant for fold in folds}
    if len(held_out) != len(folds):
        mismatches.append("a participant is held out more than once")
    missing = expected_set - held_out
    if missing:
        mismatches.append(f"participants never held out: {sorted(missing)}")
    extra = held_out - expected_set
    if extra:
        mismatches.append(f"folds for participants outside the design: {sorted(extra)}")
    for fold in folds:
        if fold.held_out_participant not in expected_set:
            continue
        expected_train = expected_set - {fold.held_out_participant}
        if set(fold.train_participants) != expected_train:
            mismatches.append(
                f"{fold.held_out_participant}: training participants are not the "
                "complement of the held-out participant"
            )
            continue
        unknown = set(fold.train_participants) - set(data.matrices)
        if unknown:
            mismatches.append(
                f"{fold.held_out_participant}: unknown training participants {sorted(unknown)}"
            )
            continue
        train_error = float(
            np.mean(
                [
                    data.test_error(participant, fold.weights)
                    for participant in fold.train_participants
                ]
            )
        )
        test_error = data.test_error(fold.held_out_participant, fold.weights)
        for label, observed, recorded in (
            ("train", train_error, fold.train_mean_abs_error_steps_min),
            ("test", test_error, fold.test_abs_error_steps_min),
        ):
            difference = abs(observed - recorded)
            maximum = max(maximum, difference)
            if difference > 1e-9:
                mismatches.append(
                    f"{fold.held_out_participant}: {label} error differs by {difference:.3e}"
                )
    return ReproductionCheck(
        match=not mismatches,
        checked_folds=len(folds),
        max_abs_difference_steps_min=maximum,
        mismatches=tuple(mismatches),
    )


def weight_design_is_complete(
    triplets: TripletSet,
    config: WeightExplorationConfig,
) -> bool:
    return (
        triplets.n_clips == config.expected_clips
        and len(triplets.participants) == config.expected_participants
        and triplets.n_unique_clips == config.expected_unique_clips
    )


def protocol_is_complete(
    config: WeightExplorationConfig,
    *,
    frozen: WeightExplorationConfig = FROZEN_WEIGHT_PROTOCOL,
) -> bool:
    """Whether the run used the frozen search protocol, not a fast variant."""

    return config == frozen


def load_triplet_clips(
    fusion_payload: Mapping[str, Any],
    reliability_payload: Mapping[str, Any],
) -> TripletSet:
    """Load the complete-case clips and cross-check their references.

    A clip is included only when AlphaPose, Detectron, and OpenPose are all
    present. Every included clip needs a reliability prediction for all three
    models whose cadence matches fusion and whose reference agrees across the
    models. Incomplete clips are recorded by key so the runner can account for
    the full source universe.
    """

    rows = fusion_payload.get("clips")
    if not isinstance(rows, (list, tuple)):
        raise StageError("weights", "fusion artefact has no clips list")
    predictions = reliability_payload.get("predictions")
    if not isinstance(predictions, (list, tuple)):
        raise StageError("weights", "reliability artefact has no predictions list")
    prediction_by_key: dict[tuple[str, str], Mapping[str, Any]] = {}
    for prediction in predictions:
        if not isinstance(prediction, Mapping):
            raise StageError("weights", "malformed reliability prediction row")
        clip_key = prediction.get("clip_key")
        model = prediction.get("model")
        if not isinstance(clip_key, str) or not clip_key or not isinstance(model, str) or not model:
            raise StageError("weights", "reliability prediction has an invalid identifier")
        key = (clip_key, model)
        if key in prediction_by_key:
            raise StageError("weights", f"duplicate reliability prediction: {key[0]} {key[1]}")
        prediction_by_key[key] = prediction

    clips: list[TripletClip] = []
    excluded: list[str] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise StageError("weights", "malformed fusion clip row")
        clip_key = row.get("clip_key")
        participant_id = row.get("participant_id")
        if (
            not isinstance(clip_key, str)
            or not clip_key
            or not isinstance(participant_id, str)
            or not participant_id
        ):
            raise StageError("weights", "fusion clip row has an invalid identifier")
        if clip_key in seen:
            raise StageError("weights", f"duplicate fusion clip key: {clip_key}")
        seen.add(clip_key)
        raw_models = row.get("models")
        if not isinstance(raw_models, (list, tuple)) or not raw_models:
            raise StageError("weights", f"{clip_key} has no model list")
        if not all(isinstance(model, str) and model for model in raw_models):
            raise StageError("weights", f"{clip_key} has an invalid model name")
        models = tuple(raw_models)
        if len(set(models)) != len(models):
            raise StageError("weights", f"{clip_key} has duplicate model names")
        unknown = set(models) - set(COMPLETE_MODELS)
        if unknown:
            raise StageError("weights", f"{clip_key} has an unknown model: {sorted(unknown)}")
        if set(models) != set(COMPLETE_MODELS):
            excluded.append(clip_key)
            continue
        raw_cadences = row.get("cadence_steps_min")
        if not isinstance(raw_cadences, (list, tuple)) or len(raw_cadences) != len(models):
            raise StageError("weights", f"{clip_key} model and cadence lengths disagree")
        try:
            cadence_by_model = {
                model: float(value) for model, value in zip(models, raw_cadences, strict=True)
            }
        except (TypeError, ValueError) as exc:
            raise StageError("weights", f"{clip_key} has a non-numeric cadence") from exc
        references: list[float] = []
        for model in COMPLETE_MODELS:
            prediction = prediction_by_key.get((clip_key, model))
            if prediction is None:
                raise StageError("weights", f"{clip_key} has no {model} reliability prediction")
            if prediction.get("participant_id") != participant_id:
                raise StageError(
                    "weights",
                    f"{clip_key} participant disagrees with its reliability prediction",
                )
            try:
                predicted_cadence = float(prediction["cadence_steps_min"])
                reference = float(prediction["reference_cadence_steps_min"])
            except (KeyError, TypeError, ValueError) as exc:
                raise StageError(
                    "weights",
                    f"{clip_key} reliability prediction has a non-numeric cadence or reference",
                ) from exc
            if not math.isclose(
                predicted_cadence,
                cadence_by_model[model],
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise StageError(
                    "weights", f"{clip_key} cadence disagrees between fusion and reliability"
                )
            references.append(reference)
        reference = references[0]
        if any(
            not math.isclose(reference, other, rel_tol=0.0, abs_tol=1e-12)
            for other in references[1:]
        ):
            raise StageError("weights", f"{clip_key} has conflicting reference cadences")
        clips.append(
            TripletClip(
                clip_key=clip_key,
                participant_id=participant_id,
                cadences_steps_min=tuple(cadence_by_model[model] for model in COMPLETE_MODELS),
                reference_cadence_steps_min=reference,
            )
        )
    if not clips:
        raise StageError("weights", "no complete triplet clips were found")
    participants = tuple(sorted({clip.participant_id for clip in clips}))
    return TripletSet(
        clips=tuple(clips),
        participants=participants,
        n_unique_clips=len(rows),
        excluded_clip_keys=tuple(sorted(excluded)),
    )
