"""Cross-camera transport of the full cadence-trust scheme.

The transport experiment freezes the reliability model, the fusion weights, the
ESS abstention rule, and the common-mode thresholds on one camera position and
applies them to a different camera position for participants that never entered
training. Each held-out participant contributes both directions, so the design
is participant-disjoint and camera-disjoint at the same time.

The analysis unit for accuracy is the participant. Clip-level rows are kept for
coverage, ESS, common-mode, and ranking diagnostics, and every interval is
bootstrapped by resampling participants rather than clips.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, Protocol

import numpy as np

from .errors import StageError
from .evaluation import MODEL_ORDER
from .fusion import (
    ClipFusion,
    CommonModeSignals,
    CoverageSelection,
    FusionConfig,
    fit_common_mode_thresholds,
    fuse_clip_from_signals,
    select_coverage,
)
from .reliability import (
    ReliabilityConfig,
    ReliabilityFeatures,
    ReliabilityPrediction,
    fit_predict,
    spearman,
    within_subject_spearman,
)

CAMERA_POSITIONS = ("top", "bottom")
WALKING_DIRECTIONS = ("front", "back")

TransportArm = Literal["cross_camera", "same_camera"]
AbstentionReason = Literal[
    "ess_below_minimum",
    "common_mode_risk",
    "ess_and_common_mode",
    "coverage_rank",
]
TransportSpearmanStatus = Literal["supported", "not_supported", "inconclusive", "not_estimable"]
TransportCoverageStatus = Literal["reached", "not_estimable"]
TransportDeltaStatus = Literal["descriptive", "not_estimable"]
OverallTransportStatus = Literal[
    "transport_supported",
    "ranking_only",
    "not_supported",
    "inconclusive",
]


def _camera_pairs() -> tuple[tuple[str, str], ...]:
    return (
        (CAMERA_POSITIONS[0], CAMERA_POSITIONS[1]),
        (CAMERA_POSITIONS[1], CAMERA_POSITIONS[0]),
    )


@dataclass(frozen=True)
class TransportConfig:
    """Frozen settings for the cross-camera transport experiment.

    ``t1_min_spearman`` deliberately reuses the reliability calibration
    threshold, and ``t2_coverage`` deliberately reuses the fusion selection
    coverage. Requiring both to agree keeps the transport checks from drifting
    away from the pre-registered gates.
    """

    reliability: ReliabilityConfig = field(default_factory=ReliabilityConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    t1_min_spearman: float = 0.30
    t2_coverage: float = 0.80
    t2_min_participants: int = 8
    bootstrap_resamples: int = 2000
    bootstrap_seed: int = 20261117
    bootstrap_confidence: float = 0.95

    def __post_init__(self) -> None:
        if not math.isclose(
            self.t1_min_spearman,
            self.reliability.g4_min_spearman,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("t1_min_spearman must match the reliability calibration threshold")
        if not math.isclose(
            self.t2_coverage,
            self.fusion.selection_coverage,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("t2_coverage must match the fusion selection coverage")
        if not 0.0 <= self.t1_min_spearman <= 1.0:
            raise ValueError("t1_min_spearman must be within [0, 1]")
        if not 0.0 < self.t2_coverage <= 1.0:
            raise ValueError("t2_coverage must be within (0, 1]")
        if self.t2_min_participants < 1:
            raise ValueError("t2_min_participants must be positive")
        if self.bootstrap_resamples < 1:
            raise ValueError("bootstrap_resamples must be positive")
        if self.bootstrap_seed < 0:
            raise ValueError("bootstrap_seed must be non-negative")
        if not 0.0 < self.bootstrap_confidence < 1.0:
            raise ValueError("bootstrap_confidence must be within (0, 1)")

    @property
    def bootstrap_replicates(self) -> int:
        """Alias used by the shared calibration report."""

        return self.bootstrap_resamples

    @property
    def g4_min_spearman(self) -> float:
        """Calibration threshold inherited from the reliability config."""

        return self.reliability.g4_min_spearman


@dataclass(frozen=True)
class TransportClip:
    """One complete three-model clip with a reference cadence.

    Only complete triples enter transport. A clip missing a model cannot execute
    the full scheme, so it is rejected here instead of being silently reduced to
    a single-model cadence.
    """

    clip_key: str
    participant_id: str
    camera_position: str
    walking_direction: str
    reference_cadence_steps_min: float
    features: tuple[ReliabilityFeatures, ...]
    common_mode: CommonModeSignals

    def __post_init__(self) -> None:
        if not self.clip_key:
            raise ValueError("clip_key must not be empty")
        if not self.participant_id:
            raise ValueError("participant_id must not be empty")
        if self.camera_position not in CAMERA_POSITIONS:
            raise ValueError(f"unknown camera position: {self.camera_position}")
        if self.walking_direction not in WALKING_DIRECTIONS:
            raise ValueError(f"unknown walking direction: {self.walking_direction}")
        if (
            not math.isfinite(self.reference_cadence_steps_min)
            or self.reference_cadence_steps_min <= 0.0
        ):
            raise ValueError("reference cadence must be finite and positive")
        if not self.features:
            raise ValueError("transport clip needs at least one model")
        if len({row.model for row in self.features}) != len(self.features):
            raise ValueError("transport clip has duplicate models")
        if {row.model for row in self.features} != set(MODEL_ORDER):
            raise StageError(
                "transport",
                "transport clip must contain the complete model set: " + ", ".join(MODEL_ORDER),
            )
        for row in self.features:
            if row.clip_key != self.clip_key:
                raise ValueError("transport features mix clip keys")
            if row.participant_id != self.participant_id:
                raise ValueError("transport features mix participants")
            if not math.isfinite(row.cadence_steps_min):
                raise ValueError("transport feature cadence must be finite")
        if not isinstance(self.common_mode, CommonModeSignals):
            raise ValueError("common_mode must be a CommonModeSignals value")


@dataclass(frozen=True)
class TransportFold:
    """One held-out participant and camera direction.

    ``train_clip_keys`` are source-camera clips from other participants.
    ``same_camera_train_clip_keys`` are target-camera clips from the same other
    participants and form the paired LOSO baseline. The held-out target clips
    are shared by both arms because the baseline must be tested on the same
    clips as the transport arm.
    """

    source_camera: str
    target_camera: str
    test_participant_id: str
    train_participant_ids: tuple[str, ...]
    train_clip_keys: tuple[str, ...]
    same_camera_train_participant_ids: tuple[str, ...]
    same_camera_train_clip_keys: tuple[str, ...]
    test_clip_keys: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.source_camera not in CAMERA_POSITIONS:
            raise ValueError(f"unknown source camera: {self.source_camera}")
        if self.target_camera not in CAMERA_POSITIONS:
            raise ValueError(f"unknown target camera: {self.target_camera}")
        if self.source_camera == self.target_camera:
            raise ValueError("source and target cameras must differ")
        if not self.test_participant_id:
            raise ValueError("test participant must not be empty")
        if self.test_participant_id in self.train_participant_ids:
            raise ValueError("test participant appears in the cross-camera training set")
        if self.test_participant_id in self.same_camera_train_participant_ids:
            raise ValueError("test participant appears in the same-camera training set")
        if not self.test_clip_keys:
            raise ValueError("transport fold needs held-out target clips")
        if not self.train_clip_keys:
            raise ValueError("transport fold needs cross-camera training clips")
        if not self.same_camera_train_clip_keys:
            raise ValueError("transport fold needs same-camera training clips")
        if set(self.train_clip_keys) & set(self.test_clip_keys):
            raise ValueError("cross-camera training and test clips overlap")
        if set(self.same_camera_train_clip_keys) & set(self.test_clip_keys):
            raise ValueError("same-camera training and test clips overlap")
        if len(set(self.train_clip_keys)) != len(self.train_clip_keys):
            raise ValueError("cross-camera training clip keys must be unique")
        if len(set(self.same_camera_train_clip_keys)) != len(self.same_camera_train_clip_keys):
            raise ValueError("same-camera training clip keys must be unique")
        if len(set(self.test_clip_keys)) != len(self.test_clip_keys):
            raise ValueError("test clip keys must be unique")


def build_transport_folds(
    clips: Sequence[TransportClip],
    config: TransportConfig = TransportConfig(),
) -> list[TransportFold]:
    """Build both directions for every participant, with camera-disjoint training."""

    rows = list(clips)
    if not rows:
        raise StageError("transport", "cannot build transport folds from no clips")
    keys = [row.clip_key for row in rows]
    if len(set(keys)) != len(keys):
        raise StageError("transport", "duplicate clip key in transport corpus")

    participants = sorted({row.participant_id for row in rows})
    if len(participants) < 2:
        raise StageError("transport", "cross-camera transport needs at least two participants")
    cameras = sorted({row.camera_position for row in rows})
    if len(cameras) != 2:
        raise StageError(
            "transport",
            f"cross-camera transport needs exactly two camera positions; found {cameras}",
        )

    by_camera_participant: dict[tuple[str, str], list[TransportClip]] = {}
    for row in rows:
        by_camera_participant.setdefault((row.camera_position, row.participant_id), []).append(row)

    minimum_training_clips = config.fusion.min_training_clips_for_thresholds
    folds: list[TransportFold] = []
    for test_participant_id in participants:
        for source_camera, target_camera in _camera_pairs():
            test_clips = by_camera_participant.get((target_camera, test_participant_id), [])
            if not test_clips:
                raise StageError(
                    "transport",
                    f"participant {test_participant_id} has no {target_camera} clips",
                )
            train_clips = [
                row
                for row in rows
                if row.participant_id != test_participant_id
                and row.camera_position == source_camera
            ]
            same_camera_train_clips = [
                row
                for row in rows
                if row.participant_id != test_participant_id
                and row.camera_position == target_camera
            ]
            if not train_clips:
                raise StageError(
                    "transport",
                    f"no {source_camera} training clips for held-out "
                    f"participant {test_participant_id}",
                )
            if not same_camera_train_clips:
                raise StageError(
                    "transport",
                    f"no {target_camera} same-camera training clips for held-out "
                    f"participant {test_participant_id}",
                )
            if len(train_clips) < minimum_training_clips:
                raise StageError(
                    "transport",
                    f"only {len(train_clips)} {source_camera} training clips for held-out "
                    f"participant {test_participant_id}; {minimum_training_clips} are required",
                )
            if len(same_camera_train_clips) < minimum_training_clips:
                raise StageError(
                    "transport",
                    f"only {len(same_camera_train_clips)} {target_camera} same-camera "
                    f"training clips for held-out participant {test_participant_id}; "
                    f"{minimum_training_clips} are required",
                )
            folds.append(
                TransportFold(
                    source_camera=source_camera,
                    target_camera=target_camera,
                    test_participant_id=test_participant_id,
                    train_participant_ids=tuple(
                        sorted({row.participant_id for row in train_clips})
                    ),
                    train_clip_keys=tuple(sorted(row.clip_key for row in train_clips)),
                    same_camera_train_participant_ids=tuple(
                        sorted({row.participant_id for row in same_camera_train_clips})
                    ),
                    same_camera_train_clip_keys=tuple(
                        sorted(row.clip_key for row in same_camera_train_clips)
                    ),
                    test_clip_keys=tuple(sorted(row.clip_key for row in test_clips)),
                )
            )

    if not folds:
        raise StageError("transport", "no transport folds were constructed")
    return folds


def build_transport_clips(
    predictions: Sequence[ReliabilityPrediction],
    fusion_payload: Mapping[str, Any],
) -> tuple[tuple[TransportClip, ...], list[str]]:
    """Join the reliability features to the aggregated fusion signals.

    Clips without the complete three-model set are returned as excluded keys.
    They cannot execute the full scheme, so they are never silently reduced to a
    single-model cadence.
    """

    by_clip: dict[str, list[ReliabilityPrediction]] = {}
    for prediction in predictions:
        by_clip.setdefault(prediction.clip_key, []).append(prediction)

    rows = fusion_payload.get("clips")
    if not isinstance(rows, (list, tuple)):
        raise StageError("transport", "fusion artefact has no clips list")

    clips: list[TransportClip] = []
    excluded: list[str] = []
    for row in rows:
        try:
            data = dict(row)
            clip_key = str(data["clip_key"])
            participant_id = str(data["participant_id"])
            models = tuple(str(model) for model in data["models"])
            cadences = tuple(float(value) for value in data["cadence_steps_min"])
            sigmas = tuple(float(value) for value in data["sigma_hat_steps_min"])
            common_mode = CommonModeSignals(**dict(data["common_mode"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError("transport", f"malformed fusion clip row: {exc}") from exc

        if len(models) != len(MODEL_ORDER) or set(models) != set(MODEL_ORDER):
            excluded.append(clip_key)
            continue
        parts = clip_key.split("|")
        if len(parts) != 4:
            raise StageError("transport", f"cannot parse camera from clip key {clip_key}")
        key_participant, camera_position, walking_direction, _trial = parts
        if key_participant != participant_id:
            raise StageError("transport", f"clip key participant mismatch for {clip_key}")

        clip_predictions = by_clip.get(clip_key)
        if clip_predictions is None:
            raise StageError("transport", f"no reliability predictions for {clip_key}")
        if len(clip_predictions) != len(MODEL_ORDER):
            raise StageError("transport", f"incomplete reliability rows for {clip_key}")
        if {item.model for item in clip_predictions} != set(MODEL_ORDER):
            raise StageError("transport", f"reliability models do not match for {clip_key}")
        reference = clip_predictions[0].reference_cadence_steps_min
        if any(
            not math.isclose(
                item.reference_cadence_steps_min,
                reference,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            for item in clip_predictions
        ):
            raise StageError("transport", f"inconsistent reference cadence for {clip_key}")

        by_model = {item.model: item for item in clip_predictions}
        for model, cadence, sigma in zip(models, cadences, sigmas, strict=True):
            prediction = by_model[model]
            if not math.isclose(
                prediction.cadence_steps_min,
                cadence,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise StageError("transport", f"cadence mismatch for {clip_key} / {model}")
            if not math.isclose(
                prediction.sigma_hat_steps_min,
                sigma,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise StageError("transport", f"sigma mismatch for {clip_key} / {model}")

        clips.append(
            TransportClip(
                clip_key=clip_key,
                participant_id=participant_id,
                camera_position=camera_position,
                walking_direction=walking_direction,
                reference_cadence_steps_min=reference,
                features=tuple(by_model[model].features for model in MODEL_ORDER),
                common_mode=common_mode,
            )
        )

    return tuple(sorted(clips, key=lambda row: row.clip_key)), sorted(excluded)


@dataclass(frozen=True)
class TransportClipResult:
    """One fused clip from either the transport arm or the LOSO baseline."""

    arm: TransportArm
    clip_key: str
    participant_id: str
    source_camera: str
    target_camera: str
    camera_position: str
    walking_direction: str
    reference_cadence_steps_min: float
    fused_cadence_steps_min: float
    abs_error_steps_min: float
    predicted_error_steps_min: float
    ess: float
    flags: tuple[str, ...]
    common_mode_worst_signals: tuple[str, ...]
    retained: bool | None
    abstention_reason: AbstentionReason | None

    def __post_init__(self) -> None:
        if self.arm not in ("cross_camera", "same_camera"):
            raise ValueError(f"unknown transport arm: {self.arm}")
        if self.source_camera == self.target_camera:
            raise ValueError("source and target cameras must differ")
        for name, value in (
            ("reference cadence", self.reference_cadence_steps_min),
            ("fused cadence", self.fused_cadence_steps_min),
            ("absolute error", self.abs_error_steps_min),
            ("predicted error", self.predicted_error_steps_min),
            ("effective sample size", self.ess),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.reference_cadence_steps_min <= 0.0:
            raise ValueError("reference cadence must be positive")
        if self.abs_error_steps_min < 0.0 or self.predicted_error_steps_min < 0.0:
            raise ValueError("errors must be non-negative")
        if self.ess < 1.0 - 1e-9:
            raise ValueError("effective sample size must be at least 1")
        if self.abstention_reason not in (
            None,
            "ess_below_minimum",
            "common_mode_risk",
            "ess_and_common_mode",
            "coverage_rank",
        ):
            raise ValueError(f"unknown abstention reason: {self.abstention_reason}")
        if self.arm == "same_camera" and (
            self.retained is not None or self.abstention_reason is not None
        ):
            raise ValueError("same-camera baseline clips do not carry coverage decisions")
        if self.retained is True and self.abstention_reason is not None:
            raise ValueError("a retained clip cannot have an abstention reason")
        if self.retained is False and self.abstention_reason is None:
            raise ValueError("a non-retained clip needs an abstention reason")


@dataclass(frozen=True)
class TransportFoldResult:
    """Cross-camera and same-camera errors for one held-out participant."""

    source_camera: str
    target_camera: str
    test_participant_id: str
    train_participant_ids: tuple[str, ...]
    same_camera_train_participant_ids: tuple[str, ...]
    train_clip_keys: tuple[str, ...]
    same_camera_train_clip_keys: tuple[str, ...]
    test_clip_keys: tuple[str, ...]
    n_train_clips: int
    n_test_clips: int
    cross_camera_mae_steps_min: float
    same_camera_mae_steps_min: float
    delta_mae_steps_min: float
    cross_clip_keys: tuple[str, ...]
    same_camera_clip_keys: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.n_train_clips < 1 or self.n_test_clips < 1:
            raise ValueError("transport fold needs training and test clips")
        if self.test_participant_id in self.train_participant_ids:
            raise ValueError("test participant appears in the cross-camera training set")
        if self.test_participant_id in self.same_camera_train_participant_ids:
            raise ValueError("test participant appears in the same-camera training set")
        if set(self.train_clip_keys) & set(self.test_clip_keys):
            raise ValueError("cross-camera training and test clips overlap")
        if set(self.same_camera_train_clip_keys) & set(self.test_clip_keys):
            raise ValueError("same-camera training and test clips overlap")
        if not math.isfinite(self.cross_camera_mae_steps_min) or not math.isfinite(
            self.same_camera_mae_steps_min
        ):
            raise ValueError("fold errors must be finite")
        if self.cross_camera_mae_steps_min < 0.0 or self.same_camera_mae_steps_min < 0.0:
            raise ValueError("fold errors must be non-negative")
        if not math.isclose(
            self.delta_mae_steps_min,
            self.cross_camera_mae_steps_min - self.same_camera_mae_steps_min,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("delta MAE does not match the two arms")


@dataclass(frozen=True)
class TransportParticipantResult:
    """One participant's pooled cross-camera and same-camera errors."""

    participant_id: str
    n_target_clips: int
    n_directions: int
    cross_camera_mae_steps_min: float
    same_camera_mae_steps_min: float
    delta_mae_steps_min: float

    def __post_init__(self) -> None:
        if self.n_target_clips < 1 or self.n_directions < 1:
            raise ValueError("participant result needs at least one target clip and direction")
        if not math.isclose(
            self.delta_mae_steps_min,
            self.cross_camera_mae_steps_min - self.same_camera_mae_steps_min,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("participant delta MAE does not match the two arms")


@dataclass(frozen=True)
class TransportSpearmanCheck:
    """T1: does the reliability ranking survive the camera shift?"""

    check: str
    status: TransportSpearmanStatus
    spearman_rho: float | None
    within_subject_spearman_rho: float | None
    ci_low: float | None
    ci_high: float | None
    n_clips: int
    n_participants: int
    threshold: float
    n_bootstrap_valid: int


@dataclass(frozen=True)
class TransportCoverageCheck:
    """T2: does the abstention rule still reach the 80% target?

    ``status`` is ``reached`` when the pre-registered ``floor(0.8 * n)`` clip
    target is met and at least ``t2_min_participants`` participants survive the
    subject-retention rule. ``actual_coverage`` is reported separately because
    integer clip counts can sit just below 80% (for example 35/44).
    """

    check: str
    status: TransportCoverageStatus
    target_coverage: float
    target_retained: int
    n_clips: int
    n_retained: int
    actual_coverage: float
    n_retained_participants: int
    n_primary_participants: int
    n_participants: int
    coverage_shortfall: bool
    ess_excluded: int
    common_mode_excluded: int
    both_excluded: int
    rank_excluded: int


@dataclass(frozen=True)
class TransportDeltaCheck:
    """T3: descriptive cross-camera minus same-camera participant MAE."""

    check: str
    status: TransportDeltaStatus
    median_delta_mae_steps_min: float | None
    ci_low_steps_min: float | None
    ci_high_steps_min: float | None
    n_participants: int
    n_positive: int
    n_negative: int
    n_zero: int


@dataclass(frozen=True)
class TransportReport:
    """Complete cross-camera transport result."""

    run_id: str
    folds: tuple[TransportFoldResult, ...]
    clips: tuple[TransportClipResult, ...]
    participants: tuple[TransportParticipantResult, ...]
    coverage: CoverageSelection
    t1: TransportSpearmanCheck
    t1_by_direction: tuple[TransportSpearmanCheck, ...]
    t2: TransportCoverageCheck
    t2_by_direction: tuple[TransportCoverageCheck, ...]
    t3: TransportDeltaCheck
    t3_by_direction: tuple[TransportDeltaCheck, ...]
    direction_counts: Mapping[str, Mapping[str, int]]
    design_warnings: tuple[str, ...]
    overall_status: OverallTransportStatus
    config: TransportConfig

    @property
    def n_clips(self) -> int:
        return len({row.clip_key for row in self.clips})

    @property
    def n_participants(self) -> int:
        return len(self.participants)


def classify_transport_spearman(
    estimate: float | None,
    ci_low: float | None,
    ci_high: float | None,
    threshold: float,
) -> TransportSpearmanStatus:
    """Apply the pre-registered T1 decision rule."""

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be within [0, 1]")
    if estimate is None or ci_low is None or ci_high is None:
        return "not_estimable"
    if estimate >= threshold and ci_low > 0.0:
        return "supported"
    if ci_high < threshold:
        return "not_supported"
    return "inconclusive"


def evaluate_transport(
    clips: Sequence[TransportClip],
    run_id: str,
    config: TransportConfig = TransportConfig(),
) -> TransportReport:
    """Run both transport directions, the same-camera baseline, and T1-T3."""

    rows = list(clips)
    if not rows:
        raise StageError("transport", "cannot evaluate transport without clips")
    reference = _validate_corpus(rows)
    by_key = {row.clip_key: row for row in rows}
    folds = build_transport_folds(rows, config)

    fold_results: list[TransportFoldResult] = []
    cross_fusions: list[ClipFusion] = []
    cross_rows: list[TransportClipResult] = []
    same_rows: list[TransportClipResult] = []

    for fold in folds:
        train_cross = [by_key[key] for key in fold.train_clip_keys]
        train_same = [by_key[key] for key in fold.same_camera_train_clip_keys]
        test_clips = [by_key[key] for key in fold.test_clip_keys]

        cross = _run_arm(train_cross, test_clips, reference, config)
        same = _run_arm(train_same, test_clips, reference, config)
        cross_fusions.extend(cross)

        fold_cross_rows = [
            _clip_result("cross_camera", fused, by_key[fused.clip_key], fold) for fused in cross
        ]
        fold_same_rows = [
            _clip_result("same_camera", fused, by_key[fused.clip_key], fold) for fused in same
        ]
        cross_rows.extend(fold_cross_rows)
        same_rows.extend(fold_same_rows)
        cross_mae = subject_abs_error_steps_min(fold_cross_rows)
        same_mae = subject_abs_error_steps_min(fold_same_rows)
        fold_results.append(
            TransportFoldResult(
                source_camera=fold.source_camera,
                target_camera=fold.target_camera,
                test_participant_id=fold.test_participant_id,
                train_participant_ids=fold.train_participant_ids,
                same_camera_train_participant_ids=fold.same_camera_train_participant_ids,
                train_clip_keys=fold.train_clip_keys,
                same_camera_train_clip_keys=fold.same_camera_train_clip_keys,
                test_clip_keys=fold.test_clip_keys,
                n_train_clips=len(train_cross),
                n_test_clips=len(test_clips),
                cross_camera_mae_steps_min=cross_mae,
                same_camera_mae_steps_min=same_mae,
                delta_mae_steps_min=cross_mae - same_mae,
                cross_clip_keys=tuple(row.clip_key for row in fold_cross_rows),
                same_camera_clip_keys=tuple(row.clip_key for row in fold_same_rows),
            )
        )

    coverage = select_coverage(cross_fusions, config.fusion)
    cross_rows = [_with_coverage(row, coverage) for row in cross_rows]
    all_clip_rows = tuple(sorted(cross_rows + same_rows, key=lambda row: (row.clip_key, row.arm)))

    participants = _participant_results(fold_results)
    directions = _directions(rows)
    t1 = t1_check(cross_rows, config)
    t1_by_direction = tuple(
        t1_check(
            [
                row
                for row in cross_rows
                if row.source_camera == source and row.target_camera == target
            ],
            config,
            check=f"T1 {source}->{target}",
        )
        for source, target in directions
    )
    t2 = t2_check(cross_rows, coverage, config)
    t2_by_direction = tuple(
        t2_check(
            [
                row
                for row in cross_rows
                if row.source_camera == source and row.target_camera == target
            ],
            select_coverage(
                [
                    fused
                    for fused in cross_fusions
                    if _fusion_direction(fused.clip_key, by_key) == (source, target)
                ],
                config.fusion,
            ),
            config,
            check=f"T2 {source}->{target}",
        )
        for source, target in directions
    )
    t3 = t3_check(participants, config)
    t3_by_direction = tuple(
        t3_check(
            [
                TransportParticipantResult(
                    participant_id=fold.test_participant_id,
                    n_target_clips=fold.n_test_clips,
                    n_directions=1,
                    cross_camera_mae_steps_min=fold.cross_camera_mae_steps_min,
                    same_camera_mae_steps_min=fold.same_camera_mae_steps_min,
                    delta_mae_steps_min=fold.delta_mae_steps_min,
                )
                for fold in fold_results
                if fold.source_camera == source and fold.target_camera == target
            ],
            config,
            check=f"T3 {source}->{target}",
        )
        for source, target in directions
    )
    direction_counts = _direction_counts(rows)
    design_warnings = _design_warnings(rows)

    return TransportReport(
        run_id=run_id,
        folds=tuple(fold_results),
        clips=all_clip_rows,
        participants=participants,
        coverage=coverage,
        t1=t1,
        t1_by_direction=t1_by_direction,
        t2=t2,
        t2_by_direction=t2_by_direction,
        t3=t3,
        t3_by_direction=t3_by_direction,
        direction_counts=direction_counts,
        design_warnings=design_warnings,
        overall_status=_overall_status(t1, t2),
        config=config,
    )


def _validate_corpus(clips: Sequence[TransportClip]) -> dict[str, float]:
    """Reject an ambiguous corpus and return one reference per participant."""

    keys = [row.clip_key for row in clips]
    if len(set(keys)) != len(keys):
        raise StageError("transport", "duplicate clip key in transport corpus")
    references: dict[str, float] = {}
    for row in clips:
        previous = references.get(row.participant_id)
        if previous is None:
            references[row.participant_id] = row.reference_cadence_steps_min
        elif not math.isclose(
            previous,
            row.reference_cadence_steps_min,
            rel_tol=0.0,
            abs_tol=1e-9,
        ):
            raise StageError(
                "transport",
                f"participant {row.participant_id} has inconsistent reference cadence",
            )
    return references


def _directions(clips: Sequence[TransportClip]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (source, target)
        for source, target in _camera_pairs()
        if any(row.camera_position == target for row in clips)
    )


def _opposite_camera(camera: str) -> str:
    if camera == CAMERA_POSITIONS[0]:
        return CAMERA_POSITIONS[1]
    if camera == CAMERA_POSITIONS[1]:
        return CAMERA_POSITIONS[0]
    raise StageError("transport", f"unknown camera position: {camera}")


def _fusion_direction(
    clip_key: str,
    by_key: Mapping[str, TransportClip],
) -> tuple[str, str]:
    """Recover the transport direction that produced a fused target clip."""

    clip = by_key.get(clip_key)
    if clip is None:
        raise StageError("transport", f"fused clip {clip_key} is not in the corpus")
    return _opposite_camera(clip.camera_position), clip.camera_position


def _direction_counts(
    clips: Sequence[TransportClip],
) -> dict[str, dict[str, int]]:
    """Walking-direction composition of each transport direction."""

    counts: dict[str, dict[str, int]] = {}
    for row in clips:
        direction = f"{_opposite_camera(row.camera_position)}->{row.camera_position}"
        bucket = counts.setdefault(direction, {})
        bucket[row.walking_direction] = bucket.get(row.walking_direction, 0) + 1
    return {direction: dict(sorted(bucket.items())) for direction, bucket in sorted(counts.items())}


def _design_warnings(clips: Sequence[TransportClip]) -> tuple[str, ...]:
    """Flag target-camera cells or direction confounds that weaken inference.

    The pre-registered rule is to report descriptives only when a target-camera
    cell has fewer than two clips for a participant or walking direction is
    confounded with camera position. A direction counts as confounded when a
    camera has fewer than two clips in a direction observed elsewhere, so a
    near-empty cell cannot masquerade as a balanced design. The warnings are
    reported beside the pre-registered T1/T2 statuses instead of silently
    changing their formulas.
    """

    warnings: list[str] = []
    cell_sizes: dict[tuple[str, str], int] = {}
    for row in clips:
        key = (row.participant_id, row.camera_position)
        cell_sizes[key] = cell_sizes.get(key, 0) + 1
    for (participant_id, camera), count in sorted(cell_sizes.items()):
        if count < 2:
            warnings.append(
                f"target_camera_cell_too_small: {participant_id} {camera} has {count} clip(s)"
            )

    global_directions = {row.walking_direction for row in clips}
    for camera in sorted({row.camera_position for row in clips}):
        camera_counts = {
            direction: sum(
                1
                for row in clips
                if row.camera_position == camera and row.walking_direction == direction
            )
            for direction in global_directions
        }
        thin = sorted(direction for direction, count in camera_counts.items() if count < 2)
        if thin:
            warnings.append(
                f"direction_confounded: {camera} camera has fewer than two clips for "
                + ", ".join(thin)
            )
    return tuple(warnings)


def _run_arm(
    train_clips: Sequence[TransportClip],
    test_clips: Sequence[TransportClip],
    reference: Mapping[str, float],
    config: TransportConfig,
) -> tuple[ClipFusion, ...]:
    train_features = [feature for clip in train_clips for feature in clip.features]
    test_features = [feature for clip in test_clips for feature in clip.features]
    predictions = fit_predict(
        train_features,
        test_features,
        reference,
        config.reliability,
    )
    by_clip: dict[str, list[ReliabilityPrediction]] = {}
    for row in predictions:
        by_clip.setdefault(row.clip_key, []).append(row)
    thresholds = fit_common_mode_thresholds(
        [clip.common_mode for clip in train_clips],
        config.fusion,
    )
    fused: list[ClipFusion] = []
    for clip in sorted(test_clips, key=lambda row: row.clip_key):
        clip_predictions = by_clip.get(clip.clip_key)
        if clip_predictions is None:
            raise StageError("transport", f"no prediction produced for clip {clip.clip_key}")
        fused.append(
            fuse_clip_from_signals(
                clip_predictions,
                clip.common_mode,
                thresholds,
                config.fusion,
            )
        )
    return tuple(fused)


def _clip_result(
    arm: TransportArm,
    fused: ClipFusion,
    clip: TransportClip,
    fold: TransportFold,
) -> TransportClipResult:
    return TransportClipResult(
        arm=arm,
        clip_key=fused.clip_key,
        participant_id=fused.participant_id,
        source_camera=fold.source_camera,
        target_camera=fold.target_camera,
        camera_position=clip.camera_position,
        walking_direction=clip.walking_direction,
        reference_cadence_steps_min=clip.reference_cadence_steps_min,
        fused_cadence_steps_min=fused.fused_cadence_steps_min,
        abs_error_steps_min=abs(fused.fused_cadence_steps_min - clip.reference_cadence_steps_min),
        predicted_error_steps_min=fused.predicted_error_steps_min,
        ess=fused.ess,
        flags=fused.flags,
        common_mode_worst_signals=fused.common_mode_worst_signals,
        retained=None,
        abstention_reason=None,
    )


def _with_coverage(
    row: TransportClipResult,
    coverage: CoverageSelection,
) -> TransportClipResult:
    """Attach the shared coverage decision and its single primary reason."""

    if row.arm != "cross_camera":
        raise StageError("transport", "coverage applies only to the cross-camera arm")
    retained = row.clip_key in set(coverage.retained_clip_keys)
    ess_excluded = row.clip_key in set(coverage.ess_excluded_clip_keys)
    common_mode_excluded = row.clip_key in set(coverage.common_mode_excluded_clip_keys)
    if retained:
        reason: AbstentionReason | None = None
    elif ess_excluded and common_mode_excluded:
        reason = "ess_and_common_mode"
    elif ess_excluded:
        reason = "ess_below_minimum"
    elif common_mode_excluded:
        reason = "common_mode_risk"
    else:
        reason = "coverage_rank"
    return replace(row, retained=retained, abstention_reason=reason)


def subject_abs_error_steps_min(rows: Sequence[TransportClipResult]) -> float:
    """Return one participant's mean absolute error in steps per minute.

    The analysis unit is the participant, so this function refuses to average
    rows that span more than one participant. Callers pool directions by
    averaging the per-direction values, never by letting a participant with
    more clips dominate the result.
    """

    if not rows:
        raise StageError("transport", "cannot average an empty clip set")
    participants = {row.participant_id for row in rows}
    if len(participants) != 1:
        raise StageError(
            "transport",
            f"subject-level MAE requires exactly one participant; found {len(participants)}",
        )
    return float(np.mean([row.abs_error_steps_min for row in rows]))


def _participant_results(
    folds: Sequence[TransportFoldResult],
) -> tuple[TransportParticipantResult, ...]:
    """Pool directions by averaging each participant's per-direction MAEs."""

    by_participant: dict[str, list[TransportFoldResult]] = {}
    for fold in folds:
        by_participant.setdefault(fold.test_participant_id, []).append(fold)
    if not by_participant:
        raise StageError("transport", "cannot build participant results without folds")
    results: list[TransportParticipantResult] = []
    for participant_id in sorted(by_participant):
        participant_folds = by_participant[participant_id]
        cross_mae = float(np.mean([fold.cross_camera_mae_steps_min for fold in participant_folds]))
        same_mae = float(np.mean([fold.same_camera_mae_steps_min for fold in participant_folds]))
        target_clip_keys = {key for fold in participant_folds for key in fold.test_clip_keys}
        results.append(
            TransportParticipantResult(
                participant_id=participant_id,
                n_target_clips=len(target_clip_keys),
                n_directions=len(participant_folds),
                cross_camera_mae_steps_min=cross_mae,
                same_camera_mae_steps_min=same_mae,
                delta_mae_steps_min=cross_mae - same_mae,
            )
        )
    return tuple(results)


class RankingRow(Protocol):
    """Minimal clip fields needed by the T1 rank check."""

    clip_key: str
    participant_id: str
    predicted_error_steps_min: float
    abs_error_steps_min: float


class CoverageRow(Protocol):
    """Minimal clip fields needed by the T2 coverage check."""

    clip_key: str
    participant_id: str


def ranking_check(
    rows: Sequence[RankingRow],
    config: TransportConfig,
    *,
    check: str = "T1",
) -> TransportSpearmanCheck:
    """Apply the pre-registered rank check to any transport-like clip rows."""

    selected = list(rows)
    if not selected:
        return TransportSpearmanCheck(
            check=check,
            status="not_estimable",
            spearman_rho=None,
            within_subject_spearman_rho=None,
            ci_low=None,
            ci_high=None,
            n_clips=0,
            n_participants=0,
            threshold=config.t1_min_spearman,
            n_bootstrap_valid=0,
        )
    values = np.asarray([row.predicted_error_steps_min for row in selected], dtype=float)
    targets = np.asarray([row.abs_error_steps_min for row in selected], dtype=float)
    participants = np.asarray([row.participant_id for row in selected], dtype=object)
    estimate = spearman(values, targets)
    within = within_subject_spearman(values, targets, participants)
    ci_low, ci_high, n_valid = _cluster_bootstrap_spearman(selected, config)
    return TransportSpearmanCheck(
        check=check,
        status=classify_transport_spearman(
            estimate,
            ci_low,
            ci_high,
            config.t1_min_spearman,
        ),
        spearman_rho=estimate,
        within_subject_spearman_rho=within,
        ci_low=ci_low,
        ci_high=ci_high,
        n_clips=len(selected),
        n_participants=len(set(participants.tolist())),
        threshold=config.t1_min_spearman,
        n_bootstrap_valid=n_valid,
    )


def coverage_check(
    rows: Sequence[CoverageRow],
    coverage: CoverageSelection,
    config: TransportConfig,
    *,
    check: str = "T2",
) -> TransportCoverageCheck:
    """Apply the pre-registered coverage check to any transport-like clip rows."""

    selected = list(rows)
    if coverage.n_clips != len(selected):
        raise StageError("transport", "coverage plan does not match the clip count")
    retained_keys = set(coverage.retained_clip_keys)
    primary_keys = set(coverage.primary_clip_keys)
    retained_participants = {
        row.participant_id for row in selected if row.clip_key in retained_keys
    }
    primary_participants = {row.participant_id for row in selected if row.clip_key in primary_keys}
    ess_excluded = set(coverage.ess_excluded_clip_keys)
    common_mode_excluded = set(coverage.common_mode_excluded_clip_keys)
    rank_excluded = max(0, coverage.n_eligible - len(retained_keys))
    reached = (
        not coverage.coverage_shortfall and len(primary_participants) >= config.t2_min_participants
    )
    return TransportCoverageCheck(
        check=check,
        status="reached" if reached else "not_estimable",
        target_coverage=config.t2_coverage,
        target_retained=coverage.target_retained,
        n_clips=len(selected),
        n_retained=len(retained_keys),
        actual_coverage=coverage.actual_coverage,
        n_retained_participants=len(retained_participants),
        n_primary_participants=len(primary_participants),
        n_participants=len({row.participant_id for row in selected}),
        coverage_shortfall=coverage.coverage_shortfall,
        ess_excluded=len(ess_excluded),
        common_mode_excluded=len(common_mode_excluded),
        both_excluded=len(ess_excluded & common_mode_excluded),
        rank_excluded=rank_excluded,
    )


def t1_check(
    clips: Sequence[TransportClipResult],
    config: TransportConfig,
    *,
    check: str = "T1",
) -> TransportSpearmanCheck:
    return ranking_check(
        [row for row in clips if row.arm == "cross_camera"],
        config,
        check=check,
    )


def _cluster_bootstrap_spearman(
    clips: Sequence[RankingRow],
    config: TransportConfig,
) -> tuple[float | None, float | None, int]:
    participants = sorted({row.participant_id for row in clips})
    if len(participants) < 2:
        return None, None, 0
    grouped: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for participant_id in participants:
        rows = [row for row in clips if row.participant_id == participant_id]
        grouped[participant_id] = (
            np.asarray([row.predicted_error_steps_min for row in rows], dtype=float),
            np.asarray([row.abs_error_steps_min for row in rows], dtype=float),
        )
    rng = np.random.default_rng(config.bootstrap_seed)
    samples: list[float] = []
    for _ in range(config.bootstrap_resamples):
        chosen = rng.choice(participants, size=len(participants), replace=True)
        values = np.concatenate([grouped[participant_id][0] for participant_id in chosen])
        targets = np.concatenate([grouped[participant_id][1] for participant_id in chosen])
        rho = spearman(values, targets)
        if rho is not None:
            samples.append(rho)
    if len(samples) < 2:
        return None, None, len(samples)
    alpha = (1.0 - config.bootstrap_confidence) / 2.0
    return (
        float(np.quantile(samples, alpha)),
        float(np.quantile(samples, 1.0 - alpha)),
        len(samples),
    )


def t2_check(
    clips: Sequence[TransportClipResult],
    coverage: CoverageSelection,
    config: TransportConfig,
    *,
    check: str = "T2",
) -> TransportCoverageCheck:
    cross = [row for row in clips if row.arm == "cross_camera"]
    if coverage.n_clips != len(cross):
        raise StageError("transport", "coverage plan does not match the cross-camera clip count")
    return coverage_check(cross, coverage, config, check=check)


def t3_check(
    participants: Sequence[TransportParticipantResult],
    config: TransportConfig,
    *,
    check: str = "T3",
) -> TransportDeltaCheck:
    if not participants:
        return TransportDeltaCheck(
            check=check,
            status="not_estimable",
            median_delta_mae_steps_min=None,
            ci_low_steps_min=None,
            ci_high_steps_min=None,
            n_participants=0,
            n_positive=0,
            n_negative=0,
            n_zero=0,
        )
    deltas = np.asarray([row.delta_mae_steps_min for row in participants], dtype=float)
    ci_low, ci_high = _bootstrap_median(deltas, config)
    tolerance = 1e-12
    n_positive = int(np.sum(deltas > tolerance))
    n_negative = int(np.sum(deltas < -tolerance))
    return TransportDeltaCheck(
        check=check,
        status="descriptive",
        median_delta_mae_steps_min=float(np.median(deltas)),
        ci_low_steps_min=ci_low,
        ci_high_steps_min=ci_high,
        n_participants=len(deltas),
        n_positive=n_positive,
        n_negative=n_negative,
        n_zero=len(deltas) - n_positive - n_negative,
    )


def _bootstrap_median(
    values: np.ndarray,
    config: TransportConfig,
) -> tuple[float | None, float | None]:
    if values.size < 2:
        return None, None
    rng = np.random.default_rng(config.bootstrap_seed)
    samples = np.asarray(
        [
            np.median(rng.choice(values, size=values.size, replace=True))
            for _ in range(config.bootstrap_resamples)
        ],
        dtype=float,
    )
    alpha = (1.0 - config.bootstrap_confidence) / 2.0
    return (
        float(np.quantile(samples, alpha)),
        float(np.quantile(samples, 1.0 - alpha)),
    )


def _overall_status(
    t1: TransportSpearmanCheck,
    t2: TransportCoverageCheck,
) -> OverallTransportStatus:
    """Apply the pre-registered overall rule verbatim."""

    if t1.status == "supported" and t2.status == "reached":
        return "transport_supported"
    if t1.status == "supported":
        return "ranking_only"
    if t1.status == "not_supported":
        return "not_supported"
    return "inconclusive"
