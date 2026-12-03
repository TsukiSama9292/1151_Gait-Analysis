"""Dataset-agnostic external contract and fail-closed transport harness.

The harness tests the *whole* cadence-trust scheme on a dataset that was not
used to build it: reliability fitting, P2 fusion weights, ESS abstention, and
common-mode risk flags. It deliberately does not know about TOAGA camera names
or the three TOAGA model names. An adapter supplies participant-level clips
with at least two pose models (three preferred) or a source video plus a pose
runner. A clip with fewer than two models is never reduced to a single-model
transport: if no clip can execute the full scheme, the harness returns
``not_testable`` with no fusion, ESS, common-mode, or transport numbers.

The split is leave-one-participant-out. Every fold fits the reliability model
and the common-mode thresholds on the other participants only, applies the
frozen fusion and abstention rules, and reports participant-level accuracy,
coverage, false-confidence, calibration, and T1/T2. No parameter is tuned on
the external data.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from .errors import StageError
from .evaluation import CalibrationReport, calibration_report
from .events import EventConfig
from .fusion import (
    COMMON_MODE_JOINTS,
    COMMON_MODE_RISK_FLAG,
    ClipFusion,
    CommonModeObservation,
    CommonModeSignals,
    CommonModeThresholds,
    CoverageSelection,
    FusionConfig,
    aggregate_common_mode,
    fit_common_mode_thresholds,
    fuse_clip_from_signals,
    pose_common_mode_signals,
    select_coverage,
)
from .pose import AnkleTrack, PoseSequence
from .reliability import (
    FLAG_ACF_UNAVAILABLE,
    FLAG_CONFIDENCE_UNAVAILABLE,
    FLAG_SINGLE_MODEL,
    ReliabilityFeatures,
    ReliabilityPrediction,
    fit_predict,
)
from .transport import (
    AbstentionReason,
    TransportConfig,
    TransportCoverageCheck,
    TransportSpearmanCheck,
    coverage_check,
    ranking_check,
)

CONTRACT_VERSION = "1.0"
EXTERNAL_VIEWS = ("sagittal", "frontal", "oblique", "unknown")
ACF_FALLBACK_FLAG = "acf_fallback"

ExternalStatus = Literal["tested", "not_testable"]
ExternalOverallStatus = Literal[
    "test_supported",
    "ranking_only",
    "not_supported",
    "inconclusive",
    "not_testable",
]


@runtime_checkable
class ExternalDatasetAdapter(Protocol):
    """Minimal adapter contract: load a typed dataset and name its inputs."""

    def load(self) -> ExternalDataset: ...

    def source_paths(self) -> Sequence[Path]: ...


@runtime_checkable
class ExternalPoseRunner(Protocol):
    """Optional seam for turning source video into at least two model tracks."""

    def run(self, clip: ExternalClip) -> tuple[ExternalPoseTrack, ...]: ...


@dataclass(frozen=True)
class ExternalJointTrack:
    """One joint's pixel coordinates and per-frame confidence."""

    x_px: tuple[float, ...]
    y_px: tuple[float, ...]
    confidence: tuple[float, ...]

    def __post_init__(self) -> None:
        lengths = {len(self.x_px), len(self.y_px), len(self.confidence)}
        if len(lengths) != 1:
            raise ValueError("joint track x, y, and confidence lengths must match")
        if len(self.x_px) < 2:
            raise ValueError("joint track needs at least two frames")
        for name, values in (
            ("x_px", self.x_px),
            ("y_px", self.y_px),
            ("confidence", self.confidence),
        ):
            if not all(math.isfinite(value) or math.isnan(value) for value in values):
                raise ValueError(f"joint track {name} contains a non-finite value")
        if any(math.isfinite(value) and value < 0.0 for value in self.confidence):
            raise ValueError("joint track confidence must be non-negative")
        finite_keypoints = sum(
            math.isfinite(x) and math.isfinite(y) for x, y in zip(self.x_px, self.y_px, strict=True)
        )
        if finite_keypoints < 2:
            raise ValueError("joint track needs at least two finite keypoints")


@dataclass(frozen=True)
class ExternalPoseTrack:
    """One pose model's cadence and pose observations for one clip."""

    model: str
    cadence_steps_min: float
    timestamps_s: tuple[float, ...]
    joints: Mapping[str, ExternalJointTrack]
    acf_peak: float | None = None

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("pose model name must not be empty")
        if not math.isfinite(self.cadence_steps_min) or self.cadence_steps_min <= 0.0:
            raise ValueError("pose model cadence must be finite and positive")
        if len(self.timestamps_s) < 2:
            raise ValueError("pose track needs at least two timestamps")
        if not all(math.isfinite(value) for value in self.timestamps_s):
            raise ValueError("pose track timestamps must be finite")
        if any(
            later <= earlier
            for earlier, later in zip(self.timestamps_s, self.timestamps_s[1:], strict=False)
        ):
            raise ValueError("pose track timestamps must be strictly increasing")
        missing = [joint for joint in COMMON_MODE_JOINTS if joint not in self.joints]
        if missing:
            raise ValueError(f"pose track is missing joints: {missing}")
        for joint in COMMON_MODE_JOINTS:
            track = self.joints[joint]
            if len(track.x_px) != len(self.timestamps_s):
                raise ValueError(
                    f"joint {joint} keypoint length does not match the timestamp length"
                )
        if self.acf_peak is not None and (
            not math.isfinite(self.acf_peak) or not -1.0 <= self.acf_peak <= 1.0
        ):
            raise ValueError("pose track acf_peak must be finite and within [-1, 1] when present")


@dataclass(frozen=True)
class ExternalClip:
    """One external clip with its reference cadence and model observations."""

    clip_id: str
    clip_key: str
    participant_id: str
    reference_cadence_steps_min: float
    fps: float
    view: str
    models: tuple[ExternalPoseTrack, ...]
    source_video: str | None = None
    sharpness_laplacian_variance: float | None = None

    def __post_init__(self) -> None:
        if not self.clip_id:
            raise ValueError("clip_id must not be empty")
        if not self.clip_key:
            raise ValueError("clip_key must not be empty")
        if not self.participant_id:
            raise ValueError("participant_id must not be empty")
        if (
            not math.isfinite(self.reference_cadence_steps_min)
            or self.reference_cadence_steps_min <= 0.0
        ):
            raise ValueError("reference cadence must be finite and positive")
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError("fps must be finite and positive")
        if self.view not in EXTERNAL_VIEWS:
            raise ValueError(f"unknown external view: {self.view}")
        if self.source_video is not None and not self.source_video.strip():
            raise ValueError("source_video must be non-empty when present")
        if not self.models and not self.source_video:
            raise ValueError("external clip needs at least one pose model or a source video")
        names = [track.model for track in self.models]
        if len(set(names)) != len(names):
            raise ValueError("external clip has duplicate pose models")
        if self.sharpness_laplacian_variance is not None and (
            not math.isfinite(self.sharpness_laplacian_variance)
            or self.sharpness_laplacian_variance < 0.0
        ):
            raise ValueError("sharpness must be finite and non-negative")


@dataclass(frozen=True)
class ExternalDataset:
    """A typed external dataset plus the provenance the manifest records."""

    dataset_id: str
    reference_system: str
    clips: tuple[ExternalClip, ...]
    pose_runner: ExternalPoseRunner | None = None
    adapter_name: str = ""
    is_synthetic: bool = False
    contract_version: str = CONTRACT_VERSION
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.dataset_id:
            raise ValueError("dataset_id must not be empty")
        if not self.reference_system:
            raise ValueError("reference_system must not be empty")
        if not self.clips:
            raise StageError("transport", "external dataset has no clips")
        clip_keys = [clip.clip_key for clip in self.clips]
        if len(set(clip_keys)) != len(clip_keys):
            raise StageError("transport", "external dataset has a duplicate clip key")
        clip_ids = [clip.clip_id for clip in self.clips]
        if len(set(clip_ids)) != len(clip_ids):
            raise StageError("transport", "external dataset has a duplicate clip id")
        if self.contract_version != CONTRACT_VERSION:
            raise StageError(
                "transport",
                f"unsupported external contract version: {self.contract_version}; "
                f"this harness accepts {CONTRACT_VERSION}",
            )

    @property
    def participant_ids(self) -> tuple[str, ...]:
        return tuple(sorted({clip.participant_id for clip in self.clips}))

    @property
    def models(self) -> tuple[str, ...]:
        return tuple(sorted({track.model for clip in self.clips for track in clip.models}))

    @property
    def n_models(self) -> int:
        return len(self.models)


@dataclass(frozen=True)
class ExternalValidationIssue:
    code: str
    message: str
    clip_key: str | None = None
    field: str | None = None


@dataclass(frozen=True)
class ExternalValidationResult:
    errors: tuple[ExternalValidationIssue, ...] = ()
    warnings: tuple[ExternalValidationIssue, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_external_dataset(
    dataset: ExternalDataset,
    *,
    min_models: int = 2,
) -> ExternalValidationResult:
    """Check cross-clip readiness without inventing computed results."""

    if min_models < 2:
        raise ValueError("min_models must be at least 2")
    errors: list[ExternalValidationIssue] = []
    warnings: list[ExternalValidationIssue] = []
    if not dataset.clips:
        errors.append(ExternalValidationIssue("no_clips", "external dataset has no clips"))
    keys = [clip.clip_key for clip in dataset.clips]
    if len(set(keys)) != len(keys):
        errors.append(
            ExternalValidationIssue("duplicate_clip_key", "duplicate clip key in external dataset")
        )
    participants = dataset.participant_ids
    if len(participants) < 2:
        warnings.append(
            ExternalValidationIssue(
                "insufficient_participants",
                "participant-level split needs at least two participants",
            )
        )
    models = dataset.models
    runner_can_supply_models = dataset.pose_runner is not None and any(
        clip.source_video is not None for clip in dataset.clips
    )
    if len(models) < min_models and not runner_can_supply_models:
        warnings.append(
            ExternalValidationIssue(
                "insufficient_models",
                f"full scheme needs at least {min_models} pose models",
            )
        )
    views = sorted({clip.view for clip in dataset.clips})
    if len(views) > 1:
        warnings.append(
            ExternalValidationIssue(
                "mixed_views",
                "external dataset mixes camera views: " + ", ".join(views),
            )
        )
    for clip in dataset.clips:
        if not clip.models and clip.source_video is None:
            errors.append(
                ExternalValidationIssue(
                    "missing_models",
                    "clip has no pose models and no source video",
                    clip_key=clip.clip_key,
                    field="models",
                )
            )
        if (
            clip.source_video is not None
            and dataset.pose_runner is None
            and len(clip.models) < min_models
        ):
            warnings.append(
                ExternalValidationIssue(
                    "pose_extraction_unavailable",
                    "clip has source video but no pose runner for the full scheme",
                    clip_key=clip.clip_key,
                    field="pose_runner",
                )
            )
        if clip.source_video is None and len(clip.models) < min_models:
            warnings.append(
                ExternalValidationIssue(
                    "insufficient_models",
                    f"clip has {len(clip.models)} pose model(s); {min_models} are required",
                    clip_key=clip.clip_key,
                    field="models",
                )
            )
        for track in clip.models:
            implied_fps = _implied_frame_rate(track)
            if implied_fps is None:
                continue
            relative_error = abs(implied_fps - clip.fps) / clip.fps
            if relative_error > 0.05:
                warnings.append(
                    ExternalValidationIssue(
                        "timestamp_fps_mismatch",
                        f"model {track.model} timestamps imply {implied_fps:.2f} Hz "
                        f"but the clip declares {clip.fps:.2f} fps",
                        clip_key=clip.clip_key,
                        field="fps",
                    )
                )
        frame_counts = {track.model: len(track.timestamps_s) for track in clip.models}
        if len(set(frame_counts.values())) > 1:
            warnings.append(
                ExternalValidationIssue(
                    "model_frame_count_mismatch",
                    "pose models disagree on frame count: "
                    + ", ".join(
                        f"{model}={count}" for model, count in sorted(frame_counts.items())
                    ),
                    clip_key=clip.clip_key,
                    field="timestamps_s",
                )
            )
        if clip.models and min(frame_counts.values()) < 3:
            warnings.append(
                ExternalValidationIssue(
                    "short_clip",
                    "clip has fewer than three frames; cadence features and the ACF "
                    "fallback cannot be estimated reliably",
                    clip_key=clip.clip_key,
                    field="timestamps_s",
                )
            )
    return ExternalValidationResult(tuple(errors), tuple(warnings))


def _implied_frame_rate(track: ExternalPoseTrack) -> float | None:
    """Frame rate implied by the median timestamp spacing, when available."""

    if len(track.timestamps_s) < 2:
        return None
    spacing = float(np.median(np.diff(np.asarray(track.timestamps_s, dtype=float))))
    if not math.isfinite(spacing) or spacing <= 0.0:
        return None
    return 1.0 / spacing


@dataclass(frozen=True)
class ExternalTransportConfig(TransportConfig):
    """Frozen external-harness settings.

    The T1/T2 gates are inherited unchanged from the cross-camera transport so
    an external run cannot quietly move the pre-registered thresholds.
    """

    calibration_bins: int = 5
    confidence_error_threshold_steps_min: float = 5.0
    min_models: int = 2
    event: EventConfig = field(default_factory=EventConfig)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.calibration_bins < 2:
            raise ValueError("calibration_bins must be at least 2")
        if (
            not math.isfinite(self.confidence_error_threshold_steps_min)
            or self.confidence_error_threshold_steps_min < 0.0
        ):
            raise ValueError("confidence_error_threshold_steps_min must be finite and non-negative")
        if self.min_models < 2:
            raise ValueError("min_models must be at least 2")


@dataclass(frozen=True)
class ExternalModelAccuracy:
    """Clip-level accuracy for one pose model (descriptive, not the endpoint)."""

    model: str
    n_clips: int
    n_participants: int
    mae_steps_min: float
    bias_steps_min: float
    pearson_r: float | None


@dataclass(frozen=True)
class ExternalAccuracy:
    """Participant-level accuracy is the endpoint; clip-level rows are descriptive.

    ``retained_*`` describes the shared selective set before subject-level
    exclusion. ``primary_*`` is the pre-registered primary set after excluding
    subjects retained below the configured minimum; it is not an 80% coverage
    estimate when coverage is short.
    """

    n_clips: int
    n_participants: int
    participant_mae_steps_min: float
    participant_mae_ci_low_steps_min: float | None
    participant_mae_ci_high_steps_min: float | None
    worst_participant_mae_steps_min: float
    clip_mae_steps_min: float
    bias_steps_min: float
    pearson_r: float | None
    retained_n_clips: int
    retained_clip_mae_steps_min: float | None
    primary_participant_mae_steps_min: float | None
    primary_clip_mae_steps_min: float | None
    primary_bias_steps_min: float | None
    primary_n_clips: int
    primary_n_participants: int
    per_model: tuple[ExternalModelAccuracy, ...]


@dataclass(frozen=True)
class ExternalFalseConfidence:
    n_clips: int
    denominator_clips: int
    numerator_clips: int
    rate: float | None
    threshold_steps_min: float
    min_ess: float
    denominator_clip_keys: tuple[str, ...]


@dataclass(frozen=True)
class ExternalFoldResult:
    test_participant_id: str
    train_participant_ids: tuple[str, ...]
    train_clip_keys: tuple[str, ...]
    test_clip_keys: tuple[str, ...]
    n_train_clips: int
    n_test_clips: int
    mae_steps_min: float
    common_mode_thresholds: CommonModeThresholds


@dataclass(frozen=True)
class ExternalClipResult:
    clip_key: str
    participant_id: str
    view: str
    fps: float
    n_frames: int
    models: tuple[str, ...]
    model_cadences_steps_min: tuple[float, ...]
    sigma_hat_steps_min: tuple[float, ...]
    weights: tuple[float, ...]
    missing_rates: tuple[float, ...]
    acf_peaks: tuple[float | None, ...]
    reference_cadence_steps_min: float
    fused_cadence_steps_min: float
    abs_error_steps_min: float
    predicted_error_steps_min: float
    ess: float
    flags: tuple[str, ...]
    common_mode_worst_signals: tuple[str, ...]
    acf_fallback_models: tuple[str, ...]
    retained: bool | None
    abstention_reason: AbstentionReason | None

    def __post_init__(self) -> None:
        lengths = {
            len(self.models),
            len(self.model_cadences_steps_min),
            len(self.sigma_hat_steps_min),
            len(self.weights),
            len(self.missing_rates),
            len(self.acf_peaks),
        }
        if len(lengths) != 1 or not self.models:
            raise ValueError("external clip model, cadence, sigma, and weight lengths must agree")
        if len(set(self.models)) != len(self.models):
            raise ValueError("external clip models must be unique")
        if self.view not in EXTERNAL_VIEWS:
            raise ValueError(f"unknown external view: {self.view}")
        if not math.isfinite(self.fps) or self.fps <= 0.0:
            raise ValueError("external clip fps must be finite and positive")
        if self.n_frames < 2:
            raise ValueError("external clip needs at least two frames")
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in self.missing_rates):
            raise ValueError("external clip missing rates must be within [0, 1]")
        if not all(
            value is None or (math.isfinite(value) and -1.0 <= value <= 1.0)
            for value in self.acf_peaks
        ):
            raise ValueError("external clip ACF peaks must be finite and within [-1, 1]")
        if len(set(self.acf_fallback_models)) != len(self.acf_fallback_models):
            raise ValueError("external clip acf fallback models must be unique")
        if set(self.acf_fallback_models) - set(self.models):
            raise ValueError(
                "external clip acf fallback models must be a subset of the clip models"
            )
        if not all(math.isfinite(value) and value >= 0.0 for value in self.sigma_hat_steps_min):
            raise ValueError("external clip sigma estimates must be finite and non-negative")
        if not all(math.isfinite(value) and value >= 0.0 for value in self.weights):
            raise ValueError("external clip weights must be finite and non-negative")
        if not math.isclose(sum(self.weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("external clip weights must sum to 1")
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
        if self.retained is True and self.abstention_reason is not None:
            raise ValueError("a retained clip cannot have an abstention reason")
        if self.retained is False and self.abstention_reason is None:
            raise ValueError("a non-retained clip needs an abstention reason")


@dataclass(frozen=True)
class ExternalParticipantResult:
    participant_id: str
    n_clips: int
    estimated_cadence_steps_min: float
    reference_cadence_steps_min: float
    mae_steps_min: float
    bias_steps_min: float


@dataclass(frozen=True)
class ExternalTransportReport:
    run_id: str
    dataset_id: str
    reference_system: str
    adapter_name: str
    is_synthetic: bool
    contract_version: str
    status: ExternalStatus
    reason: str | None
    models: tuple[str, ...]
    n_models: int
    n_clips: int
    n_participants: int
    n_excluded_incomplete: int
    excluded_clip_keys: tuple[str, ...]
    folds: tuple[ExternalFoldResult, ...]
    clips: tuple[ExternalClipResult, ...]
    participants: tuple[ExternalParticipantResult, ...]
    accuracy: ExternalAccuracy | None
    coverage: CoverageSelection | None
    false_confidence: ExternalFalseConfidence | None
    calibration: CalibrationReport | None
    t1: TransportSpearmanCheck | None
    t2: TransportCoverageCheck | None
    overall_status: ExternalOverallStatus
    config: ExternalTransportConfig

    def __post_init__(self) -> None:
        if self.status == "not_testable":
            computed = (
                self.folds,
                self.clips,
                self.participants,
                self.accuracy,
                self.coverage,
                self.false_confidence,
                self.calibration,
                self.t1,
                self.t2,
            )
            if any(item is not None and item != () for item in computed):
                raise ValueError("not_testable report must not contain computed results")
            if self.overall_status != "not_testable":
                raise ValueError("not_testable report must use the not_testable overall status")
        else:
            if self.reason is not None:
                raise ValueError("a tested report must not carry a not_testable reason")
            if any(
                item is None
                for item in (
                    self.accuracy,
                    self.coverage,
                    self.false_confidence,
                    self.calibration,
                    self.t1,
                    self.t2,
                )
            ):
                raise ValueError("a tested report needs every result block")
            if not self.folds or not self.clips or not self.participants:
                raise ValueError("a tested report needs folds, clips, and participants")
            if self.n_clips != len(self.clips):
                raise ValueError("tested report n_clips must match the clip rows")
            if self.n_participants != len(self.participants):
                raise ValueError("tested report n_participants must match the participant rows")
            if self.n_models != len(self.models):
                raise ValueError("tested report n_models must match the model list")
            if self.n_models < self.config.min_models:
                raise ValueError("tested report has fewer models than the frozen minimum")
            if self.n_excluded_incomplete != len(self.excluded_clip_keys):
                raise ValueError("tested report exclusion count must match the excluded keys")


@dataclass(frozen=True)
class _ExternalClipData:
    clip: ExternalClip
    features: tuple[ReliabilityFeatures, ...]
    common_mode: CommonModeSignals


@dataclass(frozen=True)
class TransportEvaluator:
    """Run the frozen scheme on an external dataset with a participant split."""

    config: ExternalTransportConfig = field(default_factory=ExternalTransportConfig)

    def evaluate(self, dataset: ExternalDataset, run_id: str) -> ExternalTransportReport:
        validation = validate_external_dataset(dataset, min_models=self.config.min_models)
        if validation.errors:
            raise StageError(
                "transport",
                "external dataset contract: "
                + "; ".join(issue.message for issue in validation.errors),
            )
        if not run_id:
            raise ValueError("run_id must not be empty")

        resolved, excluded, extraction_missing = _resolve_models(dataset, self.config)
        models = tuple(sorted({track.model for clip in resolved for track in clip.models}))
        participants = sorted({clip.participant_id for clip in resolved})
        if excluded:
            reason = "pose_extraction_unavailable" if extraction_missing else "insufficient_models"
            return _not_testable_report(
                dataset,
                run_id,
                reason,
                self.config,
                models=models or dataset.models,
                excluded=excluded,
            )
        if not resolved:
            return _not_testable_report(
                dataset,
                run_id,
                "insufficient_models",
                self.config,
                models=dataset.models,
            )
        if len(participants) < 2:
            return _not_testable_report(
                dataset,
                run_id,
                "insufficient_participants",
                self.config,
                models=models,
                excluded=excluded,
                n_participants=len(participants),
            )
        minimum_training = self.config.fusion.min_training_clips_for_thresholds
        by_participant: dict[str, list[ExternalClip]] = {}
        for clip in resolved:
            by_participant.setdefault(clip.participant_id, []).append(clip)
        for participant_id in participants:
            n_training = len(resolved) - len(by_participant[participant_id])
            if n_training < minimum_training:
                return _not_testable_report(
                    dataset,
                    run_id,
                    "insufficient_training_clips",
                    self.config,
                    models=models,
                    excluded=excluded,
                )

        data = tuple(_build_clip_data(clip, self.config) for clip in resolved)
        by_key = {row.clip.clip_key: row for row in data}
        reference = {row.clip.clip_key: row.clip.reference_cadence_steps_min for row in data}
        folds: list[ExternalFoldResult] = []
        fused_clips: list[ClipFusion] = []
        predictions: list[ReliabilityPrediction] = []
        for participant_id in participants:
            train = [row for row in data if row.clip.participant_id != participant_id]
            test = [row for row in data if row.clip.participant_id == participant_id]
            train_features = [feature for row in train for feature in row.features]
            test_features = [feature for row in test for feature in row.features]
            fold_predictions = fit_predict(
                train_features,
                test_features,
                reference,
                self.config.reliability,
            )
            predictions.extend(fold_predictions)
            by_clip: dict[str, list[ReliabilityPrediction]] = {}
            for row in fold_predictions:
                by_clip.setdefault(row.clip_key, []).append(row)
            try:
                thresholds = fit_common_mode_thresholds(
                    [row.common_mode for row in train],
                    self.config.fusion,
                )
            except StageError as exc:
                return _not_testable_report(
                    dataset,
                    run_id,
                    "common_mode_signals_unavailable",
                    self.config,
                    models=models,
                    excluded=excluded,
                    detail=str(exc),
                )
            fold_fused = []
            for row in test:
                clip_predictions = by_clip.get(row.clip.clip_key)
                if clip_predictions is None:
                    raise StageError(
                        "transport",
                        f"no prediction produced for external clip {row.clip.clip_key}",
                    )
                fold_fused.append(
                    fuse_clip_from_signals(
                        clip_predictions,
                        row.common_mode,
                        thresholds,
                        self.config.fusion,
                    )
                )
            fused_clips.extend(fold_fused)
            fold_rows = [
                _clip_result(by_key[fused.clip_key], fused)
                for fused in sorted(fold_fused, key=lambda row: row.clip_key)
            ]
            folds.append(
                ExternalFoldResult(
                    test_participant_id=participant_id,
                    train_participant_ids=tuple(sorted({row.clip.participant_id for row in train})),
                    train_clip_keys=tuple(sorted(row.clip.clip_key for row in train)),
                    test_clip_keys=tuple(sorted(row.clip.clip_key for row in test)),
                    n_train_clips=len(train),
                    n_test_clips=len(test),
                    mae_steps_min=_participant_mae(fold_rows),
                    common_mode_thresholds=thresholds,
                )
            )

        coverage = select_coverage(fused_clips, self.config.fusion)
        clip_rows = tuple(
            sorted(
                (
                    _with_coverage(_clip_result(by_key[fused.clip_key], fused), coverage)
                    for fused in fused_clips
                ),
                key=lambda row: row.clip_key,
            )
        )
        participant_rows = _participant_results(clip_rows)
        accuracy = _accuracy(clip_rows, coverage, self.config)
        false_confidence = _false_confidence(clip_rows, self.config)
        calibration = calibration_report(predictions, self.config)
        t1 = ranking_check(clip_rows, self.config)
        t2 = coverage_check(clip_rows, coverage, self.config)
        return ExternalTransportReport(
            run_id=run_id,
            dataset_id=dataset.dataset_id,
            reference_system=dataset.reference_system,
            adapter_name=dataset.adapter_name,
            is_synthetic=dataset.is_synthetic,
            contract_version=dataset.contract_version,
            status="tested",
            reason=None,
            models=models,
            n_models=len(models),
            n_clips=len(clip_rows),
            n_participants=len(participant_rows),
            n_excluded_incomplete=len(excluded),
            excluded_clip_keys=tuple(sorted(excluded)),
            folds=tuple(folds),
            clips=clip_rows,
            participants=participant_rows,
            accuracy=accuracy,
            coverage=coverage,
            false_confidence=false_confidence,
            calibration=calibration,
            t1=t1,
            t2=t2,
            overall_status=_overall_status(t1, t2),
            config=self.config,
        )


def _resolve_models(
    dataset: ExternalDataset,
    config: ExternalTransportConfig,
) -> tuple[list[ExternalClip], list[str], bool]:
    resolved: list[ExternalClip] = []
    excluded: list[str] = []
    extraction_missing = False
    for clip in dataset.clips:
        if len(clip.models) >= config.min_models:
            resolved.append(clip)
            continue
        if clip.source_video is not None and dataset.pose_runner is not None:
            try:
                tracks = dataset.pose_runner.run(clip)
                if not isinstance(tracks, tuple):
                    tracks = tuple(tracks)
            except Exception:
                # A decoder may raise a backend-specific exception for an
                # unreadable clip. Fail closed instead of crashing the run.
                extraction_missing = True
                excluded.append(clip.clip_key)
                continue
            if (
                len(tracks) < config.min_models
                or not all(isinstance(track, ExternalPoseTrack) for track in tracks)
                or len({track.model for track in tracks}) != len(tracks)
            ):
                extraction_missing = True
                excluded.append(clip.clip_key)
                continue
            resolved.append(replace(clip, models=tracks))
            continue
        if clip.source_video is not None:
            extraction_missing = True
        excluded.append(clip.clip_key)
    return resolved, excluded, extraction_missing


def _build_clip_data(
    clip: ExternalClip,
    config: ExternalTransportConfig,
) -> _ExternalClipData:
    observations: list[CommonModeObservation] = []
    for track in clip.models:
        sequence = _pose_sequence(clip, track)
        signals = pose_common_mode_signals(sequence, config.fusion)
        if clip.sharpness_laplacian_variance is not None:
            signals = replace(
                signals,
                sharpness_laplacian_variance=clip.sharpness_laplacian_variance,
            )
        observations.append(
            CommonModeObservation(
                clip_id=clip.clip_id,
                clip_key=clip.clip_key,
                model=track.model,
                signals=signals,
            )
        )
    common_mode = aggregate_common_mode(observations)
    features: list[ReliabilityFeatures] = []
    for track in clip.models:
        others = [other.cadence_steps_min for other in clip.models if other.model != track.model]
        deviation = abs(track.cadence_steps_min - float(np.median(others))) if others else None
        confidence = _ankle_confidence(track)
        missing_rate = _missing_rate(track, config.fusion)
        used_acf_fallback = track.acf_peak is None
        acf_peak = track.acf_peak if track.acf_peak is not None else _acf_peak(track, config.event)
        flags: list[str] = []
        if deviation is None:
            flags.append(FLAG_SINGLE_MODEL)
        if confidence is None:
            flags.append(FLAG_CONFIDENCE_UNAVAILABLE)
        if used_acf_fallback:
            flags.append(ACF_FALLBACK_FLAG)
        if acf_peak is None:
            flags.append(FLAG_ACF_UNAVAILABLE)
        features.append(
            ReliabilityFeatures(
                clip_id=f"{clip.clip_id}:{track.model}",
                clip_key=clip.clip_key,
                participant_id=clip.participant_id,
                model=track.model,
                cadence_steps_min=track.cadence_steps_min,
                cross_model_deviation_steps_min=deviation,
                ankle_confidence_mean=confidence,
                missing_rate=missing_rate,
                acf_peak=acf_peak,
                flags=tuple(flags),
            )
        )
    return _ExternalClipData(clip=clip, features=tuple(features), common_mode=common_mode)


def _pose_sequence(clip: ExternalClip, track: ExternalPoseTrack) -> PoseSequence:
    time_s = np.asarray(track.timestamps_s, dtype=float)
    values: dict[str, np.ndarray] = {"time": time_s}
    for joint in COMMON_MODE_JOINTS:
        joint_track = track.joints[joint]
        values[f"{joint}_x"] = np.asarray(joint_track.x_px, dtype=float)
        values[f"{joint}_y"] = np.asarray(joint_track.y_px, dtype=float)
        values[f"{joint}_conf"] = np.asarray(joint_track.confidence, dtype=float)
    missing_frac = {column: float(np.mean(~np.isfinite(array))) for column, array in values.items()}
    return PoseSequence(
        source_path=Path(f"{clip.clip_id}-{track.model}.csv"),
        participant_id=clip.participant_id,
        model=track.model,
        camera_position=clip.view,
        walking_direction="unknown",
        trial_index=0,
        time_s=time_s,
        left=AnkleTrack(
            x_px=values["LAnkle_x"],
            y_px=values["LAnkle_y"],
            confidence=values.get("LAnkle_conf"),
        ),
        right=AnkleTrack(
            x_px=values["RAnkle_x"],
            y_px=values["RAnkle_y"],
            confidence=values.get("RAnkle_conf"),
        ),
        values=values,
        missing_frac=missing_frac,
    )


def _ankle_confidence(track: ExternalPoseTrack) -> float | None:
    values: list[float] = []
    for joint in ("LAnkle", "RAnkle"):
        finite = [float(value) for value in track.joints[joint].confidence if math.isfinite(value)]
        if not finite:
            return None
        values.append(float(np.mean(finite)))
    return float(np.mean(values))


def _missing_rate(track: ExternalPoseTrack, config: FusionConfig) -> float:
    fractions: list[float] = []
    for joint in ("LAnkle", "RAnkle"):
        joint_track = track.joints[joint]
        x = np.asarray(joint_track.x_px, dtype=float)
        y = np.asarray(joint_track.y_px, dtype=float)
        confidence = np.asarray(joint_track.confidence, dtype=float)
        bad = (
            ~np.isfinite(x)
            | ~np.isfinite(y)
            | ~np.isfinite(confidence)
            | (confidence < config.low_confidence_threshold)
        )
        fractions.append(float(np.mean(bad)))
    return float(np.mean(fractions))


def _acf_peak(track: ExternalPoseTrack, config: EventConfig) -> float | None:
    """Per-side periodicity peak, reduced with ``min`` like the TOAGA feature.

    The external contract carries keypoints rather than a preprocessed signal, so
    this fallback cannot reproduce the band-pass filter. It does use the same
    per-side signal and the same lag window as the event stage; adapters that
    already computed the frozen feature should supply ``acf_peak`` directly.
    """

    timestamps = np.asarray(track.timestamps_s, dtype=float)
    dt = float(np.median(np.diff(timestamps)))
    if not math.isfinite(dt) or dt <= 0.0:
        return None
    rate_hz = 1.0 / dt
    peaks: list[float] = []
    for joint in ("LAnkle", "RAnkle"):
        signal = np.asarray(track.joints[joint].y_px, dtype=float)
        if not np.isfinite(signal).all():
            return None
        centred = signal - float(np.mean(signal))
        if float(np.dot(centred, centred)) <= 0.0:
            peaks.append(0.0)
            continue
        autocorrelation = np.correlate(centred, centred, mode="full")[centred.size - 1 :]
        if autocorrelation[0] <= 0.0:
            peaks.append(0.0)
            continue
        autocorrelation = autocorrelation / autocorrelation[0]
        lags_s = np.arange(autocorrelation.size) / rate_hz
        window = (lags_s > config.acf_min_lag_s) & (lags_s < config.acf_max_lag_s)
        if not window.any():
            return None
        peaks.append(float(np.max(autocorrelation[window])))
    return float(min(peaks))


def _clip_result(data: _ExternalClipData, fused: ClipFusion) -> ExternalClipResult:
    clip = data.clip
    clip_models = {track.model for track in clip.models}
    if set(fused.models) != clip_models:
        raise StageError(
            "transport",
            f"fused models {sorted(fused.models)} do not match clip models {sorted(clip_models)}",
        )
    features_by_model = {feature.model: feature for feature in data.features}
    return ExternalClipResult(
        clip_key=clip.clip_key,
        participant_id=clip.participant_id,
        view=clip.view,
        fps=clip.fps,
        n_frames=min(len(track.timestamps_s) for track in clip.models),
        models=fused.models,
        model_cadences_steps_min=fused.cadence_steps_min,
        sigma_hat_steps_min=fused.sigma_hat_steps_min,
        weights=fused.weights,
        missing_rates=tuple(features_by_model[model].missing_rate for model in fused.models),
        acf_peaks=tuple(features_by_model[model].acf_peak for model in fused.models),
        reference_cadence_steps_min=clip.reference_cadence_steps_min,
        fused_cadence_steps_min=fused.fused_cadence_steps_min,
        abs_error_steps_min=abs(fused.fused_cadence_steps_min - clip.reference_cadence_steps_min),
        predicted_error_steps_min=fused.predicted_error_steps_min,
        ess=fused.ess,
        flags=fused.flags,
        common_mode_worst_signals=fused.common_mode_worst_signals,
        acf_fallback_models=tuple(
            feature.model for feature in data.features if ACF_FALLBACK_FLAG in feature.flags
        ),
        retained=None,
        abstention_reason=None,
    )


def _with_coverage(
    row: ExternalClipResult,
    coverage: CoverageSelection,
) -> ExternalClipResult:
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


def _participant_mae(rows: Sequence[ExternalClipResult]) -> float:
    """Participant-level error from the median cadence of one participant."""

    if not rows:
        raise StageError("transport", "cannot average an empty external clip set")
    participants = {row.participant_id for row in rows}
    if len(participants) != 1:
        raise StageError(
            "transport",
            f"participant-level MAE requires exactly one participant; found {len(participants)}",
        )
    return _participant_results(rows)[0].mae_steps_min


def _participant_results(
    rows: Sequence[ExternalClipResult],
) -> tuple[ExternalParticipantResult, ...]:
    """Median cadence per participant, then error against the median reference."""

    by_participant: dict[str, list[ExternalClipResult]] = {}
    for row in rows:
        by_participant.setdefault(row.participant_id, []).append(row)
    results: list[ExternalParticipantResult] = []
    for participant_id in sorted(by_participant):
        participant_rows = by_participant[participant_id]
        estimate = float(np.median([row.fused_cadence_steps_min for row in participant_rows]))
        reference = float(np.median([row.reference_cadence_steps_min for row in participant_rows]))
        results.append(
            ExternalParticipantResult(
                participant_id=participant_id,
                n_clips=len(participant_rows),
                estimated_cadence_steps_min=estimate,
                reference_cadence_steps_min=reference,
                mae_steps_min=abs(estimate - reference),
                bias_steps_min=estimate - reference,
            )
        )
    return tuple(results)


def _accuracy(
    rows: Sequence[ExternalClipResult],
    coverage: CoverageSelection,
    config: ExternalTransportConfig,
) -> ExternalAccuracy:
    participants = _participant_results(rows)
    participant_maes = np.asarray([row.mae_steps_min for row in participants], dtype=float)
    participant_biases = np.asarray([row.bias_steps_min for row in participants], dtype=float)
    estimates = np.asarray(
        [row.estimated_cadence_steps_min for row in participants],
        dtype=float,
    )
    references = np.asarray(
        [row.reference_cadence_steps_min for row in participants],
        dtype=float,
    )
    ci_low, ci_high = _bootstrap_mean_interval(participant_maes, config)
    retained_keys = set(coverage.retained_clip_keys)
    primary_keys = set(coverage.primary_clip_keys)
    retained = [row for row in rows if row.clip_key in retained_keys]
    primary = [row for row in rows if row.clip_key in primary_keys]
    primary_participants = _participant_results(primary) if primary else ()
    primary_maes = (
        float(np.mean([row.mae_steps_min for row in primary_participants]))
        if primary_participants
        else None
    )
    primary_biases = (
        float(np.mean([row.bias_steps_min for row in primary_participants]))
        if primary_participants
        else None
    )
    primary_clip_mae = (
        float(np.mean([row.abs_error_steps_min for row in primary])) if primary else None
    )
    retained_clip_mae = (
        float(np.mean([row.abs_error_steps_min for row in retained])) if retained else None
    )
    per_model: list[ExternalModelAccuracy] = []
    for model in sorted({model for row in rows for model in row.models}):
        model_rows = [row for row in rows if model in row.models]
        values = np.asarray(
            [row.model_cadences_steps_min[row.models.index(model)] for row in model_rows],
            dtype=float,
        )
        references_model = np.asarray(
            [row.reference_cadence_steps_min for row in model_rows], dtype=float
        )
        per_model.append(
            ExternalModelAccuracy(
                model=model,
                n_clips=len(model_rows),
                n_participants=len({row.participant_id for row in model_rows}),
                mae_steps_min=float(np.mean(np.abs(values - references_model))),
                bias_steps_min=float(np.mean(values - references_model)),
                pearson_r=_pearson(values, references_model),
            )
        )
    return ExternalAccuracy(
        n_clips=len(rows),
        n_participants=len(participants),
        participant_mae_steps_min=float(np.mean(participant_maes)),
        participant_mae_ci_low_steps_min=ci_low,
        participant_mae_ci_high_steps_min=ci_high,
        worst_participant_mae_steps_min=float(participant_maes.max()),
        clip_mae_steps_min=float(np.mean([row.abs_error_steps_min for row in rows])),
        bias_steps_min=float(np.mean(participant_biases)),
        pearson_r=_pearson(estimates, references),
        retained_n_clips=len(retained),
        retained_clip_mae_steps_min=retained_clip_mae,
        primary_participant_mae_steps_min=primary_maes,
        primary_clip_mae_steps_min=primary_clip_mae,
        primary_bias_steps_min=primary_biases,
        primary_n_clips=len(primary),
        primary_n_participants=len(primary_participants),
        per_model=tuple(per_model),
    )


def _bootstrap_mean_interval(
    values: np.ndarray,
    config: ExternalTransportConfig,
) -> tuple[float | None, float | None]:
    """Participant-clustered percentile interval for the mean MAE."""

    if values.size < 2:
        return None, None
    rng = np.random.default_rng(config.bootstrap_seed)
    draws = rng.integers(0, values.size, size=(config.bootstrap_resamples, values.size))
    samples = values[draws].mean(axis=1)
    alpha = (1.0 - config.bootstrap_confidence) / 2.0
    return (
        float(np.quantile(samples, alpha)),
        float(np.quantile(samples, 1.0 - alpha)),
    )


def _false_confidence(
    rows: Sequence[ExternalClipResult],
    config: ExternalTransportConfig,
) -> ExternalFalseConfidence:
    denominator = [
        row
        for row in rows
        if all(
            abs(cadence - row.reference_cadence_steps_min)
            > config.confidence_error_threshold_steps_min
            for cadence in row.model_cadences_steps_min
        )
    ]
    numerator = [
        row
        for row in denominator
        if row.ess >= config.fusion.min_ess and COMMON_MODE_RISK_FLAG not in row.flags
    ]
    return ExternalFalseConfidence(
        n_clips=len(rows),
        denominator_clips=len(denominator),
        numerator_clips=len(numerator),
        rate=(len(numerator) / len(denominator)) if denominator else None,
        threshold_steps_min=config.confidence_error_threshold_steps_min,
        min_ess=config.fusion.min_ess,
        denominator_clip_keys=tuple(row.clip_key for row in denominator),
    )


def _pearson(values: np.ndarray, targets: np.ndarray) -> float | None:
    if values.size < 2 or targets.size < 2:
        return None
    if np.all(values == values[0]) or np.all(targets == targets[0]):
        return None
    correlation = float(np.corrcoef(values, targets)[0, 1])
    return correlation if math.isfinite(correlation) else None


def _overall_status(
    t1: TransportSpearmanCheck,
    t2: TransportCoverageCheck,
) -> ExternalOverallStatus:
    if t1.status == "supported" and t2.status == "reached":
        return "test_supported"
    if t1.status == "supported":
        return "ranking_only"
    if t1.status == "not_supported":
        return "not_supported"
    return "inconclusive"


def _not_testable_report(
    dataset: ExternalDataset,
    run_id: str,
    reason: str,
    config: ExternalTransportConfig,
    *,
    models: Sequence[str] | None = None,
    excluded: Sequence[str] | None = None,
    n_participants: int | None = None,
    detail: str | None = None,
) -> ExternalTransportReport:
    selected_models = tuple(models) if models is not None else dataset.models
    excluded_keys = tuple(sorted(excluded if excluded is not None else ()))
    reason_text = reason if detail is None else f"{reason}: {detail}"
    return ExternalTransportReport(
        run_id=run_id,
        dataset_id=dataset.dataset_id,
        reference_system=dataset.reference_system,
        adapter_name=dataset.adapter_name,
        is_synthetic=dataset.is_synthetic,
        contract_version=dataset.contract_version,
        status="not_testable",
        reason=reason_text,
        models=selected_models,
        n_models=len(selected_models),
        n_clips=len(dataset.clips),
        n_participants=(
            n_participants if n_participants is not None else len(dataset.participant_ids)
        ),
        n_excluded_incomplete=len(excluded_keys),
        excluded_clip_keys=excluded_keys,
        folds=(),
        clips=(),
        participants=(),
        accuracy=None,
        coverage=None,
        false_confidence=None,
        calibration=None,
        t1=None,
        t2=None,
        overall_status="not_testable",
        config=config,
    )


def _require(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise StageError(
            "transport",
            f"external dataset contract: {context} is missing required field {key}",
        )
    return mapping[key]


def _require_text(mapping: Mapping[str, Any], key: str, context: str) -> str:
    value = _require(mapping, key, context)
    if not isinstance(value, str) or not value.strip():
        raise StageError(
            "transport",
            f"external dataset contract: {context} field {key} must be a non-empty string",
        )
    return value


def _optional_text(
    mapping: Mapping[str, Any],
    key: str,
    context: str,
    default: str,
    *,
    allow_empty: bool = False,
) -> str:
    value = mapping.get(key, default)
    if value is None:
        return default
    if not isinstance(value, str):
        raise StageError(
            "transport",
            f"external dataset contract: {context} field {key} must be a string when present",
        )
    if not value.strip() and not allow_empty:
        raise StageError(
            "transport",
            f"external dataset contract: {context} field {key} "
            "must be a non-empty string when present",
        )
    return value


def _as_tuple(values: Any, context: str) -> tuple[Any, ...]:
    if not isinstance(values, (list, tuple)):
        raise StageError(
            "transport",
            f"external dataset contract: {context} must be a list or tuple",
        )
    return tuple(values)


def external_dataset_from_payload(payload: Mapping[str, Any]) -> ExternalDataset:
    """Build a typed dataset from an adapter's JSON-like payload.

    The function names the first missing or malformed field instead of letting a
    ``KeyError`` or a bare dataclass error escape. Adapters may construct the
    dataclasses directly; this helper is the explicit contract for file-backed
    adapters.
    """

    dataset_id = _require_text(payload, "dataset_id", "dataset")
    reference_system = _require_text(payload, "reference_system", "dataset")
    clips_payload = _as_tuple(_require(payload, "clips", "dataset"), "dataset clips")
    clips: list[ExternalClip] = []
    for index, raw_clip in enumerate(clips_payload):
        context = f"clip[{index}]"
        if not isinstance(raw_clip, Mapping):
            raise StageError(
                "transport",
                f"external dataset contract: {context} must be an object",
            )
        clip_id = _require_text(raw_clip, "clip_id", context)
        clip_key = _require_text(raw_clip, "clip_key", context)
        participant_id = _require_text(raw_clip, "participant_id", context)
        reference = _require(raw_clip, "reference_cadence_steps_min", context)
        fps = _require(raw_clip, "fps", context)
        view = _require_text(raw_clip, "view", context)
        models_payload = raw_clip.get("models", ())
        source_video = raw_clip.get("source_video")
        if source_video is not None and (
            not isinstance(source_video, str) or not source_video.strip()
        ):
            raise StageError(
                "transport",
                f"external dataset contract: {context} field source_video "
                "must be a non-empty string when present",
            )
        if models_payload is None:
            models_payload = ()
        models_tuple = _as_tuple(models_payload, f"{context} models")
        if not models_tuple and source_video is None:
            raise StageError(
                "transport",
                f"external dataset contract: {context} needs models or source_video",
            )
        tracks: list[ExternalPoseTrack] = []
        for model_index, raw_model in enumerate(models_tuple):
            model_context = f"{context}.models[{model_index}]"
            if not isinstance(raw_model, Mapping):
                raise StageError(
                    "transport",
                    f"external dataset contract: {model_context} must be an object",
                )
            model = _require_text(raw_model, "model", model_context)
            cadence = _require(raw_model, "cadence_steps_min", model_context)
            timestamps = _as_tuple(
                _require(raw_model, "timestamps_s", model_context),
                f"{model_context} timestamps_s",
            )
            joints_payload = _require(raw_model, "joints", model_context)
            if not isinstance(joints_payload, Mapping):
                raise StageError(
                    "transport",
                    f"external dataset contract: {model_context}.joints must be an object",
                )
            try:
                joints: dict[str, ExternalJointTrack] = {}
                for joint in COMMON_MODE_JOINTS:
                    if joint not in joints_payload:
                        raise StageError(
                            "transport",
                            f"external dataset contract: {model_context}.joints is missing {joint}",
                        )
                    raw_joint = joints_payload[joint]
                    if not isinstance(raw_joint, Mapping):
                        raise StageError(
                            "transport",
                            f"external dataset contract: {model_context}.{joint} must be an object",
                        )
                    joints[joint] = ExternalJointTrack(
                        x_px=_as_tuple(
                            _require(raw_joint, "x_px", f"{model_context}.{joint}"),
                            f"{model_context}.{joint}.x_px",
                        ),
                        y_px=_as_tuple(
                            _require(raw_joint, "y_px", f"{model_context}.{joint}"),
                            f"{model_context}.{joint}.y_px",
                        ),
                        confidence=_as_tuple(
                            _require(raw_joint, "confidence", f"{model_context}.{joint}"),
                            f"{model_context}.{joint}.confidence",
                        ),
                    )
                tracks.append(
                    ExternalPoseTrack(
                        model=str(model),
                        cadence_steps_min=float(cadence),
                        timestamps_s=tuple(float(value) for value in timestamps),
                        joints=joints,
                        acf_peak=(
                            float(raw_model["acf_peak"])
                            if raw_model.get("acf_peak") is not None
                            else None
                        ),
                    )
                )
            except StageError:
                raise
            except (TypeError, ValueError) as exc:
                raise StageError(
                    "transport",
                    f"external dataset contract: {model_context}: {exc}",
                ) from exc
        try:
            clips.append(
                ExternalClip(
                    clip_id=str(clip_id),
                    clip_key=str(clip_key),
                    participant_id=str(participant_id),
                    reference_cadence_steps_min=float(reference),
                    fps=float(fps),
                    view=str(view),
                    models=tuple(tracks),
                    source_video=str(source_video) if source_video is not None else None,
                    sharpness_laplacian_variance=(
                        float(raw_clip["sharpness_laplacian_variance"])
                        if raw_clip.get("sharpness_laplacian_variance") is not None
                        else None
                    ),
                )
            )
        except (TypeError, ValueError) as exc:
            raise StageError(
                "transport",
                f"external dataset contract: {context}: {exc}",
            ) from exc
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, Mapping):
        raise StageError(
            "transport",
            "external dataset contract: dataset field metadata must be an object",
        )
    is_synthetic = payload.get("is_synthetic", False)
    if not isinstance(is_synthetic, bool):
        raise StageError(
            "transport",
            "external dataset contract: dataset field is_synthetic must be a boolean",
        )
    try:
        return ExternalDataset(
            dataset_id=dataset_id,
            reference_system=reference_system,
            clips=tuple(clips),
            adapter_name=_optional_text(
                payload,
                "adapter_name",
                "dataset",
                "",
                allow_empty=True,
            ),
            is_synthetic=is_synthetic,
            contract_version=_optional_text(
                payload,
                "contract_version",
                "dataset",
                CONTRACT_VERSION,
            ),
            metadata=dict(metadata),
        )
    except (TypeError, ValueError) as exc:
        raise StageError("transport", f"external dataset contract: {exc}") from exc
