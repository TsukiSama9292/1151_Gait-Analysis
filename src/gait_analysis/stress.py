"""Pose-level stress tests for cadence measurement and method ranking.

The stress test re-runs the same preprocessing, event, reliability, fusion, and
evaluation stages under controlled pose-level perturbations. It is descriptive:
there is no success gate, no tuning, and no replacement of the main experiment.
Each perturbation condition is paired with an explicit control condition so the
clean and perturbed results are reported side by side.

Perturbations are deterministic. Random frame dropping and jitter derive a
per-clip seed from the run seed, the condition id, the perturbation kind, and
the clip id, so a rerun reproduces the same sample even when the condition
order changes.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from .errors import PoseValidationError, StageError
from .evaluation import (
    METHOD_CODES,
    METHOD_DEFINITIONS,
    EvaluationConfig,
    EvaluationUnit,
    FusionClipRecord,
    SubjectError,
    build_units,
    compute_metrics,
)
from .events import (
    ClipCadence,
    EventConfig,
    GaitEvents,
    clip_key,
    detect_gait_events,
    minimum_peak_separation_frames,
    summarize_clip,
)
from .fusion import FusionConfig, evaluate_fusion, pose_common_mode_observation
from .pose import AnkleTrack, PoseSequence, slice_pose_sequence
from .preprocessing import PreprocessConfig, PreprocessedSignal, preprocess
from .reliability import (
    ReliabilityConfig,
    build_features,
    loso_predict,
    spearman,
)

StressFamily = Literal[
    "reference",
    "window",
    "channel_shift",
    "filter",
    "peak",
    "resampling",
    "dropped_frames",
    "jitter",
    "missing",
]
STRESS_FAMILIES: tuple[StressFamily, ...] = (
    "reference",
    "window",
    "channel_shift",
    "filter",
    "peak",
    "resampling",
    "dropped_frames",
    "jitter",
    "missing",
)
RANKED_METHODS = tuple(code for code in METHOD_CODES if code != "Oracle")
RANK_TOLERANCE_STEPS_MIN = 1e-9
RANKING_POLICY = {
    "methods": list(RANKED_METHODS),
    "excluded": ["Oracle"],
    "order": "ascending subject-level MAE",
    "ties": f"average ranks within RANK_TOLERANCE_STEPS_MIN = {RANK_TOLERANCE_STEPS_MIN:g}",
    "display_tie_break": "fixed method order " + ", ".join(RANKED_METHODS),
}


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")


def _require_probability(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be within [0, 1]")


@dataclass(frozen=True)
class WindowSpec:
    """A centered analysis window and its start shift.

    ``fraction`` is the share of the clip duration. ``shift_s`` moves the
    window start later (positive) or earlier (negative) while preserving the
    window length; a shift that would leave the clip is clamped and reported.
    """

    fraction: float = 0.8
    shift_s: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.fraction) or not 0.0 < self.fraction <= 1.0:
            raise ValueError("fraction must be within (0, 1]")
        _require_finite("shift_s", self.shift_s)


@dataclass(frozen=True)
class WindowBounds:
    """Resolved absolute-time window plus the realised shift."""

    start_s: float
    end_s: float
    requested_shift_s: float
    applied_shift_s: float
    clamped: bool


@dataclass(frozen=True)
class StressCondition:
    """One perturbation condition, expressed as explicit stage overrides.

    The default field values reproduce the clean pipeline. A condition changes
    a single perturbation family; the ``family`` names that family and is used
    for grouping and validation, not for selecting a different code path. The
    peak family deliberately covers the full separation × prominence grid
    because the ticket asks for both axes; each condition still belongs to one
    family. ``clean_center80`` is the only reference condition with a window
    override and is the control for the window-shift conditions.
    """

    condition_id: str
    family: StressFamily
    description: str
    control_id: str | None = None
    window: WindowSpec | None = None
    channel_shift_s: float = 0.0
    band_low_hz: float = 0.5
    band_high_hz: float = 4.0
    peak_min_separation_s: float = 0.5
    peak_prominence_sd: float = 0.30
    resample_to_target: bool = True
    drop_fraction: float = 0.0
    jitter_sd_px: float = 0.0
    missing_fraction: float = 0.0

    def __post_init__(self) -> None:
        if not self.condition_id:
            raise ValueError("condition_id must not be empty")
        if self.family not in STRESS_FAMILIES:
            raise ValueError(f"unknown stress family: {self.family}")
        if not self.description:
            raise ValueError("description must not be empty")
        if self.control_id is not None and not self.control_id:
            raise ValueError("control_id must be non-empty when provided")
        if self.window is not None and not isinstance(self.window, WindowSpec):
            raise ValueError("window must be a WindowSpec")
        _require_finite("channel_shift_s", self.channel_shift_s)
        _require_positive_finite("band_low_hz", self.band_low_hz)
        _require_positive_finite("band_high_hz", self.band_high_hz)
        if not self.band_low_hz < self.band_high_hz:
            raise ValueError("band_low_hz must be below band_high_hz")
        _require_positive_finite("peak_min_separation_s", self.peak_min_separation_s)
        _require_positive_finite("peak_prominence_sd", self.peak_prominence_sd)
        _require_probability("drop_fraction", self.drop_fraction)
        if self.drop_fraction >= 1.0:
            raise ValueError("drop_fraction must be below 1")
        if not math.isfinite(self.jitter_sd_px) or self.jitter_sd_px < 0.0:
            raise ValueError("jitter_sd_px must be a finite non-negative number")
        _require_probability("missing_fraction", self.missing_fraction)
        if self.missing_fraction >= 1.0:
            raise ValueError("missing_fraction must be below 1")

        if self.family == "channel_shift" and self.channel_shift_s == 0.0:
            raise ValueError("a channel_shift condition needs a non-zero shift")
        if self.family == "dropped_frames" and self.drop_fraction == 0.0:
            raise ValueError("a dropped_frames condition needs a positive fraction")
        if self.family == "jitter" and self.jitter_sd_px == 0.0:
            raise ValueError("a jitter condition needs a positive sigma")
        if self.family == "missing" and self.missing_fraction == 0.0:
            raise ValueError("a missing condition needs a positive fraction")
        if self.family not in ("reference", "window") and self.window is not None:
            raise ValueError(f"a {self.family} condition must not set a window")
        if self.family != "channel_shift" and self.channel_shift_s != 0.0:
            raise ValueError(f"a {self.family} condition must not set channel_shift_s")
        if self.family != "dropped_frames" and self.drop_fraction != 0.0:
            raise ValueError(f"a {self.family} condition must not set drop_fraction")
        if self.family != "jitter" and self.jitter_sd_px != 0.0:
            raise ValueError(f"a {self.family} condition must not set jitter_sd_px")
        if self.family != "missing" and self.missing_fraction != 0.0:
            raise ValueError(f"a {self.family} condition must not set missing_fraction")
        if self.family != "filter" and (self.band_low_hz, self.band_high_hz) != (0.5, 4.0):
            raise ValueError(f"a {self.family} condition must not change the filter band")
        if self.family != "peak" and (
            self.peak_min_separation_s,
            self.peak_prominence_sd,
        ) != (0.5, 0.30):
            raise ValueError(f"a {self.family} condition must not change the peak rules")
        if self.family != "resampling" and not self.resample_to_target:
            raise ValueError(f"a {self.family} condition must not change resampling")

    def preprocess_config(self, *, target_hz: float) -> PreprocessConfig:
        return PreprocessConfig(
            target_hz=target_hz,
            band_low_hz=self.band_low_hz,
            band_high_hz=self.band_high_hz,
            resample_to_target=self.resample_to_target,
        )

    def event_config(self) -> EventConfig:
        return EventConfig(
            peak_min_separation_s=self.peak_min_separation_s,
            peak_prominence_sd=self.peak_prominence_sd,
        )


@dataclass(frozen=True)
class StressConfig:
    """Frozen condition grid and random seed for the pose stress test."""

    seed: int = 20261118
    window_fraction: float = 0.8
    window_shifts_s: tuple[float, ...] = (-1.0, -0.5, 0.5, 1.0)
    channel_shifts_s: tuple[float, ...] = (-0.3, -0.2, -0.1, 0.1, 0.2, 0.3)
    filter_bands_hz: tuple[tuple[float, float], ...] = (
        (0.4, 4.0),
        (0.5, 4.0),
        (0.6, 4.0),
    )
    peak_separations_s: tuple[float, ...] = (0.4, 0.5, 0.6)
    peak_prominences_sd: tuple[float, ...] = (0.2, 0.3, 0.4)
    drop_fractions: tuple[float, ...] = (0.10, 0.25, 0.40)
    jitter_sd_px: tuple[float, ...] = (1.0, 2.0, 4.0)
    missing_fractions: tuple[float, ...] = (0.20, 0.40, 0.60)
    target_hz: float = 30.0

    def __post_init__(self) -> None:
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not math.isfinite(self.window_fraction) or not 0.0 < self.window_fraction < 1.0:
            raise ValueError("window_fraction must be within (0, 1)")
        _require_positive_finite("target_hz", self.target_hz)
        for name, values in (
            ("window_shifts_s", self.window_shifts_s),
            ("channel_shifts_s", self.channel_shifts_s),
            ("peak_separations_s", self.peak_separations_s),
            ("peak_prominences_sd", self.peak_prominences_sd),
            ("drop_fractions", self.drop_fractions),
            ("jitter_sd_px", self.jitter_sd_px),
            ("missing_fractions", self.missing_fractions),
        ):
            if not values:
                raise ValueError(f"{name} must not be empty")
            for value in values:
                _require_finite(name, float(value))
        if any(value == 0.0 for value in self.channel_shifts_s):
            raise ValueError("channel_shifts_s must not contain an unshifted condition")
        if any(not 0.0 < value < 1.0 for value in self.drop_fractions):
            raise ValueError("drop_fractions must be within (0, 1)")
        if any(value <= 0.0 for value in self.jitter_sd_px):
            raise ValueError("jitter_sd_px values must be positive")
        if any(not 0.0 < value < 1.0 for value in self.missing_fractions):
            raise ValueError("missing_fractions must be within (0, 1)")
        if any(value <= 0.0 for value in self.peak_separations_s):
            raise ValueError("peak_separations_s values must be positive")
        if any(value <= 0.0 for value in self.peak_prominences_sd):
            raise ValueError("peak_prominences_sd values must be positive")
        if not self.filter_bands_hz:
            raise ValueError("filter_bands_hz must not be empty")
        for low, high in self.filter_bands_hz:
            _require_positive_finite("filter low band", low)
            _require_positive_finite("filter high band", high)
            if not low < high < self.target_hz / 2.0:
                raise ValueError("filter bands must satisfy low < high < Nyquist")


@dataclass(frozen=True)
class MethodStressMetrics:
    """Subject-level metric for one method under one condition.

    ``rank`` is an average rank: methods whose subject-level MAE differs by no
    more than ``RANK_TOLERANCE_STEPS_MIN`` share the mean of the positions they
    occupy. Oracle is not ranked. Subject rows keep the clip count and the
    reference cadence so a clean stress run can be compared field by field with
    the canonical internal experiment.
    """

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
    rank: float | None
    subject_errors: tuple[SubjectError, ...]


@dataclass(frozen=True)
class MethodChange:
    """Change in one method between a condition and its control.

    ``mae_delta_unpaired_steps_min`` subtracts the two full-sample MAEs and can
    mix a real perturbation effect with a change in the accepted clip set.
    ``paired_subject_mae_delta_steps_min`` recomputes both MAEs on the subjects
    present in both conditions, so it isolates the within-subject change.
    ``paired_control_n_clips`` and ``paired_condition_n_clips`` count the clips
    those common subjects contribute in each condition; the paired MAE itself
    is subject-level and does not weight subjects by clip count.
    """

    method: str
    control_mae_steps_min: float | None
    condition_mae_steps_min: float | None
    mae_delta_unpaired_steps_min: float | None
    paired_subject_mae_control_steps_min: float | None
    paired_subject_mae_condition_steps_min: float | None
    paired_subject_mae_delta_steps_min: float | None
    subject_estimate_change_mae_steps_min: float | None
    n_subjects_common: int
    control_n_clips: int | None
    condition_n_clips: int | None
    paired_control_n_clips: int | None
    paired_condition_n_clips: int | None
    control_rank: float | None
    condition_rank: float | None
    rank_delta: float | None


@dataclass(frozen=True)
class StepTimeSummary:
    """Descriptive step-time distribution from pooled left/right events.

    ``left_right_offset_median_abs_s`` is the median absolute time from each
    left heel strike to the nearest right heel strike. Nearest-neighbour offset
    wraps at half a stride, so a +0.2 s right delay from a clean 0.5 s offset
    reports 0.3 s rather than 0.7 s. A constant channel shift changes this
    offset but not a side's own stride period; the two facts are reported
    separately.
    """

    n_clips: int
    n_step_intervals: int
    pooled_median_s: float | None
    pooled_iqr_s: float | None
    clip_median_median_s: float | None
    clip_median_iqr_s: float | None
    left_right_offset_median_abs_s: float | None
    pooled_interval_definition: str = (
        "consecutive intervals of merged left/right heel-strike times within a clip"
    )
    left_right_offset_definition: str = (
        "median absolute time from each left heel strike to the nearest right "
        "heel strike; wraps at half a stride"
    )


@dataclass(frozen=True)
class StressFailure:
    """A typed failure keyed by the caller's clip id, not the file name."""

    clip_id: str
    source_file: str
    stage: str
    reason: str


@dataclass(frozen=True)
class MeasurementContext:
    """Units, calibration, camera, rate, and coverage for one condition.

    Every condition carries this block so a metric is never read without the
    coordinate frame, calibration status, camera view, analysis rate, and
    missing-data coverage that produced it. Fractions named ``*_source_frac``
    divide by source frames; ``*_grid_frac`` divides by analysis-grid samples;
    ``gap_frac_median`` and ``dropped_frame_frac_median`` are estimates over
    source intervals. ``dt_iqr_s_median`` records how irregular the source
    timestamps were, which matters on the native-timestamp filter path.
    """

    n_clips: int
    coordinate_frames: Mapping[str, int]
    calibration_statuses: Mapping[str, int]
    camera_positions: Mapping[str, int]
    gap_fill_strategies: Mapping[str, int]
    source_hz_min: float | None
    source_hz_median: float | None
    source_hz_max: float | None
    analysis_rate_hz_min: float | None
    analysis_rate_hz_median: float | None
    analysis_rate_hz_max: float | None
    dt_iqr_s_median: float | None
    gap_frac_median: float | None
    dropped_frame_frac_median: float | None
    left_invalid_source_frac_median: float | None
    right_invalid_source_frac_median: float | None
    left_edge_fill_grid_frac_median: float | None
    right_edge_fill_grid_frac_median: float | None
    n_source_frames_total: int


@dataclass(frozen=True)
class ConditionParameters:
    """Typed record of every stage override and realised perturbation.

    ``preprocess`` and ``event`` are the actual stage configs. The remaining
    fields describe what was requested, what was applied, and the rule used to
    apply it, so a condition can be reproduced without reading the source code.
    """

    preprocess: PreprocessConfig
    event: EventConfig
    analysis_grid: str
    gap_fill_strategy: str
    filter_design_rate_hz_median: float | None
    filter_irregular_spacing: bool
    peak_rule: str
    window: WindowSpec | None
    window_requested_shift_s: float | None
    window_applied_median_s: float | None
    window_applied_iqr_s: float | None
    window_clamped_fraction: float | None
    channel_shift_s: float
    channel_shift_side: str | None
    channel_shift_positive_means: str | None
    channel_shift_confidence_rule: str | None
    peak_min_separation_frames_at_target_hz: int
    peak_min_separation_s: float
    peak_prominence_sd: float
    drop_fraction: float
    drop_fraction_actual_median: float | None
    drop_fraction_actual_range: tuple[float, float] | None
    jitter_sd_px: float
    missing_fraction: float
    missing_fraction_actual_median: float | None
    missing_fraction_actual_range: tuple[float, float] | None
    missing_mask_rule: str | None
    seed_rule: str


@dataclass(frozen=True)
class ControlComparison:
    """Method deltas and ranking stability against a paired control.

    ``top_method_changed`` compares the sets of methods tied for the best rank,
    not the arbitrary first entry of a tie group. It is ``None`` when either
    condition has no estimable ranking.
    """

    control_id: str
    rank_spearman: float | None
    max_abs_rank_delta: float | None
    control_top_methods: tuple[str, ...]
    condition_top_methods: tuple[str, ...]
    top_method_changed: bool | None
    method_changes: tuple[MethodChange, ...]


@dataclass(frozen=True)
class ConditionSummary:
    """One stress condition with diagnostics, metrics, and control deltas.

    Denominators are explicit. ``n_clips_total`` counts attempted model-clip
    rows, ``n_clips_accepted`` counts rows with an accepted cadence,
    ``n_clips_rejected`` counts rows that reached event detection but were
    rejected, and ``n_stage_failures`` counts typed failures before a cadence
    existed. ``n_common_mode_failures`` is separate because it happens after a
    cadence and removes the clip from fusion, not from the cadence metrics.

    Event totals named ``n_events_*`` use accepted rows as the primary
    denominator; totals named ``n_events_*_all_clips`` include event-rejected
    rows as a diagnostic denominator.
    """

    condition_id: str
    family: StressFamily
    control_id: str | None
    description: str
    parameters: ConditionParameters
    context: MeasurementContext
    n_clips_total: int
    n_clips_accepted: int
    n_clips_rejected: int
    n_stage_failures: int
    n_stage_failure_clips: int
    stage_failures_by_stage: Mapping[str, int]
    stage_failure_examples: tuple[StressFailure, ...]
    n_common_mode_failures: int
    common_mode_failure_examples: tuple[StressFailure, ...]
    status_counts: Mapping[str, int]
    detail_counts: Mapping[str, int]
    signal_kind_counts: Mapping[str, int]
    n_events_total: int
    n_events_left_total: int
    n_events_right_total: int
    n_events_median_per_clip: float | None
    n_events_iqr_per_clip: float | None
    n_events_total_all_clips: int
    n_events_left_total_all_clips: int
    n_events_right_total_all_clips: int
    n_events_median_per_clip_all_clips: float | None
    clip_cadence_median_steps_min: float | None
    clip_cadence_iqr_steps_min: float | None
    step_time: StepTimeSummary
    n_fusion_clips: int
    common_mode_risk_fraction_fusion_clips: float | None
    ess_below_minimum_fraction_fusion_clips: float | None
    abstain_fraction_fusion_clips: float | None
    mean_ess: float | None
    median_ess: float | None
    n_single_model_clips: int
    n_complete_case_clips: int
    n_complete_case_subjects: int
    complete_case_clip_keys: tuple[str, ...]
    complete_case_participants: tuple[str, ...]
    methods: tuple[MethodStressMetrics, ...]
    ranking: tuple[str, ...]
    not_estimable_reason: str | None
    vs_control: ControlComparison | None


@dataclass(frozen=True)
class StressReport:
    """All stress conditions for one run."""

    conditions: tuple[ConditionSummary, ...]
    config: StressConfig
    reference_cadence_steps_min: Mapping[str, float]
    n_clips_total: int
    n_unique_clips: int
    n_participants: int


def _value_tag(value: float) -> str:
    """Compact positive-value tag, e.g. 0.4 -> ``0p4`` and 4.0 -> ``4p0``."""

    return f"{value:.1f}".replace(".", "p")


def _signed_tag(value: float) -> str:
    sign = "m" if value < 0.0 else "p"
    return f"{sign}{_value_tag(abs(value))}"


def default_conditions(config: StressConfig | None = None) -> tuple[StressCondition, ...]:
    """The frozen condition grid requested by the pose stress ticket."""

    config = config or StressConfig()
    window_control_id = f"clean_center{int(round(config.window_fraction * 100))}"
    conditions: list[StressCondition] = [
        StressCondition(
            "clean_full",
            "reference",
            "Full clip with default preprocessing and event rules.",
        ),
        StressCondition(
            window_control_id,
            "reference",
            f"Central {config.window_fraction:.0%} window with default rules; "
            "control for window shifts.",
            control_id="clean_full",
            window=WindowSpec(config.window_fraction, 0.0),
        ),
    ]

    for shift in config.window_shifts_s:
        conditions.append(
            StressCondition(
                f"window_shift_{_signed_tag(shift)}",
                "window",
                f"Central {config.window_fraction:.0%} window with a requested "
                f"{shift:+.1f} s start shift; clamped at clip boundaries.",
                control_id=window_control_id,
                window=WindowSpec(config.window_fraction, shift),
            )
        )

    for shift in config.channel_shifts_s:
        direction = "delayed" if shift > 0.0 else "advanced"
        conditions.append(
            StressCondition(
                f"channel_shift_{_signed_tag(shift)}",
                "channel_shift",
                f"Right ankle {direction} by {abs(shift):.1f} s relative to left.",
                control_id="clean_full",
                channel_shift_s=shift,
            )
        )

    for low, high in config.filter_bands_hz:
        conditions.append(
            StressCondition(
                f"filter_{_value_tag(low)}_{high:g}",
                "filter",
                f"{low:g}-{high:g} Hz band-pass.",
                control_id="clean_full",
                band_low_hz=low,
                band_high_hz=high,
            )
        )

    for separation in config.peak_separations_s:
        for prominence in config.peak_prominences_sd:
            conditions.append(
                StressCondition(
                    f"peak_sep{_value_tag(separation)}_prom{_value_tag(prominence)}",
                    "peak",
                    f"{separation:g} s peak separation and {prominence:g} SD prominence.",
                    control_id="clean_full",
                    peak_min_separation_s=separation,
                    peak_prominence_sd=prominence,
                )
            )

    conditions.extend(
        [
            StressCondition(
                f"resampling_{config.target_hz:g}hz",
                "resampling",
                f"{config.target_hz:g} Hz uniform analysis grid.",
                control_id="clean_full",
            ),
            StressCondition(
                "resampling_native",
                "resampling",
                "Source timestamps without grid resampling.",
                control_id="clean_full",
                resample_to_target=False,
            ),
        ]
    )

    for fraction in config.drop_fractions:
        conditions.append(
            StressCondition(
                f"drop_{int(round(fraction * 100))}",
                "dropped_frames",
                f"Randomly drop {fraction:.0%} of source frames with a fixed seed.",
                control_id="clean_full",
                drop_fraction=fraction,
            )
        )

    for sigma in config.jitter_sd_px:
        conditions.append(
            StressCondition(
                f"jitter_{int(round(sigma))}",
                "jitter",
                f"Gaussian ankle jitter with sigma {sigma:g} px.",
                control_id="clean_full",
                jitter_sd_px=sigma,
            )
        )

    for fraction in config.missing_fractions:
        conditions.append(
            StressCondition(
                f"missing_{int(round(fraction * 100))}",
                "missing",
                f"Both ankle keypoints and confidences removed on {fraction:.0%} "
                "of source frames with a fixed seed.",
                control_id="clean_full",
                missing_fraction=fraction,
            )
        )

    return tuple(conditions)


def derive_seed(seed: int, *parts: str) -> int:
    """Stable 32-bit seed derived from the run seed and string parts.

    The seed is a unitless 32-bit integer. Randomised perturbations derive one
    seed per clip from ``seed|condition_id|perturbation_kind|clip_id`` so a
    condition rerun reproduces the same sample even when other conditions are
    added or reordered.
    """

    payload = "|".join([str(seed), *parts]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


def window_bounds(sequence: PoseSequence, spec: WindowSpec) -> WindowBounds:
    """Resolve a centered window and clamp a shift at the clip boundaries."""

    time_s = np.asarray(sequence.time_s, dtype=float)
    if time_s.size < 2:
        raise StageError("stress", "window needs at least two source frames")
    duration_s = float(time_s[-1] - time_s[0])
    length_s = spec.fraction * duration_s
    if length_s <= 0.0:
        raise StageError("stress", "window length must be positive")
    default_start = float(time_s[0]) + 0.5 * (duration_s - length_s)
    requested_start = default_start + spec.shift_s
    maximum_start = float(time_s[-1]) - length_s
    applied_start = min(max(requested_start, float(time_s[0])), maximum_start)
    applied_shift = applied_start - default_start
    clamped = not math.isclose(applied_shift, spec.shift_s, rel_tol=0.0, abs_tol=1e-9)
    return WindowBounds(
        start_s=applied_start,
        end_s=applied_start + length_s,
        requested_shift_s=spec.shift_s,
        applied_shift_s=applied_shift,
        clamped=clamped,
    )


def _rebuild_pose(
    sequence: PoseSequence,
    values: Mapping[str, np.ndarray],
    time_s: np.ndarray,
) -> PoseSequence:
    """Rebuild a pose sequence with new arrays and the same clip identity."""

    resolved = {column: np.asarray(array) for column, array in values.items()}
    missing_frac = {
        column: float(np.mean(~np.isfinite(array))) for column, array in resolved.items()
    }
    return PoseSequence(
        source_path=sequence.source_path,
        participant_id=sequence.participant_id,
        model=sequence.model,
        camera_position=sequence.camera_position,
        walking_direction=sequence.walking_direction,
        trial_index=sequence.trial_index,
        time_s=np.asarray(time_s, dtype=float),
        left=AnkleTrack(
            x_px=resolved["LAnkle_x"],
            y_px=resolved["LAnkle_y"],
            confidence=resolved.get("LAnkle_conf"),
        ),
        right=AnkleTrack(
            x_px=resolved["RAnkle_x"],
            y_px=resolved["RAnkle_y"],
            confidence=resolved.get("RAnkle_conf"),
        ),
        values=resolved,
        missing_frac=missing_frac,
    )


def _select_frames(sequence: PoseSequence, indices: np.ndarray) -> PoseSequence:
    selected = np.asarray(indices, dtype=int)
    if selected.size < 2:
        raise StageError("stress", "perturbation left fewer than two frames")
    values = {column: np.asarray(array)[selected] for column, array in sequence.values.items()}
    return _rebuild_pose(sequence, values, sequence.time_s[selected])


def drop_frames(
    sequence: PoseSequence,
    fraction: float,
    rng: np.random.Generator,
) -> PoseSequence:
    """Randomly remove a fraction of source frames, keeping at least two."""

    _require_probability("fraction", fraction)
    if fraction >= 1.0:
        raise ValueError("fraction must be below 1")
    n_frames = sequence.n_frames
    n_keep = max(2, n_frames - int(round(fraction * n_frames)))
    if n_keep >= n_frames:
        return sequence
    drop = rng.choice(n_frames, size=n_frames - n_keep, replace=False)
    keep = np.setdiff1d(np.arange(n_frames), drop)
    return _select_frames(sequence, keep)


def add_ankle_jitter(
    sequence: PoseSequence,
    sd_px: float,
    rng: np.random.Generator,
) -> PoseSequence:
    """Add independent Gaussian noise to both ankle keypoints in pixels."""

    if not math.isfinite(sd_px) or sd_px < 0.0:
        raise ValueError("sd_px must be a finite non-negative number")
    if sd_px == 0.0:
        return sequence
    values = {
        column: np.array(array, dtype=float, copy=True) for column, array in sequence.values.items()
    }
    for column in ("LAnkle_x", "LAnkle_y", "RAnkle_x", "RAnkle_y"):
        array = values[column]
        finite = np.isfinite(array)
        array[finite] += rng.normal(0.0, sd_px, int(finite.sum()))
    return _rebuild_pose(sequence, values, sequence.time_s.copy())


def mask_ankle_keypoints(
    sequence: PoseSequence,
    fraction: float,
    rng: np.random.Generator,
) -> PoseSequence:
    """Remove both ankles on a random fraction of source frames.

    The x/y coordinates and the confidence columns are set to ``NaN`` so the
    sample is genuinely missing rather than a confident keypoint with a
    suspicious value. At least two frames stay observed for interpolation. The
    mask is sampled without replacement and is deterministic for a given rng.
    """

    _require_probability("fraction", fraction)
    if fraction >= 1.0:
        raise ValueError("fraction must be below 1")
    if fraction == 0.0:
        return sequence
    n_frames = sequence.n_frames
    n_mask = min(int(round(fraction * n_frames)), n_frames - 2)
    if n_mask <= 0:
        return sequence
    masked = rng.choice(n_frames, size=n_mask, replace=False)
    values = {
        column: np.array(array, dtype=float, copy=True) for column, array in sequence.values.items()
    }
    for column in (
        "LAnkle_x",
        "LAnkle_y",
        "LAnkle_conf",
        "RAnkle_x",
        "RAnkle_y",
        "RAnkle_conf",
    ):
        if column in values:
            values[column][masked] = np.nan
    return _rebuild_pose(sequence, values, sequence.time_s.copy())


def _shift_series(time_s: np.ndarray, values: np.ndarray, delta_s: float) -> np.ndarray:
    finite = np.isfinite(values)
    if int(finite.sum()) < 2:
        raise StageError("stress", "cannot shift a series with fewer than two finite samples")
    shifted = np.full(values.shape, np.nan, dtype=float)
    source_time = time_s[finite]
    source_values = np.asarray(values, dtype=float)[finite]
    target_time = time_s - delta_s
    inside = (target_time >= source_time[0]) & (target_time <= source_time[-1])
    shifted[inside] = np.interp(target_time[inside], source_time, source_values)
    return shifted


def shift_ankle_track(
    sequence: PoseSequence,
    side: Literal["left", "right"],
    delta_s: float,
) -> PoseSequence:
    """Shift one ankle keypoint in time while keeping its confidence in place.

    ``delta_s > 0`` delays the selected ankle relative to the other track.
    Tracker confidence is not interpolated; the confidence column stays on its
    original frames, consistent with the ingest policy that confidence is never
    resampled.
    """

    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    _require_finite("delta_s", delta_s)
    if delta_s == 0.0:
        return sequence
    prefix = "L" if side == "left" else "R"
    values = {
        column: np.array(array, dtype=float, copy=True) for column, array in sequence.values.items()
    }
    for axis in ("x", "y"):
        column = f"{prefix}Ankle_{axis}"
        if column not in values:
            raise StageError("stress", f"sequence lacks {column}")
        values[column] = _shift_series(sequence.time_s, values[column], delta_s)
    return _rebuild_pose(sequence, values, sequence.time_s.copy())


def _iqr(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    array = np.asarray(values, dtype=float)
    return float(np.quantile(array, 0.75) - np.quantile(array, 0.25))


def step_time_summary(
    rows: Sequence[tuple[np.ndarray, np.ndarray]],
) -> StepTimeSummary:
    """Summarize pooled step intervals and left-right phase offset."""

    pooled: list[float] = []
    clip_medians: list[float] = []
    offsets: list[float] = []
    for left, right in rows:
        left_times = np.asarray(left, dtype=float)
        right_times = np.asarray(right, dtype=float)
        left_times = left_times[np.isfinite(left_times)]
        right_times = right_times[np.isfinite(right_times)]
        if left_times.size + right_times.size < 2:
            continue
        merged = np.sort(np.concatenate([left_times, right_times]))
        intervals = np.diff(merged)
        intervals = intervals[intervals > 0.0]
        if intervals.size:
            pooled.extend(float(value) for value in intervals)
            clip_medians.append(float(np.median(intervals)))
        if left_times.size and right_times.size:
            for value in left_times:
                offsets.append(float(np.min(np.abs(right_times - value))))
    return StepTimeSummary(
        n_clips=len(clip_medians),
        n_step_intervals=len(pooled),
        pooled_median_s=float(np.median(pooled)) if pooled else None,
        pooled_iqr_s=_iqr(pooled),
        clip_median_median_s=float(np.median(clip_medians)) if clip_medians else None,
        clip_median_iqr_s=_iqr(clip_medians),
        left_right_offset_median_abs_s=float(np.median(offsets)) if offsets else None,
    )


def _method_metrics(
    units: Sequence[EvaluationUnit],
    method: str,
    config: EvaluationConfig,
) -> MethodStressMetrics:
    metrics = compute_metrics(units, method, config)
    label, description = METHOD_DEFINITIONS[method]
    return MethodStressMetrics(
        method=method,
        label=label,
        description=description,
        n_subjects=metrics.n_subjects,
        n_clips=metrics.n_clips,
        mae_steps_min=metrics.mae_steps_min,
        pearson_r=metrics.pearson_r,
        bland_altman_bias_steps_min=metrics.bland_altman_bias_steps_min,
        bland_altman_loa_low_steps_min=metrics.bland_altman_loa_low_steps_min,
        bland_altman_loa_high_steps_min=metrics.bland_altman_loa_high_steps_min,
        worst_subject_mae_steps_min=metrics.worst_subject_mae_steps_min,
        rank=None,
        subject_errors=tuple(sorted(metrics.subject_errors, key=lambda row: row.participant_id)),
    )


def rank_methods(
    methods: Sequence[MethodStressMetrics],
) -> tuple[tuple[MethodStressMetrics, ...], dict[str, float]]:
    """Order estimable methods and assign average ranks within a tolerance.

    A tiny difference in subject-level MAE is floating-point noise, not a real
    ranking change. Methods whose MAEs differ by at most
    ``RANK_TOLERANCE_STEPS_MIN`` share the mean of the positions they occupy,
    so a tie is not reported as a one-place movement. Oracle is not ranked.
    """

    by_code = {row.method: row for row in methods}
    ordered = sorted(
        (
            by_code[code]
            for code in RANKED_METHODS
            if code in by_code and math.isfinite(by_code[code].mae_steps_min)
        ),
        key=lambda row: (row.mae_steps_min, RANKED_METHODS.index(row.method)),
    )
    ranks: dict[str, float] = {}
    start = 0
    while start < len(ordered):
        end = start
        anchor = ordered[start].mae_steps_min
        # Compare every member with the group's smallest MAE. Comparing to the
        # previous member would let a chain of tiny differences merge methods
        # that are farther apart than the tolerance.
        while (
            end + 1 < len(ordered)
            and ordered[end + 1].mae_steps_min - anchor <= RANK_TOLERANCE_STEPS_MIN
        ):
            end += 1
        average_rank = (start + 1 + end + 1) / 2.0
        for row in ordered[start : end + 1]:
            ranks[row.method] = average_rank
        start = end + 1
    return tuple(ordered), ranks


def _top_methods(
    methods: Sequence[MethodStressMetrics],
    ranks: Mapping[str, float],
) -> tuple[str, ...]:
    """Every method tied for the best rank, in the fixed method order."""

    if not ranks:
        return ()
    best = min(ranks.values())
    return tuple(
        method
        for method in RANKED_METHODS
        if method in ranks and math.isclose(ranks[method], best, rel_tol=0.0, abs_tol=1e-12)
    )


def _fraction_range(values: Sequence[float]) -> tuple[float, float] | None:
    return (float(min(values)), float(max(values))) if values else None


def _condition_parameters(
    condition: StressCondition,
    preprocess_config: PreprocessConfig,
    event_config: EventConfig,
    analysis_rates: Sequence[float],
    window_shift_values: Sequence[float],
    window_clamped: Sequence[bool],
    drop_fractions_actual: Sequence[float],
    missing_fractions_actual: Sequence[float],
) -> ConditionParameters:
    applied_median = float(np.median(window_shift_values)) if len(window_shift_values) else None
    applied_iqr = _iqr(window_shift_values)
    clamped_fraction = float(np.mean(window_clamped)) if len(window_clamped) else None
    requested_shift = condition.window.shift_s if condition.window is not None else None
    uniform = preprocess_config.resample_to_target
    return ConditionParameters(
        preprocess=preprocess_config,
        event=event_config,
        analysis_grid="uniform_target_hz" if uniform else "source_timestamps",
        gap_fill_strategy=(
            "grid_index_after_uniform_resampling" if uniform else "source_time_linear"
        ),
        filter_design_rate_hz_median=_median_or_none(analysis_rates),
        filter_irregular_spacing=not uniform,
        peak_rule=(
            "scipy_find_peaks_distance_frames" if uniform else "greedy_prominence_time_separated"
        ),
        window=condition.window,
        window_requested_shift_s=requested_shift,
        window_applied_median_s=applied_median,
        window_applied_iqr_s=applied_iqr,
        window_clamped_fraction=clamped_fraction,
        channel_shift_s=condition.channel_shift_s,
        channel_shift_side="right" if condition.channel_shift_s != 0.0 else None,
        channel_shift_positive_means=(
            "right ankle delayed relative to left" if condition.channel_shift_s != 0.0 else None
        ),
        channel_shift_confidence_rule=(
            "confidence is not shifted and stays on its original frames"
            if condition.channel_shift_s != 0.0
            else None
        ),
        peak_min_separation_frames_at_target_hz=minimum_peak_separation_frames(
            event_config, preprocess_config.target_hz
        ),
        peak_min_separation_s=event_config.peak_min_separation_s,
        peak_prominence_sd=event_config.peak_prominence_sd,
        drop_fraction=condition.drop_fraction,
        drop_fraction_actual_median=(
            float(np.median(drop_fractions_actual)) if drop_fractions_actual else None
        ),
        drop_fraction_actual_range=_fraction_range(drop_fractions_actual),
        jitter_sd_px=condition.jitter_sd_px,
        missing_fraction=condition.missing_fraction,
        missing_fraction_actual_median=(
            float(np.median(missing_fractions_actual)) if missing_fractions_actual else None
        ),
        missing_fraction_actual_range=_fraction_range(missing_fractions_actual),
        missing_mask_rule=(
            "both ankle x/y/confidence columns set to NaN on randomly selected "
            "source frames; other joints untouched"
            if condition.missing_fraction > 0.0
            else None
        ),
        seed_rule=(
            "per clip: sha256('seed|condition_id|perturbation|clip_id') -> 32-bit int; "
            "seed is unitless"
        ),
    )


def _empty_context() -> MeasurementContext:
    return MeasurementContext(
        n_clips=0,
        coordinate_frames={},
        calibration_statuses={},
        camera_positions={},
        gap_fill_strategies={},
        source_hz_min=None,
        source_hz_median=None,
        source_hz_max=None,
        analysis_rate_hz_min=None,
        analysis_rate_hz_median=None,
        analysis_rate_hz_max=None,
        dt_iqr_s_median=None,
        gap_frac_median=None,
        dropped_frame_frac_median=None,
        left_invalid_source_frac_median=None,
        right_invalid_source_frac_median=None,
        left_edge_fill_grid_frac_median=None,
        right_edge_fill_grid_frac_median=None,
        n_source_frames_total=0,
    )


def _median_or_none(values: Sequence[float]) -> float | None:
    return float(np.median(values)) if values else None


def _min_or_none(values: Sequence[float]) -> float | None:
    return float(min(values)) if values else None


def _max_or_none(values: Sequence[float]) -> float | None:
    return float(max(values)) if values else None


def _measurement_context(
    signals: Sequence[PreprocessedSignal],
    clips: Sequence[ClipCadence],
) -> MeasurementContext:
    """Describe the units, camera, rate, and coverage behind one condition."""

    if not signals or not clips:
        return _empty_context()
    source_rates = [float(signal.features.source_hz_median) for signal in signals]
    analysis_rates = [float(signal.analysis_rate_hz) for signal in signals]
    return MeasurementContext(
        n_clips=len(clips),
        coordinate_frames=dict(sorted(Counter(clip.coordinate_frame for clip in clips).items())),
        calibration_statuses=dict(
            sorted(Counter(clip.calibration_status for clip in clips).items())
        ),
        camera_positions=dict(sorted(Counter(clip.camera_position for clip in clips).items())),
        gap_fill_strategies=dict(
            sorted(Counter(signal.gap_fill_strategy for signal in signals).items())
        ),
        source_hz_min=_min_or_none(source_rates),
        source_hz_median=_median_or_none(source_rates),
        source_hz_max=_max_or_none(source_rates),
        analysis_rate_hz_min=_min_or_none(analysis_rates),
        analysis_rate_hz_median=_median_or_none(analysis_rates),
        analysis_rate_hz_max=_max_or_none(analysis_rates),
        dt_iqr_s_median=_median_or_none([float(signal.features.dt_iqr_s) for signal in signals]),
        gap_frac_median=_median_or_none([float(signal.features.gap_frac) for signal in signals]),
        dropped_frame_frac_median=_median_or_none(
            [float(signal.features.dropped_frame_frac) for signal in signals]
        ),
        left_invalid_source_frac_median=_median_or_none(
            [float(signal.features.left_invalid_source_frac) for signal in signals]
        ),
        right_invalid_source_frac_median=_median_or_none(
            [float(signal.features.right_invalid_source_frac) for signal in signals]
        ),
        left_edge_fill_grid_frac_median=_median_or_none(
            [float(signal.features.left_edge_fill_grid_frac) for signal in signals]
        ),
        right_edge_fill_grid_frac_median=_median_or_none(
            [float(signal.features.right_edge_fill_grid_frac) for signal in signals]
        ),
        n_source_frames_total=int(sum(signal.features.n_source_frames for signal in signals)),
    )


def _empty_summary(
    condition: StressCondition,
    parameters: ConditionParameters,
    n_clips_total: int,
    reason: str,
    context: MeasurementContext,
) -> ConditionSummary:
    return ConditionSummary(
        condition_id=condition.condition_id,
        family=condition.family,
        control_id=condition.control_id,
        description=condition.description,
        parameters=parameters,
        context=context,
        n_clips_total=n_clips_total,
        n_clips_accepted=0,
        n_clips_rejected=0,
        n_stage_failures=0,
        n_stage_failure_clips=0,
        stage_failures_by_stage={},
        stage_failure_examples=(),
        n_common_mode_failures=0,
        common_mode_failure_examples=(),
        status_counts={},
        detail_counts={},
        signal_kind_counts={},
        n_events_total=0,
        n_events_left_total=0,
        n_events_right_total=0,
        n_events_median_per_clip=None,
        n_events_iqr_per_clip=None,
        n_events_total_all_clips=0,
        n_events_left_total_all_clips=0,
        n_events_right_total_all_clips=0,
        n_events_median_per_clip_all_clips=None,
        clip_cadence_median_steps_min=None,
        clip_cadence_iqr_steps_min=None,
        step_time=StepTimeSummary(0, 0, None, None, None, None, None),
        n_fusion_clips=0,
        common_mode_risk_fraction_fusion_clips=None,
        ess_below_minimum_fraction_fusion_clips=None,
        abstain_fraction_fusion_clips=None,
        mean_ess=None,
        median_ess=None,
        n_single_model_clips=0,
        n_complete_case_clips=0,
        n_complete_case_subjects=0,
        complete_case_clip_keys=(),
        complete_case_participants=(),
        methods=(),
        ranking=(),
        not_estimable_reason=reason,
        vs_control=None,
    )


def evaluate_condition(
    sequences: Mapping[str, PoseSequence],
    reference_cadence: Mapping[str, float],
    condition: StressCondition,
    config: StressConfig | None = None,
    *,
    reliability_config: ReliabilityConfig | None = None,
    fusion_config: FusionConfig | None = None,
    evaluation_config: EvaluationConfig | None = None,
) -> ConditionSummary:
    """Run one perturbation condition through the full measurement stack.

    Stage failures before a cadence exists are kept separate from failures of
    the common-mode observation, so a preprocessing rejection is not reported
    as a fusion failure. Event counts are reported over accepted clips as the
    primary denominator and over every clip that produced events as a
    diagnostic denominator.
    """

    config = config or StressConfig()
    reliability_config = reliability_config or ReliabilityConfig()
    fusion_config = fusion_config or FusionConfig()
    evaluation_config = evaluation_config or EvaluationConfig()
    if not sequences:
        raise StageError("stress", "no pose sequences to evaluate")
    missing_references = sorted(
        {sequence.participant_id for sequence in sequences.values()} - set(reference_cadence)
    )
    if missing_references:
        raise StageError("stress", f"missing reference cadence for {missing_references}")

    preprocess_config = condition.preprocess_config(target_hz=config.target_hz)
    event_config = condition.event_config()
    clips: list[ClipCadence] = []
    accepted: list[ClipCadence] = []
    accepted_keys: list[str] = []
    clips_for_context: list[ClipCadence] = []
    signals_for_context: list[PreprocessedSignal] = []
    fusion_clips: list[ClipCadence] = []
    observations = []
    events_by_clip: dict[str, GaitEvents] = {}
    stage_failures: list[StressFailure] = []
    common_mode_failures: list[StressFailure] = []
    window_shift_values: list[float] = []
    window_clamped: list[bool] = []
    drop_fractions_actual: list[float] = []
    missing_fractions_actual: list[float] = []
    signal_kinds: Counter[str] = Counter()

    for clip_id in sorted(sequences):
        source = sequences[clip_id]
        perturbed = source
        try:
            if condition.window is not None:
                bounds = window_bounds(source, condition.window)
                window_shift_values.append(bounds.applied_shift_s)
                window_clamped.append(bounds.clamped)
                try:
                    perturbed = slice_pose_sequence(perturbed, bounds.start_s, bounds.end_s)
                except PoseValidationError as exc:
                    stage_failures.append(
                        StressFailure(clip_id, source.source_path.name, "window", str(exc))
                    )
                    continue
            if condition.drop_fraction > 0.0:
                rng = np.random.default_rng(
                    derive_seed(config.seed, condition.condition_id, "drop", clip_id)
                )
                frames_before = perturbed.n_frames
                perturbed = drop_frames(perturbed, condition.drop_fraction, rng)
                drop_fractions_actual.append(1.0 - perturbed.n_frames / frames_before)
            if condition.jitter_sd_px > 0.0:
                rng = np.random.default_rng(
                    derive_seed(config.seed, condition.condition_id, "jitter", clip_id)
                )
                perturbed = add_ankle_jitter(perturbed, condition.jitter_sd_px, rng)
            if condition.missing_fraction > 0.0:
                rng = np.random.default_rng(
                    derive_seed(config.seed, condition.condition_id, "missing", clip_id)
                )
                before = perturbed.values["LAnkle_y"]
                perturbed = mask_ankle_keypoints(perturbed, condition.missing_fraction, rng)
                after = perturbed.values["LAnkle_y"]
                newly_missing = int(np.sum(np.isfinite(before) & ~np.isfinite(after)))
                if before.size:
                    missing_fractions_actual.append(newly_missing / before.size)
            if condition.channel_shift_s != 0.0:
                perturbed = shift_ankle_track(perturbed, "right", condition.channel_shift_s)
            signal = preprocess(perturbed, preprocess_config)
            signal_kinds[signal.signal_kind] += 1
            events = detect_gait_events(signal, event_config)
            clip = summarize_clip(signal, events)
        except StageError as exc:
            stage_failures.append(
                StressFailure(clip_id, source.source_path.name, exc.stage, exc.reason)
            )
            continue

        clips.append(clip)
        clips_for_context.append(clip)
        signals_for_context.append(signal)
        if clip.status != "ok" or clip.cadence_steps_min is None:
            continue
        events_by_clip[clip_id] = events
        accepted.append(clip)
        accepted_keys.append(clip_id)
        try:
            observations.append(pose_common_mode_observation(perturbed, fusion_config))
        except StageError as exc:
            common_mode_failures.append(
                StressFailure(clip_id, source.source_path.name, exc.stage, exc.reason)
            )
            continue
        fusion_clips.append(clip)

    parameters = _condition_parameters(
        condition,
        preprocess_config,
        event_config,
        [signal.analysis_rate_hz for signal in signals_for_context],
        window_shift_values,
        window_clamped,
        drop_fractions_actual,
        missing_fractions_actual,
    )
    context = _measurement_context(signals_for_context, clips_for_context)
    if not clips:
        summary = _empty_summary(
            condition,
            parameters,
            len(sequences),
            "every clip failed before producing a cadence",
            context,
        )
        return replace(
            summary,
            n_stage_failures=len(stage_failures),
            n_stage_failure_clips=len({row.clip_id for row in stage_failures}),
            stage_failures_by_stage=dict(
                sorted(Counter(row.stage for row in stage_failures).items())
            ),
            stage_failure_examples=tuple(stage_failures[:20]),
            n_common_mode_failures=len(common_mode_failures),
            common_mode_failure_examples=tuple(common_mode_failures[:20]),
        )

    status_counts = Counter(clip.status for clip in clips)
    detail_counts = Counter(clip.detail for clip in clips if clip.detail is not None)
    cadences = [
        float(clip.cadence_steps_min) for clip in accepted if clip.cadence_steps_min is not None
    ]
    accepted_event_counts = [clip.n_events for clip in accepted]
    all_event_counts = [clip.n_events for clip in clips]
    step_rows = [
        (
            events_by_clip[key].left.peak_times_s,
            events_by_clip[key].right.peak_times_s,
        )
        for key in accepted_keys
        if key in events_by_clip
    ]

    methods: tuple[MethodStressMetrics, ...] = ()
    ranking: tuple[str, ...] = ()
    not_estimable_reason: str | None = None
    fusion_result = None
    n_complete_case_clips = 0
    n_complete_case_subjects = 0
    complete_case_clip_keys: tuple[str, ...] = ()
    complete_case_participants: tuple[str, ...] = ()
    if not accepted:
        not_estimable_reason = "no accepted cadence"
    elif not fusion_clips:
        not_estimable_reason = "no accepted clips with common-mode observations"
    else:
        features = build_features(fusion_clips)
        if not features:
            not_estimable_reason = "no accepted clips entered the reliability feature table"
        else:
            try:
                predictions = loso_predict(features, reference_cadence, reliability_config)
                fusion_result = evaluate_fusion(predictions, observations, fusion_config)
            except StageError as exc:
                not_estimable_reason = f"{exc.stage}: {exc.reason}"
            else:
                records = [
                    FusionClipRecord(
                        clip_key=clip.clip_key,
                        participant_id=clip.participant_id,
                        models=clip.models,
                        cadence_steps_min=clip.cadence_steps_min,
                        fused_cadence_steps_min=clip.fused_cadence_steps_min,
                        predicted_error_steps_min=clip.predicted_error_steps_min,
                        ess=clip.ess,
                        flags=clip.flags,
                    )
                    for clip in fusion_result.clips
                ]
                try:
                    units, _ = build_units(records, predictions, evaluation_config)
                except StageError as exc:
                    not_estimable_reason = f"evaluation: {exc.reason}"
                else:
                    n_complete_case_clips = len(units)
                    complete_case_clip_keys = tuple(sorted(unit.clip_key for unit in units))
                    complete_case_participants = tuple(
                        sorted({unit.participant_id for unit in units})
                    )
                    n_complete_case_subjects = len(complete_case_participants)
                    try:
                        methods = tuple(
                            _method_metrics(units, method, evaluation_config)
                            for method in METHOD_CODES
                        )
                    except StageError as exc:
                        not_estimable_reason = f"evaluation: {exc.reason}"
                    else:
                        ranked, ranks = rank_methods(methods)
                        methods = tuple(replace(row, rank=ranks.get(row.method)) for row in methods)
                        ranking = tuple(row.method for row in ranked)

    fused = fusion_result.clips if fusion_result is not None else ()
    n_fusion_clips = len(fused)
    common_mode_risk_fraction = (
        float(np.mean([clip.common_mode_risk for clip in fused])) if fused else None
    )
    ess_below_fraction = (
        float(np.mean([clip.ess_below_minimum for clip in fused])) if fused else None
    )
    abstain_fraction = (
        float(np.mean([clip.excluded_at_80_percent for clip in fused])) if fused else None
    )
    ess_values = [clip.ess for clip in fused]

    return ConditionSummary(
        condition_id=condition.condition_id,
        family=condition.family,
        control_id=condition.control_id,
        description=condition.description,
        parameters=parameters,
        context=context,
        n_clips_total=len(sequences),
        n_clips_accepted=len(accepted),
        n_clips_rejected=len(clips) - len(accepted),
        n_stage_failures=len(stage_failures),
        n_stage_failure_clips=len({row.clip_id for row in stage_failures}),
        stage_failures_by_stage=dict(sorted(Counter(row.stage for row in stage_failures).items())),
        stage_failure_examples=tuple(stage_failures[:20]),
        n_common_mode_failures=len(common_mode_failures),
        common_mode_failure_examples=tuple(common_mode_failures[:20]),
        status_counts=dict(sorted(status_counts.items())),
        detail_counts=dict(sorted(detail_counts.items())),
        signal_kind_counts=dict(sorted(signal_kinds.items())),
        n_events_total=int(sum(accepted_event_counts)),
        n_events_left_total=int(sum(clip.n_events_left for clip in accepted)),
        n_events_right_total=int(sum(clip.n_events_right for clip in accepted)),
        n_events_median_per_clip=(
            float(np.median(accepted_event_counts)) if accepted_event_counts else None
        ),
        n_events_iqr_per_clip=_iqr(accepted_event_counts),
        n_events_total_all_clips=int(sum(all_event_counts)),
        n_events_left_total_all_clips=int(sum(clip.n_events_left for clip in clips)),
        n_events_right_total_all_clips=int(sum(clip.n_events_right for clip in clips)),
        n_events_median_per_clip_all_clips=(
            float(np.median(all_event_counts)) if all_event_counts else None
        ),
        clip_cadence_median_steps_min=float(np.median(cadences)) if cadences else None,
        clip_cadence_iqr_steps_min=_iqr(cadences),
        step_time=step_time_summary(step_rows),
        n_fusion_clips=n_fusion_clips,
        common_mode_risk_fraction_fusion_clips=common_mode_risk_fraction,
        ess_below_minimum_fraction_fusion_clips=ess_below_fraction,
        abstain_fraction_fusion_clips=abstain_fraction,
        mean_ess=float(np.mean(ess_values)) if ess_values else None,
        median_ess=float(np.median(ess_values)) if ess_values else None,
        n_single_model_clips=sum(len(clip.models) == 1 for clip in fused),
        n_complete_case_clips=n_complete_case_clips,
        n_complete_case_subjects=n_complete_case_subjects,
        complete_case_clip_keys=complete_case_clip_keys,
        complete_case_participants=complete_case_participants,
        methods=methods,
        ranking=ranking,
        not_estimable_reason=not_estimable_reason,
        vs_control=None,
    )


def _compare_conditions(
    control: ConditionSummary,
    condition: ConditionSummary,
    reference_cadence: Mapping[str, float],
) -> ControlComparison:
    """Paired method changes from a condition to its explicit control."""

    control_methods = {row.method: row for row in control.methods}
    condition_methods = {row.method: row for row in condition.methods}
    changes: list[MethodChange] = []
    for method in RANKED_METHODS:
        left = control_methods.get(method)
        right = condition_methods.get(method)
        control_estimate = (
            {row.participant_id: row.estimated_cadence_steps_min for row in left.subject_errors}
            if left is not None
            else {}
        )
        condition_estimate = (
            {row.participant_id: row.estimated_cadence_steps_min for row in right.subject_errors}
            if right is not None
            else {}
        )
        common_subjects = sorted(set(control_estimate) & set(condition_estimate))
        missing_references = [
            participant for participant in common_subjects if participant not in reference_cadence
        ]
        if missing_references:
            raise StageError(
                "stress",
                f"paired comparison for {method} lacks reference cadence for {missing_references}",
            )
        subject_change = (
            float(
                np.mean(
                    [
                        abs(control_estimate[participant] - condition_estimate[participant])
                        for participant in common_subjects
                    ]
                )
            )
            if common_subjects
            else None
        )
        paired_control_mae = (
            float(
                np.mean(
                    [
                        abs(control_estimate[participant] - reference_cadence[participant])
                        for participant in common_subjects
                    ]
                )
            )
            if common_subjects
            else None
        )
        paired_condition_mae = (
            float(
                np.mean(
                    [
                        abs(condition_estimate[participant] - reference_cadence[participant])
                        for participant in common_subjects
                    ]
                )
            )
            if common_subjects
            else None
        )
        paired_delta = (
            paired_condition_mae - paired_control_mae
            if paired_condition_mae is not None and paired_control_mae is not None
            else None
        )
        unpaired_delta = (
            right.mae_steps_min - left.mae_steps_min
            if left is not None and right is not None
            else None
        )
        control_rank = left.rank if left is not None else None
        condition_rank = right.rank if right is not None else None
        rank_delta = (
            condition_rank - control_rank
            if control_rank is not None and condition_rank is not None
            else None
        )
        changes.append(
            MethodChange(
                method=method,
                control_mae_steps_min=left.mae_steps_min if left is not None else None,
                condition_mae_steps_min=right.mae_steps_min if right is not None else None,
                mae_delta_unpaired_steps_min=unpaired_delta,
                paired_subject_mae_control_steps_min=paired_control_mae,
                paired_subject_mae_condition_steps_min=paired_condition_mae,
                paired_subject_mae_delta_steps_min=paired_delta,
                subject_estimate_change_mae_steps_min=subject_change,
                n_subjects_common=len(common_subjects),
                control_n_clips=left.n_clips if left is not None else None,
                condition_n_clips=right.n_clips if right is not None else None,
                paired_control_n_clips=(
                    sum(
                        row.n_clips
                        for row in left.subject_errors
                        if row.participant_id in set(common_subjects)
                    )
                    if left is not None
                    else None
                ),
                paired_condition_n_clips=(
                    sum(
                        row.n_clips
                        for row in right.subject_errors
                        if row.participant_id in set(common_subjects)
                    )
                    if right is not None
                    else None
                ),
                control_rank=control_rank,
                condition_rank=condition_rank,
                rank_delta=rank_delta,
            )
        )

    common_methods = [
        method
        for method in RANKED_METHODS
        if method in control_methods
        and method in condition_methods
        and math.isfinite(control_methods[method].mae_steps_min)
        and math.isfinite(condition_methods[method].mae_steps_min)
    ]
    if len(common_methods) >= 2:
        control_mae = np.asarray(
            [control_methods[method].mae_steps_min for method in common_methods],
            dtype=float,
        )
        condition_mae = np.asarray(
            [condition_methods[method].mae_steps_min for method in common_methods],
            dtype=float,
        )
        rank_spearman = spearman(control_mae, condition_mae)
    else:
        rank_spearman = None

    rank_deltas = [abs(row.rank_delta) for row in changes if row.rank_delta is not None]
    control_top = _top_methods(
        control.methods,
        {row.method: row.rank for row in control.methods if row.rank is not None},
    )
    condition_top = _top_methods(
        condition.methods,
        {row.method: row.rank for row in condition.methods if row.rank is not None},
    )
    if not control_top or not condition_top:
        top_method_changed: bool | None = None
    else:
        top_method_changed = control_top != condition_top
    return ControlComparison(
        control_id=control.condition_id,
        rank_spearman=rank_spearman,
        max_abs_rank_delta=max(rank_deltas) if rank_deltas else None,
        control_top_methods=control_top,
        condition_top_methods=condition_top,
        top_method_changed=top_method_changed,
        method_changes=tuple(changes),
    )


def top_ranked_methods(condition: ConditionSummary) -> tuple[str, ...]:
    """Every method tied for the best rank in one condition."""

    return _top_methods(
        condition.methods,
        {row.method: row.rank for row in condition.methods if row.rank is not None},
    )


def _float_match(expected: Any, observed: Any, tolerance: float) -> bool:
    if expected is None or observed is None:
        return expected is None and observed is None
    try:
        expected_value = float(expected)
        observed_value = float(observed)
    except (TypeError, ValueError):
        return False
    if not math.isfinite(expected_value) or not math.isfinite(observed_value):
        return expected_value == observed_value
    return abs(expected_value - observed_value) <= tolerance


def _subject_errors_match(
    expected: Sequence[Mapping[str, Any]],
    observed: Sequence[SubjectError],
    tolerance: float,
) -> dict[str, Any]:
    expected_by_id = {str(row["participant_id"]): row for row in expected}
    observed_by_id = {row.participant_id: row for row in observed}
    mismatches: list[dict[str, Any]] = []
    for participant_id in sorted(set(expected_by_id) | set(observed_by_id)):
        expected_row = expected_by_id.get(participant_id)
        observed_row = observed_by_id.get(participant_id)
        if expected_row is None or observed_row is None:
            mismatches.append({"participant_id": participant_id, "reason": "missing_subject"})
            continue
        fields = {
            "n_clips": (
                int(expected_row["n_clips"]),
                observed_row.n_clips,
            ),
            "estimated_cadence_steps_min": (
                expected_row["estimated_cadence_steps_min"],
                observed_row.estimated_cadence_steps_min,
            ),
            "reference_cadence_steps_min": (
                expected_row["reference_cadence_steps_min"],
                observed_row.reference_cadence_steps_min,
            ),
            "abs_error_steps_min": (
                expected_row["abs_error_steps_min"],
                observed_row.abs_error_steps_min,
            ),
        }
        bad_fields = [
            name
            for name, (expected_value, observed_value) in fields.items()
            if not _float_match(expected_value, observed_value, tolerance)
        ]
        if bad_fields:
            mismatches.append({"participant_id": participant_id, "fields": bad_fields})
    return {
        "identities_match": set(expected_by_id) == set(observed_by_id),
        "expected_subjects": sorted(expected_by_id),
        "observed_subjects": sorted(observed_by_id),
        "mismatches": mismatches[:20],
        "n_mismatches": len(mismatches),
        "match": not mismatches and set(expected_by_id) == set(observed_by_id),
    }


def _expected_ranking(rows: Mapping[str, Mapping[str, Any]]) -> tuple[str, ...]:
    ranked = [
        (float(rows[method]["mae_steps_min"]), method)
        for method in RANKED_METHODS
        if method in rows and math.isfinite(float(rows[method]["mae_steps_min"]))
    ]
    return tuple(
        method
        for _, method in sorted(ranked, key=lambda item: (item[0], RANKED_METHODS.index(item[1])))
    )


def compare_clean_to_internal(
    clean: ConditionSummary,
    internal_payload: Mapping[str, Any],
    *,
    tolerance: float,
    source: str = "results/internal.json",
) -> dict[str, Any]:
    """Compare the clean stress condition with the canonical internal run.

    Matching MAE alone is too weak: a clean re-run must reproduce the method
    labels, subject identities, clip counts, Pearson r, Bland-Altman limits,
    worst-subject error, complete-case clip keys, and ranking that the internal
    experiment published. Every field is checked within ``tolerance`` for
    floats and exactly for counts and identities.
    """

    internal_rows = internal_payload.get("coverage_100")
    if not isinstance(internal_rows, list) or not internal_rows:
        raise StageError("stress", "internal artefact has no coverage_100 rows")
    expected = {str(row["method"]): row for row in internal_rows}
    observed = {row.method: row for row in clean.methods}
    float_fields = (
        "mae_steps_min",
        "pearson_r",
        "bland_altman_bias_steps_min",
        "bland_altman_loa_low_steps_min",
        "bland_altman_loa_high_steps_min",
        "worst_subject_mae_steps_min",
    )
    int_fields = ("n_subjects", "n_clips")
    methods: list[dict[str, Any]] = []
    mae_deltas: list[float] = []
    for method in METHOD_CODES:
        expected_row = expected.get(method)
        observed_row = observed.get(method)
        field_matches: dict[str, bool] = {}
        field_values: dict[str, dict[str, Any]] = {}
        for field in float_fields + int_fields + ("label", "description"):
            expected_value: Any = None
            observed_value: Any = None
            if isinstance(expected_row, Mapping) and field in expected_row:
                expected_value = expected_row[field]
            if observed_row is not None:
                observed_value = getattr(observed_row, field)
            if field in float_fields:
                match = _float_match(expected_value, observed_value, tolerance)
            else:
                match = expected_value == observed_value
            field_matches[field] = match
            field_values[field] = {
                "expected": expected_value,
                "observed": observed_value,
            }
            if (
                field == "mae_steps_min"
                and expected_value is not None
                and observed_value is not None
            ):
                mae_deltas.append(abs(float(observed_value) - float(expected_value)))
        expected_subjects = (
            expected_row.get("subject_errors", []) if isinstance(expected_row, Mapping) else []
        )
        subject_errors = _subject_errors_match(
            expected_subjects,
            observed_row.subject_errors if observed_row is not None else (),
            tolerance,
        )
        methods.append(
            {
                "method": method,
                "fields": field_values,
                "field_matches": field_matches,
                "subject_errors": subject_errors,
                "fields_match": all(field_matches.values()),
                "match": all(field_matches.values()) and subject_errors["match"],
            }
        )

    expected_clip_keys = [str(key) for key in internal_payload.get("complete_case_clip_keys", [])]
    observed_clip_keys = list(clean.complete_case_clip_keys)
    expected_participants = [
        str(participant) for participant in internal_payload.get("complete_case_participants", [])
    ]
    observed_participants = list(clean.complete_case_participants)
    complete_case = {
        "expected_clips": internal_payload.get("n_complete_case_clips"),
        "observed_clips": clean.n_complete_case_clips,
        "clips_match": clean.n_complete_case_clips == internal_payload.get("n_complete_case_clips"),
        "expected_subjects": internal_payload.get("n_complete_case_subjects"),
        "observed_subjects": clean.n_complete_case_subjects,
        "subjects_match": (
            clean.n_complete_case_subjects == internal_payload.get("n_complete_case_subjects")
        ),
        "clip_keys_match": sorted(expected_clip_keys) == sorted(observed_clip_keys),
        "participant_ids_match": sorted(expected_participants) == sorted(observed_participants),
        "missing_expected_clip_keys": sorted(set(expected_clip_keys) - set(observed_clip_keys))[
            :20
        ],
        "unexpected_clip_keys": sorted(set(observed_clip_keys) - set(expected_clip_keys))[:20],
    }
    complete_case["match"] = all(
        [
            complete_case["clips_match"],
            complete_case["subjects_match"],
            complete_case["clip_keys_match"],
            complete_case["participant_ids_match"],
        ]
    )
    expected_ranking = _expected_ranking(expected)
    ranking = {
        "expected": list(expected_ranking),
        "observed": list(clean.ranking),
        "match": tuple(clean.ranking) == expected_ranking,
    }
    return {
        "source": source,
        "tolerance_steps_min": tolerance,
        "methods": methods,
        "max_abs_mae_delta_steps_min": max(mae_deltas) if mae_deltas else None,
        "all_method_fields_match": all(bool(row["fields_match"]) for row in methods),
        "all_method_subject_errors_match": all(
            bool(row["subject_errors"]["match"]) for row in methods
        ),
        "all_methods_match": all(bool(row["match"]) for row in methods),
        "complete_case": complete_case,
        "ranking": ranking,
        "match": (
            all(bool(row["match"]) for row in methods)
            and complete_case["match"]
            and ranking["match"]
        ),
    }


def evaluate_stress(
    sequences: Mapping[str, PoseSequence],
    reference_cadence: Mapping[str, float],
    conditions: Sequence[StressCondition] | None = None,
    config: StressConfig | None = None,
    *,
    reliability_config: ReliabilityConfig | None = None,
    fusion_config: FusionConfig | None = None,
    evaluation_config: EvaluationConfig | None = None,
) -> StressReport:
    """Evaluate every condition and attach control deltas and rankings."""

    config = config or StressConfig()
    reliability_config = reliability_config or ReliabilityConfig()
    fusion_config = fusion_config or FusionConfig()
    evaluation_config = evaluation_config or EvaluationConfig()
    resolved = tuple(conditions) if conditions is not None else default_conditions(config)
    if not resolved:
        raise StageError("stress", "no stress conditions")
    ids = [condition.condition_id for condition in resolved]
    if len(set(ids)) != len(ids):
        raise StageError("stress", "duplicate stress condition id")

    completed: dict[str, ConditionSummary] = {}
    summaries: list[ConditionSummary] = []
    for condition in resolved:
        if condition.control_id is not None and condition.control_id not in completed:
            raise StageError(
                "stress",
                f"control {condition.control_id!r} for {condition.condition_id!r} "
                "must name an earlier condition",
            )
        summary = evaluate_condition(
            sequences,
            reference_cadence,
            condition,
            config,
            reliability_config=reliability_config,
            fusion_config=fusion_config,
            evaluation_config=evaluation_config,
        )
        if condition.control_id is not None:
            summary = replace(
                summary,
                vs_control=_compare_conditions(
                    completed[condition.control_id],
                    summary,
                    reference_cadence,
                ),
            )
        completed[condition.condition_id] = summary
        summaries.append(summary)

    unique_clips = {
        clip_key(
            sequence.participant_id,
            sequence.camera_position,
            sequence.walking_direction,
            sequence.trial_index,
        )
        for sequence in sequences.values()
    }
    participants = {sequence.participant_id for sequence in sequences.values()}
    return StressReport(
        conditions=tuple(summaries),
        config=config,
        reference_cadence_steps_min={
            participant: float(value) for participant, value in sorted(reference_cadence.items())
        },
        n_clips_total=len(sequences),
        n_unique_clips=len(unique_clips),
        n_participants=len(participants),
    )
