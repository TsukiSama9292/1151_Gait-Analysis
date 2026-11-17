from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import find_peaks

from .preprocessing import PreprocessedSignal, SignalFeatures

EventStatus = Literal["ok", "no_periodicity", "invalid_events"]
EVENT_STATUSES: tuple[EventStatus, ...] = ("ok", "no_periodicity", "invalid_events")


@dataclass(frozen=True)
class EventConfig:
    """Peak, periodicity, and plausibility rules for gait events.

    The defaults reproduce the TOAGA pilot: a local maximum of the band-passed
    ankle y, at least 0.5 s apart, with prominence ``0.30 * SD``. A clip is
    accepted only when both sides show a periodicity peak of at least ``0.20``
    in the ``(0.4, 2.0)`` s lag window, each side has at least three peaks, at
    least four pooled stride intervals fall in ``[stride_min_s, stride_max_s]``,
    and the median stride is inside those bounds.

    ``peak_min_separation_s`` is converted to grid frames with the target rate
    recorded by the preprocessing stage. At 30 Hz it is 15 frames, matching the
    pilot; a different target rate changes the frame count rather than silently
    reinterpreting the separation. On the native-timestamp path the frame
    conversion is only an initial screen; the final peaks are kept at least
    ``peak_min_separation_s`` apart in real time.

    Absolute event-count windows are deliberately not part of the rule: the
    clip length varies from 3.8 s to 20.8 s, so a fixed count would reject
    valid short clips and long clips alike. ``n_events`` is still recorded per
    clip.

    Rejection reasons are ordered: periodicity is checked first, then the
    per-side event count, then pooled stride count. A clip that fails both
    periodicity and event count is reported as ``no_periodicity`` so the
    reason names the earliest failed screen.
    """

    peak_min_separation_s: float = 0.5
    peak_prominence_sd: float = 0.30
    min_events_per_side: int = 3
    min_stride_intervals: int = 4
    stride_min_s: float = 0.5
    stride_max_s: float = 2.5
    acf_min_lag_s: float = 0.4
    acf_max_lag_s: float = 2.0
    acf_min_peak: float = 0.20

    def __post_init__(self) -> None:
        _require_positive_finite("peak_min_separation_s", self.peak_min_separation_s)
        _require_positive_finite("peak_prominence_sd", self.peak_prominence_sd)
        if self.min_events_per_side < 1:
            raise ValueError("min_events_per_side must be at least 1")
        if self.min_stride_intervals < 1:
            raise ValueError("min_stride_intervals must be at least 1")
        _require_positive_finite("stride_min_s", self.stride_min_s)
        _require_positive_finite("stride_max_s", self.stride_max_s)
        if not self.stride_min_s < self.stride_max_s:
            raise ValueError("stride_min_s must be below stride_max_s")
        _require_positive_finite("acf_min_lag_s", self.acf_min_lag_s)
        _require_positive_finite("acf_max_lag_s", self.acf_max_lag_s)
        if not self.acf_min_lag_s < self.acf_max_lag_s:
            raise ValueError("acf_min_lag_s must be below acf_max_lag_s")
        if not 0.0 <= self.acf_min_peak < 1.0:
            raise ValueError("acf_min_peak must be within [0, 1)")


def _require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")


def minimum_peak_separation_frames(config: EventConfig, rate_hz: float) -> int:
    """Convert the seconds-based peak separation to grid frames.

    Keeping the rule in seconds means a non-30 Hz target changes the frame
    count instead of silently changing the physical separation. The value is
    rounded to the nearest frame and floored at one.
    """

    if not math.isfinite(rate_hz) or rate_hz <= 0.0:
        raise ValueError("rate_hz must be a finite positive number")
    return max(1, int(round(config.peak_min_separation_s * rate_hz)))


@dataclass(frozen=True, eq=False)
class SideEvents:
    side: Literal["left", "right"]
    peak_indices: np.ndarray
    peak_times_s: np.ndarray
    stride_intervals_s: np.ndarray
    n_out_of_range_intervals: int
    acf_peak: float

    @property
    def n_events(self) -> int:
        return int(self.peak_indices.size)


@dataclass(frozen=True, eq=False)
class GaitEvents:
    config: EventConfig
    left: SideEvents
    right: SideEvents
    status: EventStatus
    detail: str | None
    stride_s: float | None
    cadence_steps_min: float | None

    @property
    def n_events(self) -> int:
        return self.left.n_events + self.right.n_events

    @property
    def stride_intervals_s(self) -> np.ndarray:
        return np.concatenate([self.left.stride_intervals_s, self.right.stride_intervals_s])

    @property
    def n_out_of_range_intervals(self) -> int:
        return self.left.n_out_of_range_intervals + self.right.n_out_of_range_intervals


def clip_key(
    participant_id: str,
    camera_position: str,
    walking_direction: str,
    trial_index: int,
) -> str:
    """Model-free identity of one recording clip.

    The released file name embeds the pose model, so it cannot be used to count
    clips: one recording appears once per model. This key names the recording
    and stays identical across the models that processed it.
    """

    return f"{participant_id}|{camera_position}|{walking_direction}|{trial_index}"


@dataclass(frozen=True)
class ClipCadence:
    """Clip-level result plus the preprocessing diagnostics it depends on.

    ``clip_id`` keeps the released file name for traceability, including the
    model. ``clip_key`` is the model-free recording identity and is the correct
    unit for coverage and clip counts. ``status`` is the exclusion reason when
    not ``ok``.

    ``stride_outside_periodicity_support`` is true when a plausible stride is
    longer than the shorter of the ACF window and the high-pass period. The
    pilot accepts strides up to 2.5 s while its ACF window ends at 2.0 s and the
    0.5 Hz high-pass attenuates periods above 2.0 s, so such a clip is kept for
    parity but the reduced support is explicit instead of silent.

    ``n_events`` and ``acf_peak`` are stored fields rather than computed
    properties. The parity artefact serialises this dataclass with
    ``dataclasses.asdict``, which ignores properties, and a rejected clip's
    pooled totals cannot be recovered from a missing pilot reference. Storing
    them keeps every row self-describing; ``__post_init__`` rejects a row whose
    pooled value disagrees with its left and right values.

    ``target_hz`` is the configured analysis-grid rate; ``analysis_rate_hz`` is
    the rate actually used for peak spacing and ACF lag labels. On the main
    path they are equal. On the native-timestamp sensitivity path ``target_hz``
    stays at the configured 30 Hz while ``analysis_rate_hz`` is the median
    source rate.
    """

    clip_id: str
    clip_key: str
    participant_id: str
    model: str
    camera_position: str
    walking_direction: str
    trial_index: int
    status: EventStatus
    detail: str | None
    n_events_left: int
    n_events_right: int
    n_events: int
    n_stride_intervals: int
    n_out_of_range_intervals_left: int
    n_out_of_range_intervals_right: int
    acf_left: float
    acf_right: float
    acf_peak: float
    stride_s: float | None
    cadence_steps_min: float | None
    target_hz: float
    analysis_rate_hz: float
    coordinate_frame: str
    signal_kind: str
    time_origin: str
    source_time_offset_s: float
    calibration_status: str
    stride_outside_periodicity_support: bool
    features: SignalFeatures

    def __post_init__(self) -> None:
        expected_events = self.n_events_left + self.n_events_right
        if self.n_events != expected_events:
            raise ValueError(
                f"n_events {self.n_events} does not equal left + right ({expected_events})"
            )
        expected_acf = min(self.acf_left, self.acf_right)
        if self.acf_peak != expected_acf:
            raise ValueError(
                f"acf_peak {self.acf_peak} does not equal min(left, right) ({expected_acf})"
            )
        if self.source_time_offset_s != self.features.source_time_offset_s:
            raise ValueError(
                "source_time_offset_s disagrees with features.source_time_offset_s "
                f"({self.source_time_offset_s} vs {self.features.source_time_offset_s})"
            )


@dataclass(frozen=True)
class SubjectCadence:
    """Median of accepted clip cadences per participant and model.

    The pilot pools camera positions into one subject value. ``camera_positions``
    records which views contributed so that pooling is visible in the report
    instead of being inferred from the clip table.
    """

    participant_id: str
    model: str
    n_clips: int
    n_accepted: int
    cadence_steps_min: float | None
    camera_positions: tuple[str, ...] = ()


def detect_gait_events(
    signal: PreprocessedSignal,
    config: EventConfig = EventConfig(),
) -> GaitEvents:
    """Detect heel-strike peaks and derive cadence from the median stride.

    The ankle y signal is already interpolated, resampled, and zero-phase
    band-passed by the preprocessing stage. This function does not smooth or
    interpolate further.
    """

    rate_hz = float(signal.analysis_rate_hz)
    uniform_grid = signal.analysis_grid == "uniform_target_hz"
    left = _side_events(
        "left", signal.left_ankle_y_px, signal.time_s, rate_hz, uniform_grid, config
    )
    right = _side_events(
        "right", signal.right_ankle_y_px, signal.time_s, rate_hz, uniform_grid, config
    )

    if min(left.acf_peak, right.acf_peak) < config.acf_min_peak:
        return _rejected(config, left, right, "no_periodicity", None)

    if left.n_events < config.min_events_per_side:
        return _rejected(config, left, right, "invalid_events", "too_few_events:left")
    if right.n_events < config.min_events_per_side:
        return _rejected(config, left, right, "invalid_events", "too_few_events:right")

    intervals = np.concatenate([left.stride_intervals_s, right.stride_intervals_s])
    if intervals.size < config.min_stride_intervals:
        return _rejected(config, left, right, "invalid_events", "too_few_strides")

    # Every interval already passed the stride bounds, so the median is inside
    # them by construction. The bounds are enforced once, when intervals are
    # collected, instead of again on the median.
    stride_s = float(np.median(intervals))

    return GaitEvents(
        config=config,
        left=left,
        right=right,
        status="ok",
        detail=None,
        stride_s=stride_s,
        cadence_steps_min=120.0 / stride_s,
    )


def summarize_clip(signal: PreprocessedSignal, events: GaitEvents) -> ClipCadence:
    """Attach clip identity and preprocessing diagnostics to an event result.

    The diagnostics travel with the result so later stages do not have to
    re-read the pose CSV or reconstruct the write-up from a separate table.
    """

    sequence = signal.sequence
    support_max_s = min(
        events.config.acf_max_lag_s,
        1.0 / signal.config.band_low_hz,
    )
    intervals = events.stride_intervals_s
    stride_outside_support = bool(intervals.size and float(np.max(intervals)) > support_max_s)
    return ClipCadence(
        clip_id=sequence.source_path.name,
        clip_key=clip_key(
            sequence.participant_id,
            sequence.camera_position,
            sequence.walking_direction,
            sequence.trial_index,
        ),
        participant_id=sequence.participant_id,
        model=sequence.model,
        camera_position=sequence.camera_position,
        walking_direction=sequence.walking_direction,
        trial_index=sequence.trial_index,
        status=events.status,
        detail=events.detail,
        n_events_left=events.left.n_events,
        n_events_right=events.right.n_events,
        n_events=events.n_events,
        n_stride_intervals=int(events.stride_intervals_s.size),
        n_out_of_range_intervals_left=events.left.n_out_of_range_intervals,
        n_out_of_range_intervals_right=events.right.n_out_of_range_intervals,
        acf_left=float(events.left.acf_peak),
        acf_right=float(events.right.acf_peak),
        acf_peak=float(min(events.left.acf_peak, events.right.acf_peak)),
        stride_s=events.stride_s,
        cadence_steps_min=events.cadence_steps_min,
        target_hz=float(signal.config.target_hz),
        analysis_rate_hz=float(signal.analysis_rate_hz),
        coordinate_frame=signal.coordinate_frame,
        signal_kind=signal.signal_kind,
        time_origin=signal.time_origin,
        source_time_offset_s=float(signal.features.source_time_offset_s),
        calibration_status=signal.calibration_status,
        stride_outside_periodicity_support=stride_outside_support,
        features=signal.features,
    )


def aggregate_subject_cadence(clips: Sequence[ClipCadence]) -> list[SubjectCadence]:
    """Median of accepted clip cadences per participant and model.

    Rejected clips are counted but do not contribute a cadence. A participant
    with no accepted clip keeps an explicit ``None`` instead of a sentinel.
    """

    grouped: dict[tuple[str, str], list[ClipCadence]] = {}
    for clip in clips:
        grouped.setdefault((clip.participant_id, clip.model), []).append(clip)

    subjects: list[SubjectCadence] = []
    for (participant_id, model), group in sorted(grouped.items()):
        accepted = [
            clip for clip in group if clip.status == "ok" and clip.cadence_steps_min is not None
        ]
        values = [
            float(clip.cadence_steps_min) for clip in accepted if clip.cadence_steps_min is not None
        ]
        subjects.append(
            SubjectCadence(
                participant_id=participant_id,
                model=model,
                n_clips=len(group),
                n_accepted=len(values),
                cadence_steps_min=float(np.median(values)) if values else None,
                camera_positions=tuple(sorted({clip.camera_position for clip in accepted})),
            )
        )
    return subjects


def _side_events(
    side: Literal["left", "right"],
    values: np.ndarray,
    time_s: np.ndarray,
    rate_hz: float,
    uniform_grid: bool,
    config: EventConfig,
) -> SideEvents:
    y = np.asarray(values, dtype=float)
    prominence = config.peak_prominence_sd * float(np.std(y))
    if uniform_grid:
        peaks, _ = find_peaks(
            y,
            distance=minimum_peak_separation_frames(config, rate_hz),
            prominence=prominence,
        )
    else:
        candidates, properties = find_peaks(y, prominence=prominence)
        peaks = _time_separated_peaks(
            candidates,
            np.asarray(properties["prominences"], dtype=float),
            np.asarray(time_s, dtype=float)[candidates],
            config.peak_min_separation_s,
        )
    peak_times = time_s[peaks]
    if uniform_grid:
        # The grid is uniform at ``rate_hz`` by construction, so intervals are
        # exact frame counts over the nominal rate. Differencing absolute
        # timestamps turns a 15-frame interval into 0.49999999999999994 when
        # the recording has a nonzero time origin, which would silently drop
        # it at the 0.5 s bound.
        intervals = np.diff(peaks) / rate_hz
        plausible = (intervals >= config.stride_min_s) & (intervals <= config.stride_max_s)
    else:
        # Source timestamps are irregular; consume the real elapsed time. The
        # small tolerance protects a physical 0.5 s interval from binary
        # subtraction error without allowing a genuinely short interval.
        intervals = np.diff(peak_times)
        tolerance = 1e-9
        plausible = (intervals >= config.stride_min_s - tolerance) & (
            intervals <= config.stride_max_s + tolerance
        )
    return SideEvents(
        side=side,
        peak_indices=peaks,
        peak_times_s=peak_times,
        stride_intervals_s=intervals[plausible],
        n_out_of_range_intervals=int((~plausible).sum()),
        acf_peak=_acf_peak(y, rate_hz, config),
    )


def _time_separated_peaks(
    peaks: np.ndarray,
    prominences: np.ndarray,
    peak_times_s: np.ndarray,
    min_separation_s: float,
) -> np.ndarray:
    """Keep the strongest peaks that respect a physical time separation.

    ``find_peaks(distance=...)`` counts array positions, which is exact only on
    a uniform grid. This greedy selection sorts candidates by prominence,
    accepts a peak when it is at least ``min_separation_s`` from every accepted
    peak, and returns the accepted peaks in time order.
    """

    if peaks.size < 2:
        return peaks
    order = np.argsort(-prominences, kind="stable")
    kept: list[int] = []
    for index in order:
        time_s = peak_times_s[index]
        if all(abs(time_s - peak_times_s[other]) >= min_separation_s - 1e-9 for other in kept):
            kept.append(int(index))
    return peaks[np.sort(kept)]


def _acf_peak(values: np.ndarray, rate_hz: float, config: EventConfig) -> float:
    """Largest autocorrelation in the stride lag window.

    On the native-timestamp path ``rate_hz`` is the median source rate and the
    lag axis is approximate because the samples are not equally spaced. The
    value is used for the same periodicity screen as the uniform path; the
    approximation is recorded by the signal kind rather than hidden.
    """

    centred = np.asarray(values, dtype=float) - float(np.mean(values))
    autocorrelation = np.correlate(centred, centred, mode="full")[centred.size - 1 :]
    if autocorrelation.size == 0 or autocorrelation[0] <= 0.0:
        return 0.0
    autocorrelation = autocorrelation / autocorrelation[0]
    lags_s = np.arange(autocorrelation.size) / rate_hz
    window = (lags_s > config.acf_min_lag_s) & (lags_s < config.acf_max_lag_s)
    if not window.any():
        return 0.0
    return float(np.max(autocorrelation[window]))


def _rejected(
    config: EventConfig,
    left: SideEvents,
    right: SideEvents,
    status: EventStatus,
    detail: str | None,
) -> GaitEvents:
    return GaitEvents(
        config=config,
        left=left,
        right=right,
        status=status,
        detail=detail,
        stride_s=None,
        cadence_steps_min=None,
    )
