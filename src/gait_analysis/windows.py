"""Fixed-duration window cadence and descriptive length sensitivity.

The analysis asks how short a clip can be before cadence stops being usable.
It re-runs the frozen preprocessing and event stages on centered and shifted
fixed-duration windows, records an explicit status and reason for every
window, and aggregates subject-level error, failure rate, event count, and
stride-cycle equivalents. The module is pure: callers supply a pose sequence
and reference cadence; nothing reads the working directory or the environment.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from statistics import mean, median
from typing import Literal

import numpy as np

from .errors import PoseValidationError, StageError
from .evaluation import MODEL_ORDER
from .events import EventConfig, clip_key, detect_gait_events
from .pose import PoseSequence, slice_pose_sequence
from .preprocessing import PreprocessConfig, preprocess

WindowStatus = Literal["ok", "too_short", "insufficient_events", "no_periodicity", "invalid_input"]
WindowPosition = Literal["centered", "shifted"]
WINDOW_STATUSES: tuple[WindowStatus, ...] = (
    "ok",
    "too_short",
    "insufficient_events",
    "no_periodicity",
    "invalid_input",
)
WINDOW_POSITIONS: tuple[WindowPosition, ...] = ("centered", "shifted")
# The released model order is shared with the evaluation stage so a model
# rename cannot silently drop a model from the window report.
WINDOW_MODELS = MODEL_ORDER
_DEFAULT_PREPROCESS_CONFIG = PreprocessConfig()
_DEFAULT_EVENT_CONFIG = EventConfig()


def _require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")


def _require_probability(name: str, value: float) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be within [0, 1]")


def _seconds_tag(value: float) -> str:
    return f"{value:.1f}".replace("-", "m").replace(".", "p")


@dataclass(frozen=True)
class WindowRequest:
    """One fixed-duration window, centered or shifted from the clip center.

    ``shift_s`` is the requested start offset in seconds; a positive value
    moves the window later and a negative value earlier. A shift that would
    leave the clip is clamped at the boundary and recorded in the result.
    """

    duration_s: float
    position: WindowPosition = "centered"
    shift_s: float = 0.0

    def __post_init__(self) -> None:
        _require_positive_finite("duration_s", self.duration_s)
        if self.position not in WINDOW_POSITIONS:
            raise ValueError(f"unknown window position: {self.position}")
        _require_finite("shift_s", self.shift_s)
        if self.position == "centered" and self.shift_s != 0.0:
            raise ValueError("a centered window must not request a shift")
        if self.position == "shifted" and self.shift_s == 0.0:
            raise ValueError("a shifted window needs a non-zero shift")

    @property
    def condition_id(self) -> str:
        if self.position == "centered":
            return f"centered_{_seconds_tag(self.duration_s)}s"
        sign = "p" if self.shift_s > 0.0 else "m"
        return f"shifted_{sign}{_seconds_tag(abs(self.shift_s))}_{_seconds_tag(self.duration_s)}s"


@dataclass(frozen=True)
class WindowConfig:
    """Frozen duration grid and window positions for the sensitivity sweep."""

    durations_s: tuple[float, ...] = (3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
    positions: tuple[WindowPosition, ...] = ("centered", "shifted")
    shifted_offset_s: float = 1.0

    def __post_init__(self) -> None:
        if not self.durations_s:
            raise ValueError("durations_s must not be empty")
        if len(set(self.durations_s)) != len(self.durations_s):
            raise ValueError("durations_s must be unique")
        for duration in self.durations_s:
            _require_positive_finite("duration_s", duration)
        if list(self.durations_s) != sorted(self.durations_s):
            raise ValueError("durations_s must be ascending")
        if not self.positions:
            raise ValueError("positions must not be empty")
        if len(set(self.positions)) != len(self.positions):
            raise ValueError("positions must be unique")
        for position in self.positions:
            if position not in WINDOW_POSITIONS:
                raise ValueError(f"unknown window position: {position}")
        _require_positive_finite("shifted_offset_s", self.shifted_offset_s)

    def requests(self) -> tuple[WindowRequest, ...]:
        requests: list[WindowRequest] = []
        for duration in self.durations_s:
            for position in self.positions:
                if position == "centered":
                    requests.append(WindowRequest(duration))
                else:
                    requests.append(
                        WindowRequest(
                            duration,
                            position="shifted",
                            shift_s=self.shifted_offset_s,
                        )
                    )
        condition_ids = [request.condition_id for request in requests]
        if len(set(condition_ids)) != len(condition_ids):
            raise ValueError("window requests produce duplicate condition ids")
        return tuple(requests)


@dataclass(frozen=True)
class WindowCadence:
    """One model-clip window and the status of its cadence estimate."""

    clip_id: str
    clip_key: str
    participant_id: str
    model: str
    condition_id: str
    duration_s: float
    position: WindowPosition
    requested_shift_s: float
    applied_shift_s: float
    start_s: float | None
    end_s: float | None
    clamped: bool
    status: WindowStatus
    reason: str | None
    detail: str | None
    cadence_steps_min: float | None
    stride_s: float | None
    stride_cycles: float | None
    n_events: int | None
    n_events_left: int | None
    n_events_right: int | None
    n_stride_intervals: int | None
    acf_peak: float | None

    def __post_init__(self) -> None:
        if not self.clip_id or not self.clip_key or not self.participant_id or not self.model:
            raise ValueError("window row identifiers must not be empty")
        if not self.condition_id:
            raise ValueError("condition_id must not be empty")
        _require_positive_finite("duration_s", self.duration_s)
        if self.position not in WINDOW_POSITIONS:
            raise ValueError(f"unknown window position: {self.position}")
        _require_finite("requested_shift_s", self.requested_shift_s)
        _require_finite("applied_shift_s", self.applied_shift_s)
        if self.position == "centered" and self.requested_shift_s != 0.0:
            raise ValueError("a centered row must not carry a requested shift")
        if self.status not in WINDOW_STATUSES:
            raise ValueError(f"unknown window status: {self.status}")
        if (self.start_s is None) != (self.end_s is None):
            raise ValueError("window bounds must be present together")
        if self.start_s is not None and self.end_s is not None:
            if not math.isfinite(self.start_s) or not math.isfinite(self.end_s):
                raise ValueError("window bounds must be finite")
            if self.start_s >= self.end_s:
                raise ValueError("window start must be before window end")
        if self.n_events_left is not None or self.n_events_right is not None:
            if self.n_events is None:
                raise ValueError("n_events is required when side counts are present")
            left = int(self.n_events_left or 0)
            right = int(self.n_events_right or 0)
            if self.n_events != left + right:
                raise ValueError("n_events must equal left + right")
        for value in (self.cadence_steps_min, self.stride_s, self.stride_cycles, self.acf_peak):
            if value is not None:
                _require_finite("window measurement", value)
        if self.status == "ok":
            if self.reason is not None or self.detail is not None:
                raise ValueError("an accepted window must not carry a reason")
            if self.cadence_steps_min is None or self.stride_s is None:
                raise ValueError("an accepted window needs cadence and stride")
            if self.cadence_steps_min <= 0.0 or self.stride_s <= 0.0:
                raise ValueError("accepted cadence and stride must be positive")
            if self.stride_cycles is None or self.stride_cycles <= 0.0:
                raise ValueError("an accepted window needs positive stride cycles")
            if self.n_events is None or self.n_stride_intervals is None:
                raise ValueError("an accepted window needs event and stride counts")
            if self.n_events < 0 or self.n_stride_intervals < 0:
                raise ValueError("accepted event and stride counts must be non-negative")
        else:
            if not self.reason:
                raise ValueError("a rejected window needs a reason")
            if (
                self.cadence_steps_min is not None
                or self.stride_s is not None
                or self.stride_cycles is not None
            ):
                raise ValueError("a rejected window must not carry a cadence")
            if self.status in ("no_periodicity", "insufficient_events") and (
                self.n_events is None or self.n_stride_intervals is None
            ):
                raise ValueError("an event rejection must carry event and stride counts")


def _failure(
    *,
    clip_id: str,
    clip_key: str,
    participant_id: str,
    model: str,
    request: WindowRequest,
    status: WindowStatus,
    reason: str,
    detail: str | None = None,
    applied_shift_s: float = 0.0,
    clamped: bool = False,
    start_s: float | None = None,
    end_s: float | None = None,
    n_events: int | None = None,
    n_events_left: int | None = None,
    n_events_right: int | None = None,
    n_stride_intervals: int | None = None,
    acf_peak: float | None = None,
) -> WindowCadence:
    return WindowCadence(
        clip_id=clip_id,
        clip_key=clip_key,
        participant_id=participant_id,
        model=model,
        condition_id=request.condition_id,
        duration_s=request.duration_s,
        position=request.position,
        requested_shift_s=request.shift_s,
        applied_shift_s=applied_shift_s,
        start_s=start_s,
        end_s=end_s,
        clamped=clamped,
        status=status,
        reason=reason,
        detail=detail,
        cadence_steps_min=None,
        stride_s=None,
        stride_cycles=None,
        n_events=n_events,
        n_events_left=n_events_left,
        n_events_right=n_events_right,
        n_stride_intervals=n_stride_intervals,
        acf_peak=acf_peak,
    )


def compute_window_cadence(
    sequence: PoseSequence,
    request: WindowRequest,
    preprocess_config: PreprocessConfig = _DEFAULT_PREPROCESS_CONFIG,
    event_config: EventConfig = _DEFAULT_EVENT_CONFIG,
) -> WindowCadence:
    """Run the frozen pipeline on one fixed-duration window.

    The function never raises for a rejected window: malformed input, a clip
    shorter than the requested duration, and event-detector rejections are all
    returned as typed statuses. A programming error in the request itself still
    raises at construction time.
    """

    time_s = np.asarray(sequence.time_s, dtype=float)
    identity = {
        "clip_id": sequence.source_path.name,
        "clip_key": clip_key(
            sequence.participant_id,
            sequence.camera_position,
            sequence.walking_direction,
            sequence.trial_index,
        ),
        "participant_id": sequence.participant_id,
        "model": sequence.model,
    }
    if sequence.n_frames < 2 or time_s.size < 2:
        return _failure(
            **identity,
            request=request,
            status="invalid_input",
            reason="fewer_than_two_frames",
        )
    if not np.all(np.isfinite(time_s)):
        return _failure(
            **identity,
            request=request,
            status="invalid_input",
            reason="non_finite_time",
        )
    if np.any(np.diff(time_s) <= 0.0):
        return _failure(
            **identity,
            request=request,
            status="invalid_input",
            reason="time_not_strictly_increasing",
        )

    clip_duration_s = float(time_s[-1] - time_s[0])
    if clip_duration_s < request.duration_s:
        return _failure(
            **identity,
            request=request,
            status="too_short",
            reason="clip_shorter_than_window",
        )

    default_start = float(time_s[0]) + 0.5 * (clip_duration_s - request.duration_s)
    requested_start = default_start + request.shift_s
    maximum_start = float(time_s[-1]) - request.duration_s
    applied_start = min(max(requested_start, float(time_s[0])), maximum_start)
    applied_shift_s = applied_start - default_start
    clamped = not math.isclose(
        applied_shift_s,
        request.shift_s,
        rel_tol=0.0,
        abs_tol=1e-9,
    )
    start_s = applied_start - float(time_s[0])
    end_s = start_s + request.duration_s
    bounds = {
        "applied_shift_s": applied_shift_s,
        "clamped": clamped,
        "start_s": start_s,
        "end_s": end_s,
    }

    try:
        window = slice_pose_sequence(sequence, applied_start, applied_start + request.duration_s)
    except PoseValidationError as exc:
        status: WindowStatus = (
            "too_short" if "fewer than two frames" in exc.reason else "invalid_input"
        )
        reason = "window_has_fewer_than_two_frames" if status == "too_short" else "slice_failed"
        return _failure(
            **identity,
            **bounds,
            request=request,
            status=status,
            reason=reason,
            detail=exc.reason,
        )

    try:
        signal = preprocess(window, preprocess_config)
    except StageError as exc:
        status, reason = _preprocess_failure(exc.reason)
        return _failure(
            **identity,
            **bounds,
            request=request,
            status=status,
            reason=reason,
            detail=exc.reason,
        )

    events = detect_gait_events(signal, event_config)
    event_fields = {
        "n_events": events.n_events,
        "n_events_left": events.left.n_events,
        "n_events_right": events.right.n_events,
        "n_stride_intervals": int(events.stride_intervals_s.size),
        "acf_peak": float(min(events.left.acf_peak, events.right.acf_peak)),
    }
    if events.status == "ok":
        cadence = events.cadence_steps_min
        stride = events.stride_s
        if (
            cadence is None
            or stride is None
            or not math.isfinite(cadence)
            or not math.isfinite(stride)
            or cadence <= 0.0
            or stride <= 0.0
        ):
            return _failure(
                **identity,
                **bounds,
                **event_fields,
                request=request,
                status="invalid_input",
                reason="non_finite_cadence",
            )
        return WindowCadence(
            **identity,
            **bounds,
            condition_id=request.condition_id,
            duration_s=request.duration_s,
            position=request.position,
            requested_shift_s=request.shift_s,
            status="ok",
            reason=None,
            detail=None,
            cadence_steps_min=float(cadence),
            stride_s=float(stride),
            stride_cycles=request.duration_s / float(stride),
            **event_fields,
        )

    if events.status == "no_periodicity":
        status = "no_periodicity"
        reason = "acf_below_threshold"
    else:
        status = "insufficient_events"
        reason = events.detail or "insufficient_events"
    return _failure(
        **identity,
        **bounds,
        **event_fields,
        request=request,
        status=status,
        reason=reason,
        detail=events.detail,
    )


def _preprocess_failure(reason: str) -> tuple[WindowStatus, str]:
    if "fewer than filtfilt padlen" in reason or "too short to resample" in reason:
        return "too_short", "window_below_filter_support"
    return "invalid_input", "preprocess_failed"


def full_clip_cadence(
    sequence: PoseSequence,
    preprocess_config: PreprocessConfig = _DEFAULT_PREPROCESS_CONFIG,
    event_config: EventConfig = _DEFAULT_EVENT_CONFIG,
) -> WindowCadence:
    """Run the same pipeline on the complete clip for a paired reference."""

    time_s = np.asarray(sequence.time_s, dtype=float)
    if (
        time_s.size < 2
        or not np.all(np.isfinite(time_s))
        or np.any(np.diff(time_s) <= 0.0)
        or time_s[-1] <= time_s[0]
    ):
        result = compute_window_cadence(
            sequence,
            WindowRequest(1.0),
            preprocess_config,
            event_config,
        )
    else:
        result = compute_window_cadence(
            sequence,
            WindowRequest(float(time_s[-1] - time_s[0])),
            preprocess_config,
            event_config,
        )
    return replace(result, condition_id="full_clip")


@dataclass(frozen=True)
class FullClipReference:
    """The accepted full-clip cadence a window run must reproduce."""

    clip_id: str
    participant_id: str
    model: str
    cadence_steps_min: float

    def __post_init__(self) -> None:
        if not self.clip_id or not self.participant_id or not self.model:
            raise ValueError("full-clip reference identifiers must not be empty")
        _require_positive_finite("cadence_steps_min", self.cadence_steps_min)


@dataclass(frozen=True)
class FullClipParity:
    """Agreement between rebuilt full-clip cadences and the source artefact."""

    match: bool
    tolerance_steps_min: float
    n_rows: int
    n_mismatched: int
    max_abs_cadence_delta_steps_min: float | None
    errors: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_positive_finite("tolerance_steps_min", self.tolerance_steps_min)
        if self.n_rows < 0 or self.n_mismatched < 0:
            raise ValueError("parity counts must be non-negative")
        if self.n_mismatched > self.n_rows:
            raise ValueError("mismatched rows cannot exceed the row count")
        if self.max_abs_cadence_delta_steps_min is not None:
            _require_finite(
                "max_abs_cadence_delta_steps_min",
                self.max_abs_cadence_delta_steps_min,
            )
        if self.match and (self.errors or self.n_mismatched):
            raise ValueError("a matching parity report cannot carry mismatches")
        if not self.match and not self.errors:
            raise ValueError("a non-matching parity report needs an error")


def compare_full_clip_to_reference(
    rows: Sequence[WindowCadence],
    references: Sequence[FullClipReference],
    *,
    tolerance: float = 1e-9,
) -> FullClipParity:
    """Require every rebuilt full clip to reproduce the source cadence."""

    _require_positive_finite("tolerance", tolerance)
    row_map: dict[str, WindowCadence] = {}
    errors: list[str] = []
    mismatched: set[str] = set()
    for row in rows:
        if row.condition_id != "full_clip":
            errors.append(f"row {row.clip_id} is not a full-clip row")
            mismatched.add(row.clip_id)
            continue
        if row.clip_id in row_map:
            errors.append(f"duplicate full-clip row: {row.clip_id}")
            mismatched.add(row.clip_id)
            continue
        row_map[row.clip_id] = row

    reference_map: dict[str, FullClipReference] = {}
    for reference in references:
        if reference.clip_id in reference_map:
            errors.append(f"duplicate full-clip reference: {reference.clip_id}")
            mismatched.add(reference.clip_id)
            continue
        reference_map[reference.clip_id] = reference

    deltas: list[float] = []
    for clip_id, reference in reference_map.items():
        row = row_map.get(clip_id)
        if row is None:
            errors.append(f"missing full-clip row: {clip_id}")
            mismatched.add(clip_id)
            continue
        if row.participant_id != reference.participant_id or row.model != reference.model:
            errors.append(f"full-clip identity differs: {clip_id}")
            mismatched.add(clip_id)
            continue
        if row.status != "ok" or row.cadence_steps_min is None:
            errors.append(f"full clip is not accepted: {clip_id} ({row.status})")
            mismatched.add(clip_id)
            continue
        delta = abs(float(row.cadence_steps_min) - reference.cadence_steps_min)
        deltas.append(delta)
        if delta > tolerance:
            errors.append(
                f"full-clip cadence differs: {clip_id} "
                f"source={reference.cadence_steps_min:.6f} rebuilt={row.cadence_steps_min:.6f}"
            )
            mismatched.add(clip_id)

    for clip_id in sorted(set(row_map) - set(reference_map)):
        errors.append(f"full-clip row has no source reference: {clip_id}")
        mismatched.add(clip_id)

    return FullClipParity(
        match=not errors,
        tolerance_steps_min=tolerance,
        n_rows=len(set(row_map) | set(reference_map) | {row.clip_id for row in rows}),
        n_mismatched=len(mismatched),
        max_abs_cadence_delta_steps_min=max(deltas) if deltas else None,
        errors=tuple(errors),
    )


@dataclass(frozen=True)
class StrideCycleSummary:
    """Median, IQR, and range of a stride-cycle quantity."""

    n: int
    median: float | None
    iqr_low: float | None
    iqr_high: float | None
    minimum: float | None
    maximum: float | None

    def __post_init__(self) -> None:
        if self.n < 0:
            raise ValueError("cycle summary count must be non-negative")
        if self.n == 0:
            if any(
                value is not None
                for value in (
                    self.median,
                    self.iqr_low,
                    self.iqr_high,
                    self.minimum,
                    self.maximum,
                )
            ):
                raise ValueError("an empty cycle summary must be all None")
            return
        values = (self.median, self.iqr_low, self.iqr_high, self.minimum, self.maximum)
        if any(value is None for value in values):
            raise ValueError("a non-empty cycle summary needs every statistic")
        for value in values:
            assert value is not None
            _require_finite("cycle summary", value)
        assert self.minimum is not None and self.maximum is not None
        assert self.iqr_low is not None and self.iqr_high is not None
        assert self.median is not None
        if not self.minimum <= self.iqr_low <= self.median <= self.iqr_high <= self.maximum:
            raise ValueError("cycle summary statistics are out of order")


def _cycle_summary(values: Sequence[float]) -> StrideCycleSummary:
    if not values:
        return StrideCycleSummary(0, None, None, None, None, None)
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)):
        raise StageError("windows", "stride-cycle values must be finite")
    low, high = np.quantile(array, [0.25, 0.75])
    return StrideCycleSummary(
        n=int(array.size),
        median=float(np.median(array)),
        iqr_low=float(low),
        iqr_high=float(high),
        minimum=float(np.min(array)),
        maximum=float(np.max(array)),
    )


@dataclass(frozen=True)
class WindowSubjectError:
    """One participant's window estimate against the reference and full clip."""

    participant_id: str
    n_ok_clips: int
    n_attempted_clips: int
    estimated_cadence_steps_min: float
    reference_cadence_steps_min: float
    abs_error_steps_min: float
    full_clip_cadence_steps_min: float | None
    paired_abs_delta_steps_min: float | None
    reference_stride_cycles: float
    observed_stride_cycles: float
    median_n_events: float
    median_n_stride_intervals: float

    def __post_init__(self) -> None:
        if not self.participant_id:
            raise ValueError("participant_id must not be empty")
        if self.n_ok_clips < 1 or self.n_attempted_clips < self.n_ok_clips:
            raise ValueError("subject window counts are inconsistent")
        for name in (
            "estimated_cadence_steps_min",
            "reference_cadence_steps_min",
            "abs_error_steps_min",
            "reference_stride_cycles",
            "observed_stride_cycles",
            "median_n_events",
            "median_n_stride_intervals",
        ):
            _require_finite(name, float(getattr(self, name)))
        if self.abs_error_steps_min < 0.0:
            raise ValueError("absolute error must be non-negative")
        if (self.full_clip_cadence_steps_min is None) != (self.paired_abs_delta_steps_min is None):
            raise ValueError("full-clip cadence and paired delta must be present together")
        if self.full_clip_cadence_steps_min is not None:
            _require_finite(
                "full_clip_cadence_steps_min",
                self.full_clip_cadence_steps_min,
            )
        if self.paired_abs_delta_steps_min is not None:
            if self.paired_abs_delta_steps_min < 0.0:
                raise ValueError("paired absolute delta must be non-negative")
            _require_finite("paired_abs_delta_steps_min", self.paired_abs_delta_steps_min)


@dataclass(frozen=True)
class WindowModelSummary:
    """One model inside one window condition."""

    model: str
    n_attempted: int
    n_ok: int
    n_too_short: int
    failure_rate_all: float
    failure_rate_evaluable: float | None
    n_participants_estimated: int
    n_participants_missing: int
    mae_vs_reference_steps_min: float | None
    worst_subject_mae_steps_min: float | None
    paired_mae_vs_full_clip_steps_min: float | None
    paired_bias_vs_full_clip_steps_min: float | None
    n_paired_participants: int
    median_n_events: float | None
    median_n_stride_intervals: float | None
    median_stride_cycles: float | None
    subject_errors: tuple[WindowSubjectError, ...]

    def __post_init__(self) -> None:
        if not self.model:
            raise ValueError("model must not be empty")
        if self.n_attempted < 0 or self.n_ok < 0 or self.n_too_short < 0:
            raise ValueError("model window counts must be non-negative")
        if self.n_ok > self.n_attempted or self.n_too_short > self.n_attempted:
            raise ValueError("model window counts exceed the attempt count")
        _require_probability("failure_rate_all", self.failure_rate_all)
        if self.failure_rate_evaluable is not None:
            _require_probability("failure_rate_evaluable", self.failure_rate_evaluable)
        if self.n_participants_estimated != len(self.subject_errors):
            raise ValueError("participant count must match subject rows")
        if self.n_participants_missing < 0:
            raise ValueError("missing participant count must be non-negative")
        for value in (
            self.mae_vs_reference_steps_min,
            self.worst_subject_mae_steps_min,
            self.paired_mae_vs_full_clip_steps_min,
            self.paired_bias_vs_full_clip_steps_min,
            self.median_n_events,
            self.median_n_stride_intervals,
            self.median_stride_cycles,
        ):
            if value is not None:
                _require_finite("model window summary", value)
        if self.n_paired_participants != sum(
            1 for row in self.subject_errors if row.paired_abs_delta_steps_min is not None
        ):
            raise ValueError("paired participant count must match paired subject rows")
        if self.n_ok == 0:
            if any(
                value is not None
                for value in (
                    self.mae_vs_reference_steps_min,
                    self.worst_subject_mae_steps_min,
                    self.paired_mae_vs_full_clip_steps_min,
                    self.paired_bias_vs_full_clip_steps_min,
                    self.median_n_events,
                    self.median_n_stride_intervals,
                    self.median_stride_cycles,
                )
            ):
                raise ValueError("a model with no accepted windows must be all None")
        else:
            if self.mae_vs_reference_steps_min is None or self.worst_subject_mae_steps_min is None:
                raise ValueError("a model with accepted windows needs subject-level error")


@dataclass(frozen=True)
class WindowConditionSummary:
    """One duration and position across every model-clip attempt."""

    condition_id: str
    duration_s: float
    position: WindowPosition
    requested_shift_s: float
    n_attempted: int
    n_unique_clips: int
    n_participants: int
    n_too_short: int
    n_ok: int
    n_evaluable: int
    failure_counts: Mapping[str, int]
    reason_counts: Mapping[str, int]
    failure_rate_all: float
    failure_rate_evaluable: float | None
    n_clamped: int
    models: tuple[WindowModelSummary, ...]
    reference_stride_cycles: StrideCycleSummary
    observed_stride_cycles: StrideCycleSummary

    def __post_init__(self) -> None:
        if not self.condition_id:
            raise ValueError("condition_id must not be empty")
        _require_positive_finite("duration_s", self.duration_s)
        if self.position not in WINDOW_POSITIONS:
            raise ValueError(f"unknown window position: {self.position}")
        _require_finite("requested_shift_s", self.requested_shift_s)
        for name in (
            "n_attempted",
            "n_unique_clips",
            "n_participants",
            "n_too_short",
            "n_ok",
            "n_evaluable",
            "n_clamped",
        ):
            value = int(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.n_ok > self.n_attempted:
            raise ValueError("accepted windows exceed attempts")
        if self.n_too_short > self.n_attempted:
            raise ValueError("too-short windows exceed attempts")
        if self.n_evaluable != self.n_attempted - self.n_too_short:
            raise ValueError("evaluable count must exclude too-short windows")
        _require_probability("failure_rate_all", self.failure_rate_all)
        if self.failure_rate_evaluable is not None:
            _require_probability("failure_rate_evaluable", self.failure_rate_evaluable)
        if sum(self.failure_counts.values()) != self.n_attempted - self.n_ok:
            raise ValueError("failure counts must match the rejected rows")
        if sum(self.reason_counts.values()) != self.n_attempted - self.n_ok:
            raise ValueError("reason counts must match the rejected rows")
        if sum(model.n_attempted for model in self.models) != self.n_attempted:
            raise ValueError("model attempts must sum to the condition total")
        if len({model.model for model in self.models}) != len(self.models):
            raise ValueError("condition models must be unique")

    def model(self, code: str) -> WindowModelSummary:
        for row in self.models:
            if row.model == code:
                return row
        raise StageError("windows", f"unknown model {code}")


def _validate_window_rows(
    config: WindowConfig,
    window_rows: Sequence[WindowCadence],
    full_clip_rows: Sequence[WindowCadence],
) -> dict[str, list[WindowCadence]]:
    """Validate that window rows cover the full-clip model-clip set exactly."""

    requests_by_id = {request.condition_id: request for request in config.requests()}
    grouped: dict[str, list[WindowCadence]] = {condition_id: [] for condition_id in requests_by_id}
    for row in window_rows:
        if row.condition_id not in grouped:
            raise StageError("windows", f"unknown window condition {row.condition_id}")
        grouped[row.condition_id].append(row)
    full_keys = {(row.clip_key, row.model) for row in full_clip_rows}
    if not full_keys:
        raise StageError("windows", "no full-clip rows are available for validation")
    for condition_id, group in grouped.items():
        if not group:
            raise StageError("windows", f"no rows for condition {condition_id}")
        request = requests_by_id[condition_id]
        keys: set[tuple[str, str]] = set()
        for row in group:
            if (
                row.duration_s != request.duration_s
                or row.position != request.position
                or row.requested_shift_s != request.shift_s
            ):
                raise StageError(
                    "windows",
                    f"row {row.clip_id} does not match condition {condition_id}",
                )
            key = (row.clip_key, row.model)
            if key in keys:
                raise StageError(
                    "windows",
                    f"duplicate model-clip row in condition {condition_id}: {key}",
                )
            keys.add(key)
        if keys != full_keys:
            raise StageError(
                "windows",
                f"condition {condition_id} does not cover the full-clip model-clip set",
            )
    return grouped


@dataclass(frozen=True)
class WindowSweepReport:
    """Typed result of the fixed-duration window sweep."""

    config: WindowConfig
    conditions: tuple[WindowConditionSummary, ...]
    window_rows: tuple[WindowCadence, ...]
    full_clip_rows: tuple[WindowCadence, ...]
    n_model_clips: int
    n_unique_clips: int
    n_participants: int
    n_invalid_input: int

    def __post_init__(self) -> None:
        expected = {request.condition_id for request in self.config.requests()}
        observed = {condition.condition_id for condition in self.conditions}
        if observed != expected:
            raise ValueError("window report conditions do not match the config")
        if len(observed) != len(self.conditions):
            raise ValueError("window report conditions must be unique")
        if not self.window_rows:
            raise ValueError("window report needs at least one window row")
        if any(row.condition_id == "full_clip" for row in self.window_rows):
            raise ValueError("window_rows must not contain full-clip rows")
        _validate_window_rows(self.config, self.window_rows, self.full_clip_rows)
        if self.n_model_clips != len({(row.clip_id, row.model) for row in self.window_rows}):
            raise ValueError("n_model_clips does not match the window rows")
        if self.n_unique_clips != len({row.clip_key for row in self.window_rows}):
            raise ValueError("n_unique_clips does not match the window rows")
        if self.n_participants != len({row.participant_id for row in self.window_rows}):
            raise ValueError("n_participants does not match the window rows")
        if self.n_invalid_input != sum(row.status == "invalid_input" for row in self.window_rows):
            raise ValueError("n_invalid_input does not match the window rows")
        if any(row.condition_id != "full_clip" for row in self.full_clip_rows):
            raise ValueError("full_clip_rows must only contain full-clip rows")

    def condition(self, condition_id: str) -> WindowConditionSummary:
        for condition in self.conditions:
            if condition.condition_id == condition_id:
                return condition
        raise StageError("windows", f"unknown condition {condition_id}")


@dataclass(frozen=True)
class MinimumDurationTolerance:
    """Descriptive tolerance for the shortest usable window.

    These are reporting tolerances, not clinical thresholds or a new gate.
    """

    failure_rate_max: float = 0.10
    mae_max_steps_min: float = 2.0
    paired_mae_max_steps_min: float = 0.5

    def __post_init__(self) -> None:
        _require_probability("failure_rate_max", self.failure_rate_max)
        _require_positive_finite("mae_max_steps_min", self.mae_max_steps_min)
        _require_positive_finite("paired_mae_max_steps_min", self.paired_mae_max_steps_min)


@dataclass(frozen=True)
class DurationCheck:
    """One duration's pass/fail against a descriptive tolerance."""

    condition_id: str
    duration_s: float
    position: WindowPosition
    model: str | None
    failure_rate_all: float
    failure_rate_evaluable: float | None
    worst_model: str | None
    worst_model_mae_steps_min: float | None
    worst_paired_model: str | None
    worst_model_paired_mae_steps_min: float | None
    missing_models: tuple[str, ...]
    n_participants_total: int
    n_participants_missing: int
    n_paired_participants: int
    coverage_complete: bool
    paired_coverage_complete: bool
    satisfies: bool

    def __post_init__(self) -> None:
        if not self.condition_id:
            raise ValueError("condition_id must not be empty")
        _require_positive_finite("duration_s", self.duration_s)
        if self.position not in WINDOW_POSITIONS:
            raise ValueError(f"unknown window position: {self.position}")
        if self.model is not None and not self.model:
            raise ValueError("model must be a non-empty name when present")
        _require_probability("failure_rate_all", self.failure_rate_all)
        if self.failure_rate_evaluable is not None:
            _require_probability("failure_rate_evaluable", self.failure_rate_evaluable)
        if len(set(self.missing_models)) != len(self.missing_models):
            raise ValueError("missing_models must be unique")
        if any(not model for model in self.missing_models):
            raise ValueError("missing_models must not contain empty names")
        if self.n_participants_total < 0 or self.n_participants_missing < 0:
            raise ValueError("participant counts must be non-negative")
        if self.n_participants_missing > self.n_participants_total:
            raise ValueError("missing participants cannot exceed the total")
        if self.n_paired_participants < 0 or self.n_paired_participants > self.n_participants_total:
            raise ValueError("paired participant count is outside the participant total")
        if self.coverage_complete != (self.n_participants_missing == 0 and not self.missing_models):
            raise ValueError("coverage_complete must match the missing participants and models")
        if self.paired_coverage_complete != (
            self.n_participants_total > 0
            and self.n_paired_participants == self.n_participants_total
        ):
            raise ValueError("paired_coverage_complete must match the paired count")
        if (self.worst_model is None) != (self.worst_model_mae_steps_min is None):
            raise ValueError("worst model name and error must be present together")
        if (self.worst_paired_model is None) != (self.worst_model_paired_mae_steps_min is None):
            raise ValueError("worst paired model name and error must be present together")
        for value in (
            self.worst_model_mae_steps_min,
            self.worst_model_paired_mae_steps_min,
        ):
            if value is not None:
                _require_finite("duration check", value)
                if value < 0.0:
                    raise ValueError("duration check errors must be non-negative")


@dataclass(frozen=True)
class MinimumDurationResult:
    """Shortest duration meeting a tolerance plus its cycle equivalent."""

    tolerance: MinimumDurationTolerance
    position: WindowPosition
    checks: tuple[DurationCheck, ...]
    selected_duration_s: float | None
    selected_condition_ids: tuple[str, ...]
    equivalent_stride_cycles_median: float | None
    conclusion: str

    def __post_init__(self) -> None:
        if self.position not in WINDOW_POSITIONS:
            raise ValueError(f"unknown window position: {self.position}")
        if self.selected_duration_s is not None:
            _require_positive_finite("selected_duration_s", self.selected_duration_s)
        if (self.selected_duration_s is None) != (not self.selected_condition_ids):
            raise ValueError("selected duration and conditions must be present together")
        if self.equivalent_stride_cycles_median is not None:
            _require_positive_finite(
                "equivalent_stride_cycles_median",
                self.equivalent_stride_cycles_median,
            )
        if self.selected_duration_s is None and self.equivalent_stride_cycles_median is not None:
            raise ValueError("no selected duration cannot carry a cycle equivalent")
        if not self.conclusion:
            raise ValueError("minimum-duration result needs a conclusion")


def summarize_window_results(
    rows: Sequence[WindowCadence],
    full_clip_rows: Sequence[WindowCadence],
    references: Mapping[str, float],
    config: WindowConfig,
) -> WindowSweepReport:
    """Aggregate window rows into failure, error, event, and cycle summaries."""

    window_rows = tuple(rows)
    full_rows = tuple(full_clip_rows)
    if not window_rows:
        raise StageError("windows", "cannot summarize an empty window sweep")
    if not references:
        raise StageError("windows", "no reference cadence is available")
    for participant_id, value in references.items():
        if not participant_id:
            raise StageError("windows", "reference participant id must not be empty")
        if not math.isfinite(value) or value <= 0.0:
            raise StageError("windows", f"reference cadence for {participant_id} is invalid")
    for row in window_rows:
        if row.participant_id not in references:
            raise StageError(
                "windows",
                f"no reference cadence for participant {row.participant_id}",
            )

    grouped = _validate_window_rows(config, window_rows, full_rows)

    full_cadences: dict[tuple[str, str], list[float]] = {}
    for row in full_rows:
        if row.condition_id != "full_clip":
            raise StageError("windows", f"row {row.clip_id} is not a full-clip row")
        if row.status == "ok" and row.cadence_steps_min is not None:
            full_cadences.setdefault((row.participant_id, row.model), []).append(
                row.cadence_steps_min
            )

    conditions = tuple(
        _summarize_condition(
            request,
            grouped[request.condition_id],
            references,
            full_cadences,
        )
        for request in config.requests()
    )
    return WindowSweepReport(
        config=config,
        conditions=conditions,
        window_rows=window_rows,
        full_clip_rows=full_rows,
        n_model_clips=len({(row.clip_id, row.model) for row in window_rows}),
        n_unique_clips=len({row.clip_key for row in window_rows}),
        n_participants=len({row.participant_id for row in window_rows}),
        n_invalid_input=sum(row.status == "invalid_input" for row in window_rows),
    )


def _summarize_condition(
    request: WindowRequest,
    rows: Sequence[WindowCadence],
    references: Mapping[str, float],
    full_cadences: Mapping[tuple[str, str], Sequence[float]],
) -> WindowConditionSummary:
    n_attempted = len(rows)
    n_ok = sum(row.status == "ok" for row in rows)
    n_too_short = sum(row.status == "too_short" for row in rows)
    n_evaluable = n_attempted - n_too_short
    failure_counts: dict[str, int] = {}
    reason_counts: dict[str, int] = {}
    for row in rows:
        if row.status == "ok":
            continue
        failure_counts[row.status] = failure_counts.get(row.status, 0) + 1
        if row.reason is None:
            raise StageError("windows", "a rejected window has no reason")
        reason_counts[row.reason] = reason_counts.get(row.reason, 0) + 1
    participants = sorted({row.participant_id for row in rows})
    reference_cycles = [
        request.duration_s * float(references[participant_id]) / 120.0
        for participant_id in participants
    ]
    observed_by_participant: dict[str, list[float]] = {}
    for row in rows:
        if row.status == "ok" and row.stride_cycles is not None:
            observed_by_participant.setdefault(row.participant_id, []).append(
                float(row.stride_cycles)
            )
    observed_cycles = [float(median(values)) for values in observed_by_participant.values()]
    models = tuple(
        _summarize_model(
            model,
            [row for row in rows if row.model == model],
            references,
            full_cadences,
        )
        for model in WINDOW_MODELS
        if any(row.model == model for row in rows)
    )
    return WindowConditionSummary(
        condition_id=request.condition_id,
        duration_s=request.duration_s,
        position=request.position,
        requested_shift_s=request.shift_s,
        n_attempted=n_attempted,
        n_unique_clips=len({row.clip_key for row in rows}),
        n_participants=len(participants),
        n_too_short=n_too_short,
        n_ok=n_ok,
        n_evaluable=n_evaluable,
        failure_counts=failure_counts,
        reason_counts=reason_counts,
        failure_rate_all=(n_attempted - n_ok) / n_attempted,
        failure_rate_evaluable=((n_evaluable - n_ok) / n_evaluable if n_evaluable else None),
        n_clamped=sum(row.clamped for row in rows),
        models=models,
        reference_stride_cycles=_cycle_summary(reference_cycles),
        observed_stride_cycles=_cycle_summary(observed_cycles),
    )


def _summarize_model(
    model: str,
    rows: Sequence[WindowCadence],
    references: Mapping[str, float],
    full_cadences: Mapping[tuple[str, str], Sequence[float]],
) -> WindowModelSummary:
    n_attempted = len(rows)
    n_ok = sum(row.status == "ok" for row in rows)
    n_too_short = sum(row.status == "too_short" for row in rows)
    n_evaluable = n_attempted - n_too_short
    duration_s = _condition_duration(rows)
    participants = sorted({row.participant_id for row in rows})
    subject_errors: list[WindowSubjectError] = []
    for participant_id in participants:
        participant_rows = [row for row in rows if row.participant_id == participant_id]
        accepted = [
            row
            for row in participant_rows
            if row.status == "ok" and row.cadence_steps_min is not None
        ]
        if not accepted:
            continue
        cadences = [float(row.cadence_steps_min) for row in accepted]
        estimated = float(median(cadences))
        reference = float(references[participant_id])
        full_values = list(full_cadences.get((participant_id, model), ()))
        full_clip = float(median(full_values)) if full_values else None
        paired = abs(estimated - full_clip) if full_clip is not None else None
        cycles = [float(row.stride_cycles) for row in accepted if row.stride_cycles is not None]
        events = [float(row.n_events) for row in accepted if row.n_events is not None]
        strides = [
            float(row.n_stride_intervals) for row in accepted if row.n_stride_intervals is not None
        ]
        subject_errors.append(
            WindowSubjectError(
                participant_id=participant_id,
                n_ok_clips=len(accepted),
                n_attempted_clips=len(participant_rows),
                estimated_cadence_steps_min=estimated,
                reference_cadence_steps_min=reference,
                abs_error_steps_min=abs(estimated - reference),
                full_clip_cadence_steps_min=full_clip,
                paired_abs_delta_steps_min=paired,
                reference_stride_cycles=duration_s * reference / 120.0,
                observed_stride_cycles=float(median(cycles)),
                median_n_events=float(median(events)),
                median_n_stride_intervals=float(median(strides)),
            )
        )

    errors = [row.abs_error_steps_min for row in subject_errors]
    paired_errors = [
        row.paired_abs_delta_steps_min
        for row in subject_errors
        if row.paired_abs_delta_steps_min is not None
    ]
    paired_biases = [
        row.estimated_cadence_steps_min - row.full_clip_cadence_steps_min
        for row in subject_errors
        if row.full_clip_cadence_steps_min is not None
    ]
    accepted = [row for row in rows if row.status == "ok"]
    events = [float(row.n_events) for row in accepted if row.n_events is not None]
    strides = [
        float(row.n_stride_intervals) for row in accepted if row.n_stride_intervals is not None
    ]
    cycles = [float(row.stride_cycles) for row in accepted if row.stride_cycles is not None]
    return WindowModelSummary(
        model=model,
        n_attempted=n_attempted,
        n_ok=n_ok,
        n_too_short=n_too_short,
        failure_rate_all=(n_attempted - n_ok) / n_attempted,
        failure_rate_evaluable=((n_evaluable - n_ok) / n_evaluable if n_evaluable else None),
        n_participants_estimated=len(subject_errors),
        n_participants_missing=len(participants) - len(subject_errors),
        mae_vs_reference_steps_min=float(mean(errors)) if errors else None,
        worst_subject_mae_steps_min=max(errors) if errors else None,
        paired_mae_vs_full_clip_steps_min=(float(mean(paired_errors)) if paired_errors else None),
        paired_bias_vs_full_clip_steps_min=(float(mean(paired_biases)) if paired_biases else None),
        n_paired_participants=len(paired_errors),
        median_n_events=float(median(events)) if events else None,
        median_n_stride_intervals=float(median(strides)) if strides else None,
        median_stride_cycles=float(median(cycles)) if cycles else None,
        subject_errors=tuple(subject_errors),
    )


def _condition_duration(rows: Sequence[WindowCadence]) -> float:
    durations = {row.duration_s for row in rows}
    if len(durations) != 1:
        raise StageError("windows", "a condition must contain exactly one duration")
    return durations.pop()


def sweep_windows(
    sequences: Sequence[PoseSequence],
    references: Mapping[str, float],
    config: WindowConfig = WindowConfig(),
    preprocess_config: PreprocessConfig = _DEFAULT_PREPROCESS_CONFIG,
    event_config: EventConfig = _DEFAULT_EVENT_CONFIG,
) -> WindowSweepReport:
    """Run every configured window on every sequence plus the full-clip reference."""

    if not sequences:
        raise StageError("windows", "cannot sweep an empty pose set")
    seen: set[str] = set()
    full_rows: list[WindowCadence] = []
    rows: list[WindowCadence] = []
    for sequence in sequences:
        clip_id = sequence.source_path.name
        if clip_id in seen:
            raise StageError("windows", f"duplicate clip id: {clip_id}")
        seen.add(clip_id)
        full_rows.append(full_clip_cadence(sequence, preprocess_config, event_config))
        for request in config.requests():
            rows.append(
                compute_window_cadence(
                    sequence,
                    request,
                    preprocess_config,
                    event_config,
                )
            )
    return summarize_window_results(rows, full_rows, references, config)


def evaluate_minimum_duration(
    report: WindowSweepReport,
    tolerance: MinimumDurationTolerance,
    *,
    position: WindowPosition = "centered",
    model: str | None = None,
    min_stride_intervals: int = _DEFAULT_EVENT_CONFIG.min_stride_intervals,
) -> MinimumDurationResult:
    """Apply a descriptive tolerance and report the shortest usable duration.

    With ``model=None`` the rule requires every released model, so the headline
    is conservative. Passing a model code evaluates that model alone; the
    script reports both so a weak model cannot hide the length effect.
    """

    if min_stride_intervals < 1:
        raise ValueError("min_stride_intervals must be at least 1")
    if model is not None and not model:
        raise ValueError("model must be a non-empty name when present")
    conditions = sorted(
        (condition for condition in report.conditions if condition.position == position),
        key=lambda condition: condition.duration_s,
    )
    if not conditions:
        raise StageError("windows", f"no {position} windows in the report")
    checks: list[DurationCheck] = []
    for condition in conditions:
        selected_models = (
            list(condition.models)
            if model is None
            else [row for row in condition.models if row.model == model]
        )
        model_maes = [(row.model, row.mae_vs_reference_steps_min) for row in selected_models]
        model_paired = [
            (row.model, row.paired_mae_vs_full_clip_steps_min) for row in selected_models
        ]
        complete_maes = all(value is not None for _, value in model_maes)
        complete_paired = all(value is not None for _, value in model_paired)
        worst_model: str | None = None
        worst_mae: float | None = None
        if complete_maes and model_maes:
            worst_model, worst_value = max(
                model_maes,
                key=lambda item: float(item[1] or 0.0),
            )
            worst_mae = float(worst_value or 0.0)
        worst_paired_model: str | None = None
        worst_paired: float | None = None
        if complete_paired and model_paired:
            worst_paired_model, worst_paired_value = max(
                model_paired,
                key=lambda item: float(item[1] or 0.0),
            )
            worst_paired = float(worst_paired_value or 0.0)
        if model is None:
            present_models = {row.model for row in condition.models}
            missing_models = tuple(code for code in WINDOW_MODELS if code not in present_models)
            n_missing = max(
                (row.n_participants_missing for row in condition.models),
                default=0,
            )
        else:
            missing_models = () if selected_models else (model,)
            n_missing = max(
                (row.n_participants_missing for row in selected_models),
                default=condition.n_participants,
            )
        coverage_complete = n_missing == 0 and not missing_models
        paired_counts = [row.n_paired_participants for row in selected_models]
        n_paired = min(paired_counts) if paired_counts else 0
        paired_coverage_complete = bool(paired_counts) and all(
            count == condition.n_participants for count in paired_counts
        )
        satisfies = (
            condition.failure_rate_evaluable is not None
            and condition.failure_rate_evaluable <= tolerance.failure_rate_max
            and worst_mae is not None
            and worst_mae <= tolerance.mae_max_steps_min
            and worst_paired is not None
            and worst_paired <= tolerance.paired_mae_max_steps_min
            and coverage_complete
            and paired_coverage_complete
        )
        checks.append(
            DurationCheck(
                condition_id=condition.condition_id,
                duration_s=condition.duration_s,
                position=condition.position,
                model=model,
                failure_rate_all=condition.failure_rate_all,
                failure_rate_evaluable=condition.failure_rate_evaluable,
                worst_model=worst_model,
                worst_model_mae_steps_min=worst_mae,
                worst_paired_model=worst_paired_model,
                worst_model_paired_mae_steps_min=worst_paired,
                missing_models=missing_models,
                n_participants_total=condition.n_participants,
                n_participants_missing=n_missing,
                n_paired_participants=n_paired,
                coverage_complete=coverage_complete,
                paired_coverage_complete=paired_coverage_complete,
                satisfies=satisfies,
            )
        )
    selected = next((check for check in checks if check.satisfies), None)
    scope = "all configured models" if model is None else f"model {model}"
    if selected is None:
        longest = conditions[-1]
        longest_cycles = longest.reference_stride_cycles.median
        cycle_note = (
            f" The longest attempted window ({longest.duration_s:g}s) corresponds to "
            f"{longest_cycles:.2f} stride cycles per side at the median reference cadence; "
            f"the event detector also needs at least {min_stride_intervals} pooled stride "
            "intervals."
            if longest_cycles is not None
            else ""
        )
        return MinimumDurationResult(
            tolerance=tolerance,
            position=position,
            checks=tuple(checks),
            selected_duration_s=None,
            selected_condition_ids=(),
            equivalent_stride_cycles_median=None,
            conclusion=(
                f"No safe {position} duration in the sweep satisfies the descriptive tolerance "
                f"for {scope} with complete participant and paired coverage; use the full "
                f"steady-state clip and report the window as not usable.{cycle_note} "
                "This is not a universal threshold."
            ),
        )
    selected_conditions = tuple(
        condition.condition_id
        for condition in conditions
        if condition.duration_s == selected.duration_s
    )
    selected_condition = next(
        condition for condition in conditions if condition.duration_s == selected.duration_s
    )
    cycles = selected_condition.reference_stride_cycles.median
    model_note = (
        f" (worst reference MAE: {selected.worst_model}; "
        f"worst paired MAE: {selected.worst_paired_model})"
        if selected.worst_model is not None and selected.worst_paired_model is not None
        else ""
    )
    return MinimumDurationResult(
        tolerance=tolerance,
        position=position,
        checks=tuple(checks),
        selected_duration_s=selected.duration_s,
        selected_condition_ids=selected_conditions,
        equivalent_stride_cycles_median=cycles,
        conclusion=(
            f"{selected.duration_s:g}s {position} windows satisfy the descriptive tolerance "
            f"for {scope}{model_note} with complete participant and paired coverage; at the "
            f"median reference cadence this is {cycles:.2f} stride cycles per side. This is a "
            "corpus-specific tolerance, not a universal threshold."
        ),
    )
