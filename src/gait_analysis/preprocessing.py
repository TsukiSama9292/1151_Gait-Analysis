from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.signal import butter, filtfilt

from .errors import StageError
from .pose import AnkleTrack, PoseSequence

EdgeFillPolicy = Literal["nearest", "error"]


@dataclass(frozen=True)
class PreprocessConfig:
    target_hz: float = 30.0
    band_low_hz: float = 0.5
    band_high_hz: float = 4.0
    filter_order: int = 2
    low_confidence_threshold: float = 0.30
    min_source_hz: float = 10.0
    edge_fill_policy: EdgeFillPolicy = "nearest"

    def __post_init__(self) -> None:
        _require_positive_finite("target_hz", self.target_hz)
        _require_positive_finite("band_low_hz", self.band_low_hz)
        _require_positive_finite("band_high_hz", self.band_high_hz)
        _require_positive_finite("min_source_hz", self.min_source_hz)
        if self.filter_order < 1:
            raise ValueError("filter_order must be at least 1")
        if not self.band_low_hz < self.band_high_hz:
            raise ValueError("band_low_hz must be below band_high_hz")
        if self.band_high_hz >= self.target_hz / 2.0:
            raise ValueError("band_high_hz must be below the Nyquist frequency")
        if not 0.0 <= self.low_confidence_threshold <= 1.0:
            raise ValueError("low_confidence_threshold must be within [0, 1]")
        if self.edge_fill_policy not in ("nearest", "error"):
            raise ValueError("edge_fill_policy must be 'nearest' or 'error'")


def _require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")


@dataclass(frozen=True)
class SignalFeatures:
    """Per-clip diagnostics preserved for reliability, quality, and manifests.

    ``source_hz_median`` is ``1 / median(dt)`` and is sensitive to rounded
    timestamps. ``source_hz_effective`` is ``(n - 1) / duration`` and is the
    rate used for the minimum-frame-rate guard.
    """

    n_source_frames: int
    n_resampled_frames: int
    duration_s: float
    source_time_offset_s: float
    dt_median_s: float
    dt_iqr_s: float
    source_hz_median: float
    source_hz_effective: float
    dropped_frame_frac: float
    gap_frac: float
    max_gap_s: float
    filter_padlen_frames: int
    left_nan_frac: float
    right_nan_frac: float
    left_edge_fill_frac: float
    right_edge_fill_frac: float
    left_invalid_frac: float
    right_invalid_frac: float
    left_low_conf_frac: float | None
    right_low_conf_frac: float | None
    left_conf_mean: float | None
    right_conf_mean: float | None
    left_conf_missing_frac: float
    right_conf_missing_frac: float
    left_confidence_available: bool
    right_confidence_available: bool


@dataclass(frozen=True, eq=False)
class PreprocessedSignal:
    """Uniform-grid, zero-phase band-passed ankle trajectories in pixels.

    ``*_observed_mask`` marks grid samples whose y value was observed (not
    interpolated). ``*_valid_mask`` additionally requires confidence to be
    present and at or above ``low_confidence_threshold`` when confidence is
    available. Confidence values themselves are never interpolated.
    ``calibration_status`` is ``pixels_only`` because the released pose CSVs
    carry no camera calibration, so real-world units are unavailable.
    """

    sequence: PoseSequence
    config: PreprocessConfig
    time_s: np.ndarray
    left_ankle_y_px: np.ndarray
    right_ankle_y_px: np.ndarray
    left_observed_mask: np.ndarray
    right_observed_mask: np.ndarray
    left_valid_mask: np.ndarray
    right_valid_mask: np.ndarray
    features: SignalFeatures

    @property
    def coordinate_frame(self) -> str:
        return "image_px_y_down"

    @property
    def calibration_status(self) -> str:
        return "pixels_only"

    @property
    def time_origin(self) -> str:
        return "first_pose_sample"

    @property
    def signal_kind(self) -> str:
        return "bandpass_zero_phase"


@dataclass(frozen=True)
class _PreparedChannel:
    filled: np.ndarray
    valid_indicator: np.ndarray
    nan_frac: float
    edge_fill_frac: float
    invalid_frac: float
    low_conf_frac: float | None
    conf_mean: float | None
    conf_missing_frac: float
    confidence_available: bool


def preprocess(sequence: PoseSequence, config: PreprocessConfig) -> PreprocessedSignal:
    """Resample ankle trajectories to a uniform grid and band-pass filter them.

    Missing ankle y is linearly interpolated in time for event detection only.
    Leading or trailing missing samples follow ``edge_fill_policy`` and are
    counted in ``*_edge_fill_frac``; they are never silently treated as
    observed. Confidence values are never interpolated. The returned grid
    starts at zero seconds and ``source_time_offset_s`` preserves the original
    recording offset.
    """

    _validate_sequence(sequence)
    dt = np.diff(sequence.time_s)
    dt_median = float(np.median(dt))
    duration_s = float(sequence.time_s[-1] - sequence.time_s[0])
    source_hz_effective = (sequence.n_frames - 1) / duration_s
    if source_hz_effective < config.min_source_hz * (1.0 - 1e-6):
        raise StageError(
            "preprocess",
            f"effective source rate {source_hz_effective:.3f} Hz is below "
            f"the minimum {config.min_source_hz:.3f} Hz",
        )

    left = _prepare_channel(sequence.left, sequence.time_s, "LAnkle_y", config)
    right = _prepare_channel(sequence.right, sequence.time_s, "RAnkle_y", config)

    time_s = _uniform_grid(sequence.time_s, config.target_hz)
    offset = float(sequence.time_s[0])
    time_s = time_s - offset
    grid_absolute = time_s + offset

    left_grid = np.interp(grid_absolute, sequence.time_s, left.filled)
    right_grid = np.interp(grid_absolute, sequence.time_s, right.filled)

    b, a = _butter_coefficients(config)
    padlen = 3 * max(len(a), len(b))
    left_filtered = _bandpass(left_grid, b, a, padlen, "LAnkle_y")
    right_filtered = _bandpass(right_grid, b, a, padlen, "RAnkle_y")

    extra_frames = np.maximum(0.0, np.rint(dt / dt_median) - 1.0)
    missing_frames = float(extra_frames.sum())
    dropped_frame_frac = missing_frames / (sequence.n_frames + missing_frames)
    gap_threshold_s = 1.5 * dt_median

    features = SignalFeatures(
        n_source_frames=sequence.n_frames,
        n_resampled_frames=int(time_s.size),
        duration_s=duration_s,
        source_time_offset_s=offset,
        dt_median_s=dt_median,
        dt_iqr_s=float(np.quantile(dt, 0.75) - np.quantile(dt, 0.25)),
        source_hz_median=1.0 / dt_median,
        source_hz_effective=source_hz_effective,
        dropped_frame_frac=float(dropped_frame_frac),
        gap_frac=float(np.mean(dt > gap_threshold_s)),
        max_gap_s=float(np.max(dt)),
        filter_padlen_frames=padlen,
        left_nan_frac=left.nan_frac,
        right_nan_frac=right.nan_frac,
        left_edge_fill_frac=left.edge_fill_frac,
        right_edge_fill_frac=right.edge_fill_frac,
        left_invalid_frac=left.invalid_frac,
        right_invalid_frac=right.invalid_frac,
        left_low_conf_frac=left.low_conf_frac,
        right_low_conf_frac=right.low_conf_frac,
        left_conf_mean=left.conf_mean,
        right_conf_mean=right.conf_mean,
        left_conf_missing_frac=left.conf_missing_frac,
        right_conf_missing_frac=right.conf_missing_frac,
        left_confidence_available=left.confidence_available,
        right_confidence_available=right.confidence_available,
    )

    return PreprocessedSignal(
        sequence=sequence,
        config=config,
        time_s=time_s,
        left_ankle_y_px=left_filtered,
        right_ankle_y_px=right_filtered,
        left_observed_mask=_mask_on_grid(
            sequence.time_s, np.isfinite(sequence.left.y_px), grid_absolute
        ),
        right_observed_mask=_mask_on_grid(
            sequence.time_s, np.isfinite(sequence.right.y_px), grid_absolute
        ),
        left_valid_mask=_mask_on_grid(sequence.time_s, left.valid_indicator, grid_absolute),
        right_valid_mask=_mask_on_grid(sequence.time_s, right.valid_indicator, grid_absolute),
        features=features,
    )


def _validate_sequence(sequence: PoseSequence) -> None:
    if sequence.n_frames < 2:
        raise StageError("preprocess", "sequence has fewer than two frames")
    if np.any(np.diff(sequence.time_s) <= 0.0):
        raise StageError("preprocess", "time is not strictly increasing")
    for name, track in (("LAnkle", sequence.left), ("RAnkle", sequence.right)):
        if np.asarray(track.y_px).shape != sequence.time_s.shape:
            raise StageError("preprocess", f"{name}_y length does not match time")
        if track.confidence is not None and (
            np.asarray(track.confidence).shape != sequence.time_s.shape
        ):
            raise StageError("preprocess", f"{name}_conf length does not match time")


def _prepare_channel(
    track: AnkleTrack,
    time_s: np.ndarray,
    column: str,
    config: PreprocessConfig,
) -> _PreparedChannel:
    y = np.asarray(track.y_px, dtype=float)
    finite = np.isfinite(y)
    if int(finite.sum()) < 2:
        raise StageError("preprocess", f"{column} has fewer than two valid samples")

    nan_frac = float(np.mean(~finite))
    first = int(np.argmax(finite))
    last = int(len(finite) - 1 - np.argmax(finite[::-1]))
    index = np.arange(y.size)
    edge_mask = ~finite & ((index < first) | (index > last))
    edge_fill_frac = float(np.mean(edge_mask))

    if edge_mask.any() and config.edge_fill_policy == "error":
        raise StageError("preprocess", f"{column} has missing values at the sequence edge")

    filled = y.copy()
    if (~finite).any():
        filled[~finite] = np.interp(time_s[~finite], time_s[finite], y[finite])

    confidence = track.confidence
    if confidence is None:
        confidence_available = False
        conf_missing_frac = 1.0
        low_conf_frac = None
        conf_mean = None
        valid_indicator = finite
    else:
        confidence = np.asarray(confidence, dtype=float)
        finite_conf = np.isfinite(confidence)
        confidence_available = bool(finite_conf.any())
        conf_missing_frac = float(np.mean(~finite_conf))
        if confidence_available:
            low_conf_frac = float(
                np.mean(~finite_conf | (confidence < config.low_confidence_threshold))
            )
            conf_mean = float(np.mean(confidence[finite_conf]))
            valid_indicator = finite & finite_conf & (confidence >= config.low_confidence_threshold)
        else:
            low_conf_frac = None
            conf_mean = None
            valid_indicator = finite

    return _PreparedChannel(
        filled=filled,
        valid_indicator=valid_indicator,
        nan_frac=nan_frac,
        edge_fill_frac=edge_fill_frac,
        invalid_frac=float(np.mean(~valid_indicator)),
        low_conf_frac=low_conf_frac,
        conf_mean=conf_mean,
        conf_missing_frac=conf_missing_frac,
        confidence_available=confidence_available,
    )


def _uniform_grid(time_s: np.ndarray, target_hz: float) -> np.ndarray:
    step = 1.0 / target_hz
    grid = np.arange(time_s[0], time_s[-1] + 1e-9, step)
    grid = grid[grid <= time_s[-1] + 1e-9]
    if grid.size < 2:
        raise StageError("preprocess", "sequence is too short to resample")
    return grid


def _mask_on_grid(
    source_time_s: np.ndarray,
    indicator: np.ndarray,
    target_time_s: np.ndarray,
) -> np.ndarray:
    values = np.asarray(indicator, dtype=float)
    coverage = np.interp(target_time_s, source_time_s, values)
    return np.isclose(coverage, 1.0)


def _butter_coefficients(config: PreprocessConfig) -> tuple[np.ndarray, np.ndarray]:
    nyquist = config.target_hz / 2.0
    return butter(
        config.filter_order,
        [config.band_low_hz / nyquist, config.band_high_hz / nyquist],
        btype="band",
    )


def _bandpass(
    values: np.ndarray,
    b: np.ndarray,
    a: np.ndarray,
    padlen: int,
    column: str,
) -> np.ndarray:
    if values.size <= padlen:
        raise StageError(
            "preprocess",
            f"{column} has {values.size} samples, fewer than filtfilt padlen {padlen}",
        )
    try:
        return filtfilt(b, a, values, padlen=padlen)
    except ValueError as exc:  # pragma: no cover - guarded by the padlen check
        raise StageError("preprocess", f"band-pass failed for {column}: {exc}") from exc
