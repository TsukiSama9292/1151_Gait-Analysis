from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.signal import butter, filtfilt, find_peaks

from gait_analysis.errors import StageError
from gait_analysis.pose import load_pose_csv
from gait_analysis.preprocessing import PreprocessConfig, preprocess

FS = 30.0
BAND = (0.5, 4.0)
ORDER = 2


def write_signal_csv(
    path: Path,
    *,
    duration_s: float = 20.0,
    hz: float = FS,
    drift_hz: float = 0.1,
    drift_amplitude: float = 20.0,
    gait_hz: float = 1.0,
    noise_sd: float = 0.1,
    seed: int = 7,
    gap_at: int | None = None,
    nan_fraction: float = 0.0,
    nan_slice: slice | None = None,
    start_s: float = 0.0,
    include_left_confidence: bool = True,
    include_right_confidence: bool = True,
) -> Path:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * hz))
    t = start_s + np.arange(n) / hz
    base = 200.0 + drift_amplitude * np.sin(2.0 * math.pi * drift_hz * t)
    left = base + 10.0 * np.sin(2.0 * math.pi * gait_hz * t) + rng.normal(0.0, noise_sd, n)
    right = (
        base + 10.0 * np.sin(2.0 * math.pi * gait_hz * t + math.pi) + rng.normal(0.0, noise_sd, n)
    )
    if gap_at is not None:
        t = np.delete(t, gap_at)
        left = np.delete(left, gap_at)
        right = np.delete(right, gap_at)
    frame = pd.DataFrame(
        {
            "time": t,
            "LAnkle_x": np.full(t.size, 100.0),
            "LAnkle_y": left,
            "RAnkle_x": np.full(t.size, 120.0),
            "RAnkle_y": right,
        }
    )
    if include_left_confidence:
        frame["LAnkle_conf"] = np.full(t.size, 0.9)
    if include_right_confidence:
        frame["RAnkle_conf"] = np.full(t.size, 0.9)
    if nan_fraction > 0.0:
        idx = rng.choice(t.size, size=int(round(nan_fraction * t.size)), replace=False)
        frame.loc[idx, "LAnkle_y"] = np.nan
    if nan_slice is not None:
        frame.loc[frame.index[nan_slice], "LAnkle_y"] = np.nan
    frame.to_csv(path, index=False)
    return path


def reference_bandpass(values: np.ndarray, hz: float = FS) -> np.ndarray:
    nyquist = hz / 2.0
    b, a = butter(ORDER, [BAND[0] / nyquist, BAND[1] / nyquist], btype="band")
    return filtfilt(b, a, values, padlen=3 * max(len(a), len(b)))


def peak_intervals(signal_y: np.ndarray, time_s: np.ndarray) -> np.ndarray:
    peaks, _ = find_peaks(
        signal_y,
        distance=15,
        prominence=0.30 * np.std(signal_y),
    )
    assert peaks.size >= 15
    return np.diff(time_s[peaks])


def test_golden_signal_has_one_second_peak_interval(tmp_path: Path) -> None:
    path = write_signal_csv(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        drift_amplitude=60.0,
    )
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig())

    intervals = peak_intervals(signal.left_ankle_y_px, signal.time_s)
    assert float(np.median(intervals)) == pytest.approx(1.0, abs=0.05)
    bins = np.arange(0.0, signal.time_s[-1], 1.0)
    bin_means = [
        float(np.mean(signal.left_ankle_y_px[(signal.time_s >= lo) & (signal.time_s < hi)]))
        for lo, hi in zip(bins[:-1], bins[1:], strict=True)
    ]
    assert np.max(bin_means) - np.min(bin_means) < 1.0


def test_bandpass_keeps_gait_band_and_attenuates_high_frequency(tmp_path: Path) -> None:
    gait = load_pose_csv(
        write_signal_csv(
            tmp_path / "OAW03-Alphapose-top-front-1.csv",
            drift_amplitude=0.0,
            noise_sd=0.0,
        )
    )
    high = load_pose_csv(
        write_signal_csv(
            tmp_path / "OAW03-Alphapose-top-front-2.csv",
            drift_amplitude=0.0,
            noise_sd=0.0,
            gait_hz=8.0,
        )
    )

    gait_signal = preprocess(gait, PreprocessConfig())
    high_signal = preprocess(high, PreprocessConfig())

    middle = slice(int(2 * FS), int(18 * FS))
    gait_sd = float(np.std(gait_signal.left_ankle_y_px[middle]))
    high_sd = float(np.std(high_signal.left_ankle_y_px[middle]))

    assert gait_sd > 5.0
    assert high_sd / gait_sd < 0.05


def test_resampling_reports_timing_features(tmp_path: Path) -> None:
    path = write_signal_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv", gap_at=90)
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig())

    assert signal.features.n_source_frames == sequence.n_frames
    assert signal.features.dt_median_s == pytest.approx(1.0 / FS, abs=1e-3)
    assert signal.features.dt_iqr_s >= 0.0
    assert signal.features.source_hz_median == pytest.approx(FS, abs=0.5)
    assert signal.features.source_hz_effective == pytest.approx(FS, abs=0.5)
    assert signal.features.dropped_frame_frac == pytest.approx(1 / 600, abs=1e-3)
    assert signal.features.gap_frac == pytest.approx(1 / 599, abs=1e-3)
    assert signal.features.max_gap_s == pytest.approx(2.0 / FS, abs=1e-3)
    assert signal.features.filter_padlen_frames == 15
    assert len(signal.time_s) == signal.features.n_resampled_frames
    assert np.all(np.diff(signal.time_s) > 0.0)
    assert np.allclose(np.diff(signal.time_s), 1.0 / FS, atol=1e-9)


def test_low_source_rate_diagnostics_are_not_target_relative(tmp_path: Path) -> None:
    clean = load_pose_csv(
        write_signal_csv(
            tmp_path / "OAW03-Alphapose-top-front-1.csv",
            hz=12.0,
            duration_s=40.0,
        )
    )
    dropped = load_pose_csv(
        write_signal_csv(
            tmp_path / "OAW03-Alphapose-top-front-2.csv",
            hz=12.0,
            duration_s=40.0,
            gap_at=100,
        )
    )

    clean_signal = preprocess(clean, PreprocessConfig())
    dropped_signal = preprocess(dropped, PreprocessConfig())

    assert clean_signal.features.source_hz_effective == pytest.approx(12.0, abs=0.01)
    assert clean_signal.features.dropped_frame_frac == pytest.approx(0.0, abs=1e-6)
    assert clean_signal.features.gap_frac == pytest.approx(0.0, abs=1e-6)

    assert dropped_signal.features.dropped_frame_frac == pytest.approx(1 / 480, abs=1e-3)
    assert dropped_signal.features.gap_frac == pytest.approx(1 / 478, abs=1e-3)
    assert dropped_signal.features.max_gap_s == pytest.approx(1.0 / 6.0, abs=1e-3)


def test_resampled_grid_starts_at_zero_and_preserves_source_offset(tmp_path: Path) -> None:
    path = write_signal_csv(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        start_s=5.0,
    )
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig())

    assert signal.time_s[0] == pytest.approx(0.0)
    assert signal.time_s[-1] <= signal.features.duration_s + 1e-9
    assert signal.features.source_time_offset_s == pytest.approx(5.0)
    assert signal.time_origin == "first_pose_sample"


def test_missing_ankle_y_is_interpolated_on_the_grid(tmp_path: Path) -> None:
    path = write_signal_csv(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        noise_sd=0.0,
        nan_slice=slice(100, 140),
    )
    sequence = load_pose_csv(path)
    source_time = sequence.time_s
    source_y = sequence.left.y_px.astype(float)

    grid = np.arange(source_time[0], source_time[-1] + 1e-9, 1.0 / FS)
    grid = grid[grid <= source_time[-1] + 1e-9]
    resampled = np.interp(grid, source_time, source_y)
    missing = ~np.isfinite(resampled)
    index = np.arange(grid.size)
    resampled[missing] = np.interp(index[missing], index[~missing], resampled[~missing])
    expected = reference_bandpass(resampled)

    signal = preprocess(sequence, PreprocessConfig())

    assert np.isfinite(signal.left_ankle_y_px).all()
    assert signal.time_s.size == grid.size
    assert np.allclose(signal.left_ankle_y_px, expected, atol=1e-9)
    assert signal.features.left_nan_source_frac == pytest.approx(
        float(np.mean(~np.isfinite(source_y)))
    )
    assert signal.features.left_edge_fill_grid_frac == pytest.approx(0.0)


def test_twenty_percent_missing_preserves_peaks_and_counts(tmp_path: Path) -> None:
    complete = load_pose_csv(
        write_signal_csv(
            tmp_path / "OAW03-Alphapose-top-front-1.csv",
            nan_fraction=0.0,
        )
    )
    missing = load_pose_csv(
        write_signal_csv(
            tmp_path / "OAW03-Alphapose-top-front-2.csv",
            nan_fraction=0.2,
        )
    )

    complete_signal = preprocess(complete, PreprocessConfig())
    missing_signal = preprocess(missing, PreprocessConfig())

    assert np.isfinite(missing_signal.left_ankle_y_px).all()
    assert missing_signal.features.left_nan_source_frac == pytest.approx(0.2, abs=0.02)
    assert missing_signal.features.left_edge_fill_grid_frac == pytest.approx(0.0)
    complete_intervals = peak_intervals(complete_signal.left_ankle_y_px, complete_signal.time_s)
    missing_intervals = peak_intervals(missing_signal.left_ankle_y_px, missing_signal.time_s)
    assert abs(float(np.median(complete_intervals)) - float(np.median(missing_intervals))) < 0.02


def test_single_missing_sample_fills_on_the_grid_without_shifting_peaks(
    tmp_path: Path,
) -> None:
    path = write_signal_csv(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        nan_slice=slice(300, 301),
    )
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig())

    assert np.isfinite(signal.left_ankle_y_px).all()
    assert signal.features.left_nan_source_frac == pytest.approx(1 / sequence.n_frames)
    assert signal.features.left_edge_fill_grid_frac == pytest.approx(0.0)
    intervals = peak_intervals(signal.left_ankle_y_px, signal.time_s)
    assert float(np.median(intervals)) == pytest.approx(1.0, abs=0.02)


def test_trailing_missing_values_use_nearest_fill_and_are_counted(tmp_path: Path) -> None:
    path = write_signal_csv(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        nan_slice=slice(-6, None),
    )
    sequence = load_pose_csv(path)
    source_time = sequence.time_s
    source_y = sequence.left.y_px
    last_observed_s = source_time[np.flatnonzero(np.isfinite(source_y))[-1]]
    grid = np.arange(source_time[0], source_time[-1] + 1e-9, 1.0 / FS)
    grid = grid[grid <= source_time[-1] + 1e-9]

    signal = preprocess(sequence, PreprocessConfig())

    assert np.isfinite(signal.left_ankle_y_px).all()
    assert signal.features.left_edge_fill_grid_frac == pytest.approx(
        float(np.mean(grid > last_observed_s))
    )
    assert signal.features.left_nan_source_frac == pytest.approx(6 / sequence.n_frames)
    assert not signal.left_observed_mask[-5:].any()


def test_leading_missing_values_use_nearest_fill_and_are_counted(tmp_path: Path) -> None:
    path = write_signal_csv(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        nan_slice=slice(0, 6),
    )
    sequence = load_pose_csv(path)
    source_time = sequence.time_s
    source_y = sequence.left.y_px
    first_observed_s = source_time[np.flatnonzero(np.isfinite(source_y))[0]]
    grid = np.arange(source_time[0], source_time[-1] + 1e-9, 1.0 / FS)
    grid = grid[grid <= source_time[-1] + 1e-9]

    signal = preprocess(sequence, PreprocessConfig())

    assert np.isfinite(signal.left_ankle_y_px).all()
    assert signal.features.left_edge_fill_grid_frac == pytest.approx(
        float(np.mean(grid < first_observed_s))
    )
    assert not signal.left_observed_mask[:5].any()


def test_edge_fill_policy_error_fails_closed(tmp_path: Path) -> None:
    path = write_signal_csv(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        nan_slice=slice(-6, None),
    )
    sequence = load_pose_csv(path)

    with pytest.raises(StageError) as excinfo:
        preprocess(sequence, PreprocessConfig(edge_fill_policy="error"))

    assert excinfo.value.stage == "preprocess"
    assert "edge" in excinfo.value.reason


def test_invalid_fraction_is_union_of_missing_and_low_confidence(tmp_path: Path) -> None:
    path = write_signal_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame.loc[0:9, "LAnkle_y"] = np.nan
    frame.loc[0:19, "LAnkle_conf"] = 0.1
    frame.to_csv(path, index=False)
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig())

    assert signal.features.left_low_conf_source_frac == pytest.approx(20 / sequence.n_frames)
    assert signal.features.left_nan_source_frac == pytest.approx(10 / sequence.n_frames)
    assert signal.features.left_invalid_source_frac == pytest.approx(20 / sequence.n_frames)


def test_valid_mask_excludes_low_confidence_but_observed_mask_does_not(
    tmp_path: Path,
) -> None:
    path = write_signal_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame.loc[:9, "LAnkle_conf"] = 0.1
    frame.to_csv(path, index=False)
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig())

    assert signal.left_observed_mask.all()
    assert int(np.sum(~signal.left_valid_mask)) == 10
    assert signal.features.left_invalid_source_frac == pytest.approx(10 / sequence.n_frames)


def test_missing_values_clear_both_masks(tmp_path: Path) -> None:
    path = write_signal_csv(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        nan_slice=slice(100, 140),
    )
    sequence = load_pose_csv(path)
    source_time = sequence.time_s
    grid = np.arange(source_time[0], source_time[-1] + 1e-9, 1.0 / FS)
    grid = grid[grid <= source_time[-1] + 1e-9]
    expected = int(np.sum(~np.isfinite(np.interp(grid, source_time, sequence.left.y_px))))

    signal = preprocess(sequence, PreprocessConfig())

    assert int(np.sum(~signal.left_observed_mask)) == expected
    assert int(np.sum(~signal.left_valid_mask)) == expected


def test_missing_confidence_column_is_reported_as_unavailable(tmp_path: Path) -> None:
    path = write_signal_csv(
        tmp_path / "OAW04-OpenPose-bottom-back-1.csv",
        include_left_confidence=False,
    )
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig())

    assert signal.features.left_confidence_available is False
    assert signal.features.left_low_conf_source_frac is None
    assert signal.features.left_conf_mean is None
    assert signal.features.left_conf_missing_source_frac == pytest.approx(1.0)
    assert signal.features.left_invalid_source_frac == pytest.approx(
        signal.features.left_nan_source_frac
    )
    assert np.array_equal(signal.left_valid_mask, signal.left_observed_mask)
    assert signal.features.right_confidence_available is True


def test_all_nan_confidence_column_is_reported_as_unavailable(tmp_path: Path) -> None:
    path = write_signal_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame["LAnkle_conf"] = np.nan
    frame.to_csv(path, index=False)
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig())

    assert signal.features.left_confidence_available is False
    assert signal.features.left_low_conf_source_frac is None
    assert signal.features.left_conf_missing_source_frac == pytest.approx(1.0)
    assert np.array_equal(signal.left_valid_mask, signal.left_observed_mask)


def test_low_confidence_fraction_is_recorded_without_interpolation(tmp_path: Path) -> None:
    path = write_signal_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame.loc[:9, "LAnkle_conf"] = 0.1
    frame.to_csv(path, index=False)
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig())

    assert signal.features.left_low_conf_source_frac == pytest.approx(10 / sequence.n_frames)
    assert signal.features.left_conf_mean == pytest.approx(
        (590 * 0.9 + 10 * 0.1) / sequence.n_frames
    )


def test_all_missing_ankle_y_fails_closed(tmp_path: Path) -> None:
    path = write_signal_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    frame = pd.read_csv(path)
    frame["RAnkle_y"] = np.nan
    frame.to_csv(path, index=False)
    sequence = load_pose_csv(path)

    with pytest.raises(StageError) as excinfo:
        preprocess(sequence, PreprocessConfig())

    assert excinfo.value.stage == "preprocess"
    assert "RAnkle_y" in excinfo.value.reason


def test_short_signal_fails_closed(tmp_path: Path) -> None:
    path = write_signal_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv", duration_s=0.2)
    sequence = load_pose_csv(path)

    with pytest.raises(StageError) as excinfo:
        preprocess(sequence, PreprocessConfig())

    assert excinfo.value.stage == "preprocess"


def test_source_rate_below_minimum_fails_closed(tmp_path: Path) -> None:
    path = write_signal_csv(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        hz=5.0,
        duration_s=40.0,
    )
    sequence = load_pose_csv(path)

    with pytest.raises(StageError) as excinfo:
        preprocess(sequence, PreprocessConfig())

    assert excinfo.value.stage == "preprocess"
    assert "minimum" in excinfo.value.reason


def test_preprocessed_signal_states_units_and_calibration(tmp_path: Path) -> None:
    path = write_signal_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv")
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig())

    assert signal.coordinate_frame == "image_px_y_down"
    assert signal.calibration_status == "pixels_only"
    assert signal.signal_kind == "bandpass_zero_phase"
    assert signal.left_valid_mask.shape == signal.time_s.shape
    assert signal.left_observed_mask.shape == signal.time_s.shape


def test_config_rejects_band_above_nyquist() -> None:
    with pytest.raises(ValueError):
        PreprocessConfig(target_hz=30.0, band_low_hz=0.5, band_high_hz=20.0)


def test_config_rejects_inverted_band() -> None:
    with pytest.raises(ValueError):
        PreprocessConfig(target_hz=30.0, band_low_hz=2.0, band_high_hz=1.0)


def test_config_rejects_non_positive_minimum_source_rate() -> None:
    with pytest.raises(ValueError):
        PreprocessConfig(min_source_hz=0.0)


def test_config_rejects_non_finite_values() -> None:
    with pytest.raises(ValueError):
        PreprocessConfig(target_hz=float("nan"))
    with pytest.raises(ValueError):
        PreprocessConfig(min_source_hz=float("inf"))


def test_config_rejects_unknown_edge_fill_policy() -> None:
    with pytest.raises(ValueError):
        PreprocessConfig(edge_fill_policy="linear")  # type: ignore[arg-type]
