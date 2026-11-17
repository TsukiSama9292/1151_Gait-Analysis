from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from gait_fixtures import make_clip as clip

from gait_analysis.events import (
    EventConfig,
    aggregate_subject_cadence,
    detect_gait_events,
    minimum_peak_separation_frames,
    summarize_clip,
)
from gait_analysis.pose import load_pose_csv
from gait_analysis.preprocessing import PreprocessConfig, PreprocessedSignal, preprocess


def write_periodic_csv(
    path: Path,
    *,
    gait_hz: float = 1.0,
    duration_s: float = 20.0,
    hz: float = 30.0,
    noise_sd: float = 0.1,
    drift_hz: float = 0.1,
    drift_amplitude: float = 0.0,
    nan_fraction: float = 0.0,
    nan_slice: slice | None = None,
    seed: int = 7,
) -> Path:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * hz))
    t = np.arange(n) / hz
    base = 200.0 + drift_amplitude * np.sin(2.0 * math.pi * drift_hz * t)
    left = base + 10.0 * np.sin(2.0 * math.pi * gait_hz * t) + rng.normal(0.0, noise_sd, n)
    right = (
        base + 10.0 * np.sin(2.0 * math.pi * gait_hz * t + math.pi) + rng.normal(0.0, noise_sd, n)
    )
    if nan_fraction > 0.0:
        indices = rng.choice(t.size, size=int(round(nan_fraction * t.size)), replace=False)
        left[indices] = np.nan
    if nan_slice is not None:
        left[nan_slice] = np.nan
    frame = pd.DataFrame(
        {
            "time": t,
            "LAnkle_x": np.full(n, 100.0),
            "LAnkle_y": left,
            "LAnkle_conf": np.full(n, 0.9),
            "RAnkle_x": np.full(n, 120.0),
            "RAnkle_y": right,
            "RAnkle_conf": np.full(n, 0.9),
        }
    )
    frame.to_csv(path, index=False)
    return path


def write_noise_csv(
    path: Path,
    *,
    duration_s: float = 20.0,
    hz: float = 30.0,
    amplitude: float = 10.0,
    seed: int = 3,
) -> Path:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * hz))
    t = np.arange(n) / hz
    left = 200.0 + rng.normal(0.0, amplitude, n)
    right = 200.0 + rng.normal(0.0, amplitude, n)
    frame = pd.DataFrame(
        {
            "time": t,
            "LAnkle_x": np.full(n, 100.0),
            "LAnkle_y": left,
            "LAnkle_conf": np.full(n, 0.9),
            "RAnkle_x": np.full(n, 120.0),
            "RAnkle_y": right,
            "RAnkle_conf": np.full(n, 0.9),
        }
    )
    frame.to_csv(path, index=False)
    return path


def make_signal(path: Path, **kwargs: object) -> PreprocessedSignal:
    sequence = load_pose_csv(write_periodic_csv(path, **kwargs))  # type: ignore[arg-type]
    return preprocess(sequence, PreprocessConfig())


def test_one_hertz_signal_gives_120_steps_per_min(tmp_path: Path) -> None:
    signal = make_signal(tmp_path / "OAW03-Alphapose-top-front-1.csv")

    events = detect_gait_events(signal, EventConfig())

    assert events.status == "ok"
    assert events.detail is None
    assert events.cadence_steps_min == pytest.approx(120.0, abs=1.0)
    assert events.stride_s == pytest.approx(1.0, abs=0.01)
    assert events.left.peak_indices.size == events.left.peak_times_s.size
    assert events.right.peak_indices.size == events.right.peak_times_s.size


def test_peaks_are_local_maxima_of_the_preprocessed_signal(tmp_path: Path) -> None:
    signal = make_signal(tmp_path / "OAW03-Alphapose-top-front-1.csv")

    events = detect_gait_events(signal, EventConfig())

    y = signal.left_ankle_y_px
    peaks = events.left.peak_indices
    assert np.all(y[peaks] > y[peaks - 1])
    assert np.all(y[peaks] > y[peaks + 1])
    assert np.allclose(signal.time_s[peaks], events.left.peak_times_s)


def test_golden_signal_with_drift_keeps_twenty_events_per_side(tmp_path: Path) -> None:
    signal = make_signal(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        duration_s=20.0,
        drift_hz=0.1,
        drift_amplitude=60.0,
        noise_sd=0.1,
        seed=7,
    )

    events = detect_gait_events(signal, EventConfig())

    expected_left = 0.25 + np.arange(20)
    expected_right = 0.75 + np.arange(20)
    assert events.status == "ok"
    assert events.left.n_events == 20
    assert events.right.n_events == 20
    assert np.max(np.abs(events.left.peak_times_s - expected_left)) <= 0.05
    assert np.max(np.abs(events.right.peak_times_s - expected_right)) <= 0.05


def test_golden_signal_with_twenty_percent_missing_frames_keeps_cadence(
    tmp_path: Path,
) -> None:
    signal = make_signal(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        duration_s=20.0,
        drift_amplitude=60.0,
        noise_sd=0.1,
        nan_fraction=0.2,
        seed=7,
    )

    events = detect_gait_events(signal, EventConfig())

    assert events.status == "ok"
    assert events.cadence_steps_min == pytest.approx(120.0, abs=1.0)
    assert signal.features.left_nan_source_frac == pytest.approx(0.2, abs=0.02)
    assert abs(events.left.n_events - 20) <= 1
    assert abs(events.right.n_events - 20) <= 1


def test_acf_peak_reflects_one_second_periodicity(tmp_path: Path) -> None:
    signal = make_signal(tmp_path / "OAW03-Alphapose-top-front-1.csv")

    events = detect_gait_events(signal, EventConfig())

    assert events.left.acf_peak > 0.9
    assert events.right.acf_peak > 0.9


def test_noise_is_flagged_no_periodicity(tmp_path: Path) -> None:
    sequence = load_pose_csv(write_noise_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv"))
    signal = preprocess(sequence, PreprocessConfig())

    events = detect_gait_events(signal, EventConfig())

    assert events.status == "no_periodicity"
    assert events.cadence_steps_min is None
    assert events.stride_s is None
    assert min(events.left.acf_peak, events.right.acf_peak) < 0.20


def test_too_few_events_is_flagged_invalid(tmp_path: Path) -> None:
    signal = make_signal(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        duration_s=2.2,
    )

    events = detect_gait_events(signal, EventConfig())

    assert events.status == "invalid_events"
    assert events.detail in {"too_few_events:left", "too_few_events:right"}
    assert events.cadence_steps_min is None


def test_stride_at_lower_bound_is_accepted(tmp_path: Path) -> None:
    signal = make_signal(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        gait_hz=2.0,
        noise_sd=0.0,
    )

    events = detect_gait_events(signal, EventConfig())

    assert events.status == "ok"
    assert events.stride_s == pytest.approx(0.5)
    assert events.cadence_steps_min == pytest.approx(240.0)


def test_stride_outside_configured_bounds_is_flagged_invalid(tmp_path: Path) -> None:
    signal = make_signal(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        gait_hz=1.0 / 1.5,
    )

    events = detect_gait_events(signal, EventConfig(stride_max_s=1.05))

    assert events.status == "invalid_events"
    assert events.detail == "too_few_strides"
    assert events.cadence_steps_min is None
    assert events.n_out_of_range_intervals > 0
    assert events.left.n_out_of_range_intervals + events.right.n_out_of_range_intervals == (
        events.n_out_of_range_intervals
    )


def test_periodicity_is_checked_before_event_count(tmp_path: Path) -> None:
    sequence = load_pose_csv(
        write_noise_csv(
            tmp_path / "OAW03-Alphapose-top-front-1.csv",
            duration_s=2.0,
        )
    )
    signal = preprocess(sequence, PreprocessConfig())

    events = detect_gait_events(signal, EventConfig())

    assert events.status == "no_periodicity"


def test_summarize_clip_records_identity_diagnostics_and_counts(tmp_path: Path) -> None:
    sequence = load_pose_csv(write_periodic_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv"))
    signal = preprocess(sequence, PreprocessConfig())
    events = detect_gait_events(signal, EventConfig())

    record = summarize_clip(signal, events)

    assert record.clip_id == sequence.source_path.name
    assert record.clip_key == "OAW03|top|front|1"
    assert record.participant_id == "OAW03"
    assert record.model == "Alphapose"
    assert record.camera_position == "top"
    assert record.walking_direction == "front"
    assert record.trial_index == 1
    assert record.status == "ok"
    assert record.n_events_left >= 3
    assert record.n_events_right >= 3
    assert record.n_stride_intervals >= 4
    assert record.cadence_steps_min == pytest.approx(120.0, abs=1.0)
    assert record.target_hz == 30.0
    assert record.coordinate_frame == "image_px_y_down"
    assert record.signal_kind == "bandpass_zero_phase"
    assert record.time_origin == "first_pose_sample"
    assert record.source_time_offset_s == pytest.approx(0.0)
    assert record.calibration_status == "pixels_only"
    assert record.stride_outside_periodicity_support is False
    assert record.features.source_hz_effective == pytest.approx(30.0, abs=0.1)


def test_summarize_clip_stores_pooled_event_and_acf_totals(tmp_path: Path) -> None:
    sequence = load_pose_csv(write_periodic_csv(tmp_path / "OAW03-Alphapose-top-front-1.csv"))
    signal = preprocess(sequence, PreprocessConfig())
    events = detect_gait_events(signal, EventConfig())

    record = summarize_clip(signal, events)

    assert record.n_events == 40
    assert record.acf_peak > 0.9


def test_clip_cadence_rejects_pooled_values_that_disagree() -> None:
    with pytest.raises(ValueError, match="n_events"):
        replace(clip(), n_events=99)
    with pytest.raises(ValueError, match="acf_peak"):
        replace(clip(), acf_peak=0.99)


def test_peak_separation_is_converted_from_seconds_to_grid_frames() -> None:
    config = EventConfig(peak_min_separation_s=0.5)

    assert minimum_peak_separation_frames(config, 30.0) == 15
    assert minimum_peak_separation_frames(config, 20.0) == 10
    assert minimum_peak_separation_frames(config, 15.0) == 8
    with pytest.raises(ValueError):
        minimum_peak_separation_frames(config, 0.0)


def test_stride_longer_than_periodicity_support_is_flagged_but_kept(
    tmp_path: Path,
) -> None:
    signal = make_signal(
        tmp_path / "OAW03-Alphapose-top-front-1.csv",
        gait_hz=1.0 / 2.1,
        duration_s=30.0,
        noise_sd=0.0,
        hz=30.0,
    )

    events = detect_gait_events(signal, EventConfig())
    record = summarize_clip(signal, events)

    assert events.status == "ok"
    assert record.stride_s == pytest.approx(2.1, abs=0.05)
    assert record.stride_outside_periodicity_support is True


def test_clip_key_is_identical_across_models() -> None:
    alphapose = clip(model="Alphapose")
    detectron = clip(model="Detectron")

    assert alphapose.clip_id != detectron.clip_id
    assert alphapose.clip_key == detectron.clip_key


def test_aggregate_subject_cadence_uses_median_of_accepted_clips() -> None:
    clips = [
        clip(trial=1, cadence=100.0),
        clip(trial=2, cadence=110.0),
        clip(trial=3, cadence=120.0),
        clip(trial=4, status="no_periodicity", cadence=None),
        clip(trial=5, status="invalid_events", cadence=None),
        clip(trial=6, camera_position="bottom", status="no_periodicity", cadence=None),
    ]

    subjects = aggregate_subject_cadence(clips)

    assert len(subjects) == 1
    subject = subjects[0]
    assert subject.participant_id == "OAW03"
    assert subject.model == "Alphapose"
    assert subject.n_clips == 6
    assert subject.n_accepted == 3
    assert subject.cadence_steps_min == pytest.approx(110.0)
    assert subject.camera_positions == ("top",)


def test_aggregate_subject_cadence_returns_none_without_accepted_clips() -> None:
    subjects = aggregate_subject_cadence([clip(status="no_periodicity", cadence=None)])

    assert subjects[0].n_accepted == 0
    assert subjects[0].cadence_steps_min is None


def test_aggregate_subject_cadence_separates_models_and_participants() -> None:
    clips = [
        clip(model="Alphapose", cadence=100.0),
        clip(model="Detectron", trial=2, cadence=104.0),
        clip(participant_id="OAW05", trial=3, cadence=90.0),
    ]

    subjects = aggregate_subject_cadence(clips)

    assert {(subject.participant_id, subject.model) for subject in subjects} == {
        ("OAW03", "Alphapose"),
        ("OAW03", "Detectron"),
        ("OAW05", "Alphapose"),
    }
    assert all(subject.camera_positions == ("top",) for subject in subjects)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"peak_min_separation_s": 0.0},
        {"peak_prominence_sd": 0.0},
        {"min_events_per_side": 0},
        {"min_stride_intervals": 0},
        {"stride_min_s": 0.0},
        {"stride_min_s": 2.0, "stride_max_s": 1.0},
        {"acf_min_lag_s": 0.0},
        {"acf_min_lag_s": 2.0, "acf_max_lag_s": 1.0},
        {"acf_min_peak": 1.0},
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        EventConfig(**kwargs)  # type: ignore[arg-type]


def test_config_allows_sensitivity_sweeps_below_pilot_minimums() -> None:
    config = EventConfig(min_events_per_side=1, min_stride_intervals=1)

    assert config.min_events_per_side == 1
    assert config.min_stride_intervals == 1
