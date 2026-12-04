from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gait_analysis.errors import StageError
from gait_analysis.pose import load_pose_csv
from gait_analysis.windows import (
    FullClipReference,
    MinimumDurationTolerance,
    WindowCadence,
    WindowConfig,
    WindowRequest,
    compare_full_clip_to_reference,
    compute_window_cadence,
    evaluate_minimum_duration,
    summarize_window_results,
    sweep_windows,
)

MODELS = ("Alphapose", "Detectron", "OpenPose")


def write_periodic_csv(
    path: Path,
    *,
    gait_hz: float = 1.0,
    duration_s: float = 20.0,
    hz: float = 30.0,
    noise_sd: float = 0.1,
    seed: int = 7,
    all_nan: bool = False,
) -> Path:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * hz)) + 1
    t = np.arange(n) / hz
    left = 200.0 + 10.0 * np.sin(2.0 * math.pi * gait_hz * t) + rng.normal(0.0, noise_sd, n)
    right = (
        200.0 + 10.0 * np.sin(2.0 * math.pi * gait_hz * t + math.pi) + rng.normal(0.0, noise_sd, n)
    )
    if all_nan:
        left[:] = np.nan
        right[:] = np.nan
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


def write_one_frame_csv(path: Path) -> Path:
    frame = pd.DataFrame(
        {
            "time": [0.0],
            "LAnkle_x": [100.0],
            "LAnkle_y": [200.0],
            "LAnkle_conf": [0.9],
            "RAnkle_x": [120.0],
            "RAnkle_y": [200.0],
            "RAnkle_conf": [0.9],
        }
    )
    frame.to_csv(path, index=False)
    return path


def make_row(
    *,
    participant_id: str = "OAW01",
    model: str = "Alphapose",
    clip_key: str = "OAW01|top|front|1",
    condition_id: str = "centered_3p0s",
    duration_s: float = 3.0,
    position: str = "centered",
    requested_shift_s: float = 0.0,
    status: str = "ok",
    reason: str | None = None,
    cadence_steps_min: float | None = 100.0,
    n_events: int | None = 6,
    n_stride_intervals: int | None = 4,
) -> WindowCadence:
    stride_s = 120.0 / cadence_steps_min if cadence_steps_min is not None else None
    stride_cycles = duration_s / stride_s if stride_s is not None else None
    if status == "ok":
        reason = None
    if status in ("too_short", "invalid_input"):
        n_events = None
        n_stride_intervals = None
        cadence_steps_min = None
        stride_s = None
        stride_cycles = None
    if status != "ok":
        cadence_steps_min = None
        stride_s = None
        stride_cycles = None
    return WindowCadence(
        clip_id=f"{clip_key}-{model}.csv",
        clip_key=clip_key,
        participant_id=participant_id,
        model=model,
        condition_id=condition_id,
        duration_s=duration_s,
        position=position,  # type: ignore[arg-type]
        requested_shift_s=requested_shift_s,
        applied_shift_s=requested_shift_s,
        start_s=None if status in ("too_short", "invalid_input") else 0.0,
        end_s=None if status in ("too_short", "invalid_input") else duration_s,
        clamped=False,
        status=status,  # type: ignore[arg-type]
        reason=reason,
        detail=reason,
        cadence_steps_min=cadence_steps_min,
        stride_s=stride_s,
        stride_cycles=stride_cycles,
        n_events=n_events,
        n_events_left=None if n_events is None else n_events // 2,
        n_events_right=None if n_events is None else n_events - n_events // 2,
        n_stride_intervals=n_stride_intervals,
        acf_peak=None if n_events is None else 0.5,
    )


def test_ten_second_window_recovers_100_steps_per_min(tmp_path: Path) -> None:
    sequence = load_pose_csv(
        write_periodic_csv(
            tmp_path / "OAW01-Alphapose-top-front-1.csv",
            gait_hz=100.0 / 120.0,
        )
    )

    row = compute_window_cadence(sequence, WindowRequest(10.0))

    assert row.status == "ok"
    assert row.reason is None
    assert row.cadence_steps_min == pytest.approx(100.0, abs=1.0)
    assert row.stride_s == pytest.approx(1.2, abs=0.01)
    assert row.stride_cycles == pytest.approx(10.0 / 1.2, abs=0.1)
    assert row.n_events is not None and row.n_events >= 8
    assert row.n_stride_intervals is not None and row.n_stride_intervals >= 4
    assert row.start_s == pytest.approx(5.0)
    assert row.end_s == pytest.approx(15.0)


def test_window_longer_than_clip_is_too_short(tmp_path: Path) -> None:
    sequence = load_pose_csv(
        write_periodic_csv(
            tmp_path / "OAW01-Alphapose-top-front-1.csv",
            duration_s=4.0,
        )
    )

    row = compute_window_cadence(sequence, WindowRequest(5.0))

    assert row.status == "too_short"
    assert row.reason == "clip_shorter_than_window"
    assert row.cadence_steps_min is None
    assert row.start_s is None
    assert row.end_s is None
    assert row.n_events is None


def test_window_equal_to_clip_duration_is_allowed(tmp_path: Path) -> None:
    sequence = load_pose_csv(
        write_periodic_csv(
            tmp_path / "OAW01-Alphapose-top-front-1.csv",
            duration_s=4.0,
        )
    )

    row = compute_window_cadence(sequence, WindowRequest(4.0))

    assert row.status == "ok"
    assert row.cadence_steps_min == pytest.approx(120.0, abs=1.0)
    assert row.start_s == pytest.approx(0.0)
    assert row.end_s == pytest.approx(4.0)


def test_fewer_than_two_frames_is_invalid_input(tmp_path: Path) -> None:
    sequence = load_pose_csv(write_one_frame_csv(tmp_path / "OAW01-Alphapose-top-front-1.csv"))

    row = compute_window_cadence(sequence, WindowRequest(3.0))

    assert row.status == "invalid_input"
    assert row.reason == "fewer_than_two_frames"
    assert row.cadence_steps_min is None


def test_all_missing_ankles_are_invalid_input(tmp_path: Path) -> None:
    sequence = load_pose_csv(
        write_periodic_csv(
            tmp_path / "OAW01-Alphapose-top-front-1.csv",
            all_nan=True,
        )
    )

    row = compute_window_cadence(sequence, WindowRequest(10.0))

    assert row.status == "invalid_input"
    assert row.reason == "preprocess_failed"
    assert row.detail is not None and "fewer than two valid samples" in row.detail
    assert row.cadence_steps_min is None


def test_noise_is_no_periodicity(tmp_path: Path) -> None:
    sequence = load_pose_csv(write_noise_csv(tmp_path / "OAW01-Alphapose-top-front-1.csv"))

    row = compute_window_cadence(sequence, WindowRequest(10.0))

    assert row.status == "no_periodicity"
    assert row.reason == "acf_below_threshold"
    assert row.cadence_steps_min is None
    assert row.n_events is not None


def test_short_window_has_insufficient_events(tmp_path: Path) -> None:
    sequence = load_pose_csv(
        write_periodic_csv(
            tmp_path / "OAW01-Alphapose-top-front-1.csv",
            duration_s=20.0,
        )
    )

    row = compute_window_cadence(sequence, WindowRequest(2.2))

    assert row.status == "insufficient_events"
    assert row.reason in {"too_few_events:left", "too_few_events:right"}
    assert row.cadence_steps_min is None
    assert row.n_events is not None and row.n_events < 6


def test_shifted_window_clamps_at_clip_end(tmp_path: Path) -> None:
    sequence = load_pose_csv(
        write_periodic_csv(
            tmp_path / "OAW01-Alphapose-top-front-1.csv",
            duration_s=4.0,
        )
    )

    row = compute_window_cadence(
        sequence,
        WindowRequest(3.0, position="shifted", shift_s=1.0),
    )

    assert row.status == "ok"
    assert row.start_s == pytest.approx(1.0)
    assert row.end_s == pytest.approx(4.0)
    assert row.applied_shift_s == pytest.approx(0.5)
    assert row.clamped is True


def test_unclamped_shift_preserves_the_requested_offset(tmp_path: Path) -> None:
    sequence = load_pose_csv(
        write_periodic_csv(
            tmp_path / "OAW01-Alphapose-top-front-1.csv",
            duration_s=10.0,
        )
    )

    row = compute_window_cadence(
        sequence,
        WindowRequest(3.0, position="shifted", shift_s=1.0),
    )

    assert row.start_s == pytest.approx(4.5)
    assert row.end_s == pytest.approx(7.5)
    assert row.applied_shift_s == pytest.approx(1.0)
    assert row.clamped is False


def test_window_config_covers_six_durations_and_two_positions() -> None:
    config = WindowConfig()

    requests = config.requests()

    assert len(requests) == 12
    assert [request.duration_s for request in requests[::2]] == [3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    assert all(
        request.position == "centered" and request.shift_s == 0.0 for request in requests[::2]
    )
    assert all(
        request.position == "shifted" and request.shift_s == 1.0 for request in requests[1::2]
    )
    assert len({request.condition_id for request in requests}) == 12


def test_window_cadence_rejects_inconsistent_status() -> None:
    with pytest.raises(ValueError):
        make_row(status="ok", cadence_steps_min=None)
    with pytest.raises(ValueError):
        make_row(status="no_periodicity", reason=None)
    with pytest.raises(ValueError):
        make_row(status="too_short", reason=None)


def test_summary_reports_failure_rates_subject_mae_and_cycles() -> None:
    config = WindowConfig(durations_s=(3.0, 4.0))
    references = {"OAW01": 100.0, "OAW02": 110.0}
    rows: list[WindowCadence] = []
    full_rows: list[WindowCadence] = []
    for participant_id, reference in references.items():
        for model in MODELS:
            clip_key = f"{participant_id}|top|front|1"
            full_rows.append(
                make_row(
                    participant_id=participant_id,
                    model=model,
                    clip_key=clip_key,
                    condition_id="full_clip",
                    duration_s=10.0,
                    cadence_steps_min=reference + 0.5,
                )
            )
            rows.append(
                make_row(
                    participant_id=participant_id,
                    model=model,
                    clip_key=clip_key,
                    condition_id="centered_3p0s",
                    duration_s=3.0,
                    cadence_steps_min=reference + 3.0,
                )
            )
            rows.append(
                make_row(
                    participant_id=participant_id,
                    model=model,
                    clip_key=clip_key,
                    condition_id="shifted_p1p0_3p0s",
                    duration_s=3.0,
                    position="shifted",
                    requested_shift_s=1.0,
                    status="insufficient_events",
                    reason="too_few_strides",
                )
            )
            rows.append(
                make_row(
                    participant_id=participant_id,
                    model=model,
                    clip_key=clip_key,
                    condition_id="centered_4p0s",
                    duration_s=4.0,
                    cadence_steps_min=reference + 1.0,
                )
            )
            rows.append(
                make_row(
                    participant_id=participant_id,
                    model=model,
                    clip_key=clip_key,
                    condition_id="shifted_p1p0_4p0s",
                    duration_s=4.0,
                    position="shifted",
                    requested_shift_s=1.0,
                    cadence_steps_min=reference + 2.0,
                )
            )

    report = summarize_window_results(rows, full_rows, references, config)

    assert report.n_model_clips == 6
    assert report.n_unique_clips == 2
    assert report.n_participants == 2
    assert report.n_invalid_input == 0

    condition = report.condition("centered_4p0s")
    assert condition.n_attempted == 6
    assert condition.n_ok == 6
    assert condition.failure_rate_all == 0.0
    assert condition.failure_rate_evaluable == 0.0

    model = condition.model("Alphapose")
    assert model.n_attempted == 2
    assert model.n_ok == 2
    assert model.mae_vs_reference_steps_min == pytest.approx(1.0)
    assert model.worst_subject_mae_steps_min == pytest.approx(1.0)
    assert model.paired_mae_vs_full_clip_steps_min == pytest.approx(0.5)
    assert model.paired_bias_vs_full_clip_steps_min == pytest.approx(0.5)
    assert model.n_participants_estimated == 2
    assert model.n_participants_missing == 0
    assert model.median_n_events == pytest.approx(6.0)
    assert model.median_n_stride_intervals == pytest.approx(4.0)

    assert condition.reference_stride_cycles.n == 2
    assert condition.reference_stride_cycles.median == pytest.approx(3.5)
    assert condition.observed_stride_cycles.n == 2

    failed = report.condition("shifted_p1p0_3p0s")
    assert failed.n_ok == 0
    assert failed.failure_rate_all == 1.0
    assert failed.failure_counts == {"insufficient_events": 6}
    assert failed.reason_counts == {"too_few_strides": 6}


def test_summary_requires_a_reference_for_every_participant() -> None:
    config = WindowConfig(durations_s=(3.0,), positions=("centered",))
    rows = [make_row(condition_id="centered_3p0s")]
    full_rows = [make_row(condition_id="full_clip", duration_s=10.0)]

    with pytest.raises(StageError, match="no reference cadence"):
        summarize_window_results(rows, full_rows, {"OAW02": 100.0}, config)


def test_summary_rejects_an_empty_input() -> None:
    with pytest.raises(StageError, match="empty"):
        summarize_window_results([], [], {}, WindowConfig(durations_s=(3.0,)))


def test_full_clip_parity_accepts_matching_cadences() -> None:
    rows = [
        make_row(condition_id="full_clip", duration_s=10.0, cadence_steps_min=100.0),
        make_row(
            participant_id="OAW02",
            model="Detectron",
            clip_key="OAW02|bottom|back|2",
            condition_id="full_clip",
            duration_s=10.0,
            cadence_steps_min=110.0,
        ),
    ]
    references = [
        FullClipReference(
            clip_id="OAW01|top|front|1-Alphapose.csv",
            participant_id="OAW01",
            model="Alphapose",
            cadence_steps_min=100.0,
        ),
        FullClipReference(
            clip_id="OAW02|bottom|back|2-Detectron.csv",
            participant_id="OAW02",
            model="Detectron",
            cadence_steps_min=110.0,
        ),
    ]

    parity = compare_full_clip_to_reference(rows, references, tolerance=1e-9)

    assert parity.match is True
    assert parity.n_rows == 2
    assert parity.n_mismatched == 0
    assert parity.max_abs_cadence_delta_steps_min == pytest.approx(0.0)


def test_full_clip_parity_detects_a_cadence_mismatch() -> None:
    rows = [make_row(condition_id="full_clip", duration_s=10.0, cadence_steps_min=101.0)]
    references = [
        FullClipReference(
            clip_id="OAW01|top|front|1-Alphapose.csv",
            participant_id="OAW01",
            model="Alphapose",
            cadence_steps_min=100.0,
        )
    ]

    parity = compare_full_clip_to_reference(rows, references, tolerance=1e-9)

    assert parity.match is False
    assert parity.n_mismatched == 1
    assert parity.max_abs_cadence_delta_steps_min == pytest.approx(1.0)
    assert parity.errors


def test_minimum_duration_requires_every_model_to_meet_tolerance() -> None:
    config = WindowConfig(durations_s=(3.0, 4.0), positions=("centered",))
    references = {"OAW01": 100.0}
    rows: list[WindowCadence] = []
    full_rows: list[WindowCadence] = []
    for model in MODELS:
        error = 3.0 if model == "OpenPose" else 1.0
        full_rows.append(
            make_row(
                model=model,
                condition_id="full_clip",
                duration_s=10.0,
                cadence_steps_min=100.0 + error,
            )
        )
        for condition_id, duration in (("centered_3p0s", 3.0), ("centered_4p0s", 4.0)):
            rows.append(
                make_row(
                    model=model,
                    condition_id=condition_id,
                    duration_s=duration,
                    cadence_steps_min=100.0 + error,
                )
            )

    report = summarize_window_results(rows, full_rows, references, config)
    tolerance = MinimumDurationTolerance()
    result = evaluate_minimum_duration(report, tolerance, position="centered")

    assert result.selected_duration_s is None
    assert result.selected_condition_ids == ()
    assert "no safe" in result.conclusion.lower()
    assert "stride cycles" in result.conclusion.lower()

    per_model = evaluate_minimum_duration(
        report,
        tolerance,
        position="centered",
        model="Alphapose",
    )
    assert per_model.selected_duration_s == 3.0
    assert per_model.checks[0].model == "Alphapose"
    assert per_model.checks[0].worst_model == "Alphapose"

    relaxed = replace(tolerance, mae_max_steps_min=4.0)
    relaxed_result = evaluate_minimum_duration(report, relaxed, position="centered")
    assert relaxed_result.selected_duration_s == 3.0
    assert relaxed_result.selected_condition_ids == ("centered_3p0s",)
    assert relaxed_result.equivalent_stride_cycles_median == pytest.approx(2.5)
    assert relaxed_result.checks[0].worst_model == "OpenPose"
    assert relaxed_result.checks[0].coverage_complete is True


def test_window_config_rejects_colliding_condition_ids() -> None:
    with pytest.raises(ValueError, match="duplicate condition ids"):
        WindowConfig(durations_s=(3.0, 3.04)).requests()


def test_summary_rejects_rows_that_do_not_match_their_condition() -> None:
    config = WindowConfig(durations_s=(3.0,), positions=("centered",))
    rows = [make_row(condition_id="centered_3p0s", duration_s=3.5)]
    full_rows = [make_row(condition_id="full_clip", duration_s=10.0)]

    with pytest.raises(StageError, match="does not match condition"):
        summarize_window_results(rows, full_rows, {"OAW01": 100.0}, config)


def test_summary_rejects_duplicate_model_clip_rows() -> None:
    config = WindowConfig(durations_s=(3.0,), positions=("centered",))
    rows = [
        make_row(condition_id="centered_3p0s"),
        make_row(condition_id="centered_3p0s"),
    ]
    full_rows = [make_row(condition_id="full_clip", duration_s=10.0)]

    with pytest.raises(StageError, match="duplicate model-clip row"):
        summarize_window_results(rows, full_rows, {"OAW01": 100.0}, config)


def test_sweep_windows_runs_the_full_clip_and_every_request(tmp_path: Path) -> None:
    sequence = load_pose_csv(
        write_periodic_csv(
            tmp_path / "OAW01-Alphapose-top-front-1.csv",
            duration_s=20.0,
        )
    )

    report = sweep_windows(
        [sequence],
        {"OAW01": 120.0},
        WindowConfig(durations_s=(3.0, 4.0)),
    )

    assert len(report.conditions) == 4
    assert all(condition.n_attempted == 1 for condition in report.conditions)
    assert len(report.full_clip_rows) == 1
    assert report.full_clip_rows[0].condition_id == "full_clip"
    assert report.full_clip_rows[0].cadence_steps_min == pytest.approx(120.0, abs=1.0)
    assert report.full_clip_rows[0].status == "ok"
