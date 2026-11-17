from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gait_analysis.errors import PoseValidationError, StageError
from gait_analysis.events import (
    EventConfig,
    detect_gait_events,
    summarize_clip,
)
from gait_analysis.pose import PoseSequence, load_pose_csv, slice_pose_sequence
from gait_analysis.preprocessing import PreprocessConfig, preprocess
from gait_analysis.stress import (
    MethodStressMetrics,
    StressCondition,
    StressConfig,
    StressReport,
    WindowSpec,
    add_ankle_jitter,
    default_conditions,
    derive_seed,
    drop_frames,
    evaluate_condition,
    evaluate_stress,
    mask_ankle_keypoints,
    rank_methods,
    shift_ankle_track,
    step_time_summary,
    window_bounds,
)


def write_pose_csv(
    path: Path,
    *,
    gait_hz: float = 1.0,
    duration_s: float = 20.0,
    hz: float = 30.0,
    noise_sd: float = 0.1,
    phase_shift_s: float = 0.0,
    irregular: bool = False,
    include_joints: bool = False,
    seed: int = 7,
) -> Path:
    rng = np.random.default_rng(seed)
    n = int(round(duration_s * hz))
    if irregular:
        dt = np.full(n - 1, 1.0 / hz)
        dt[::37] = 0.05
        t = np.concatenate([[0.0], np.cumsum(dt)])
        n = t.size
    else:
        t = np.arange(n) / hz
    base = 200.0 + 20.0 * np.sin(2.0 * math.pi * 0.1 * t)
    left = base + 10.0 * np.sin(2.0 * math.pi * gait_hz * t)
    right = base + 10.0 * np.sin(2.0 * math.pi * gait_hz * (t - phase_shift_s) + math.pi)
    left = left + rng.normal(0.0, noise_sd, n)
    right = right + rng.normal(0.0, noise_sd, n)
    values: dict[str, np.ndarray] = {
        "time": t,
        "LAnkle_x": np.full(n, 100.0),
        "LAnkle_y": left,
        "LAnkle_conf": np.full(n, 0.9),
        "RAnkle_x": np.full(n, 120.0),
        "RAnkle_y": right,
        "RAnkle_conf": np.full(n, 0.9),
    }
    if include_joints:
        for joint, y_value, x_value in (
            ("LHip", 100.0, 100.0),
            ("RHip", 100.0, 120.0),
            ("LKnee", 150.0, 100.0),
            ("RKnee", 150.0, 120.0),
        ):
            values[f"{joint}_x"] = np.full(n, x_value) + rng.normal(0.0, 0.2, n)
            values[f"{joint}_y"] = np.full(n, y_value) + rng.normal(0.0, 0.2, n)
            values[f"{joint}_conf"] = np.full(n, 0.9)
    pd.DataFrame(values).to_csv(path, index=False)
    return path


def write_stress_corpus(root: Path) -> tuple[dict[str, PoseSequence], dict[str, float]]:
    """Three participants, three models, two clips each."""

    for participant_index, participant_id in enumerate(("OAW01", "OAW02", "OAW03")):
        gait_hz = 1.0 + 0.1 * participant_index
        for model_index, model in enumerate(("Alphapose", "Detectron", "OpenPose")):
            model_hz = gait_hz * (1.0 + 0.01 * (model_index - 1))
            for trial in (1, 2):
                path = root / f"{participant_id}-{model}-top-front-{trial}.csv"
                write_pose_csv(
                    path,
                    gait_hz=model_hz,
                    duration_s=20.0,
                    noise_sd=0.5,
                    irregular=trial == 1,
                    include_joints=True,
                    seed=1000 + participant_index * 100 + model_index * 10 + trial,
                )
                if model == "Detectron" and trial == 2:
                    frame = pd.read_csv(path)
                    frame.loc[100:120, "LKnee_x"] = np.nan
                    frame.loc[200:230, "LKnee_conf"] = 0.1
                    frame.to_csv(path, index=False)
    sequences = {path.name: load_pose_csv(path) for path in sorted(root.glob("*.csv"))}
    references = {
        "OAW01": 120.0,
        "OAW02": 132.0,
        "OAW03": 144.0,
    }
    return sequences, references


def test_default_conditions_cover_every_acceptance_family() -> None:
    config = StressConfig()
    conditions = default_conditions(config)

    families = {condition.family for condition in conditions}
    assert families == {
        "reference",
        "window",
        "channel_shift",
        "filter",
        "peak",
        "resampling",
        "dropped_frames",
        "jitter",
        "missing",
    }

    window_shifts = {
        condition.window.shift_s for condition in conditions if condition.window is not None
    }
    assert window_shifts == {-1.0, -0.5, 0.0, 0.5, 1.0}
    channel_shifts = {
        condition.channel_shift_s for condition in conditions if condition.family == "channel_shift"
    }
    assert channel_shifts == {-0.3, -0.2, -0.1, 0.1, 0.2, 0.3}
    bands = {
        (condition.band_low_hz, condition.band_high_hz)
        for condition in conditions
        if condition.family == "filter"
    }
    assert bands == {(0.4, 4.0), (0.5, 4.0), (0.6, 4.0)}
    peak_separations = {
        condition.peak_min_separation_s for condition in conditions if condition.family == "peak"
    }
    peak_prominences = {
        condition.peak_prominence_sd for condition in conditions if condition.family == "peak"
    }
    assert peak_separations == {0.4, 0.5, 0.6}
    assert {round(value * config.target_hz) for value in peak_separations} == {12, 15, 18}
    assert peak_prominences == {0.2, 0.3, 0.4}
    assert {
        condition.drop_fraction for condition in conditions if condition.family == "dropped_frames"
    } == {0.10, 0.25, 0.40}
    assert {condition.jitter_sd_px for condition in conditions if condition.family == "jitter"} == {
        1.0,
        2.0,
        4.0,
    }
    assert {
        condition.missing_fraction for condition in conditions if condition.family == "missing"
    } == {0.20, 0.40, 0.60}

    ids = [condition.condition_id for condition in conditions]
    assert len(ids) == len(set(ids))
    assert len(conditions) == 35
    assert conditions[0].condition_id == "clean_full"
    assert conditions[0].control_id is None
    assert {
        "clean_center80",
        "window_shift_m1p0",
        "window_shift_m0p5",
        "window_shift_p0p5",
        "window_shift_p1p0",
        "filter_0p4_4",
        "filter_0p5_4",
        "filter_0p6_4",
        "peak_sep0p4_prom0p2",
        "peak_sep0p4_prom0p4",
        "peak_sep0p6_prom0p4",
        "resampling_30hz",
        "resampling_native",
        "drop_10",
        "drop_25",
        "drop_40",
        "jitter_1",
        "jitter_2",
        "jitter_4",
        "missing_20",
        "missing_40",
        "missing_60",
    } <= set(ids)
    assert all("pp" not in condition_id for condition_id in ids)
    for index, condition in enumerate(conditions):
        if condition.control_id is None:
            continue
        assert condition.control_id in ids[:index]
    assert StressConfig(window_fraction=0.8).window_fraction == 0.8


def test_window_bounds_are_centered_and_clamped(tmp_path: Path) -> None:
    path = tmp_path / "OAW03-Alphapose-top-front-1.csv"
    write_pose_csv(path, duration_s=10.0, noise_sd=0.0)
    sequence = load_pose_csv(path)
    span_s = float(sequence.time_s[-1] - sequence.time_s[0])
    length_s = 0.8 * span_s
    default_start = float(sequence.time_s[0]) + 0.5 * (span_s - length_s)

    centered = window_bounds(sequence, WindowSpec(fraction=0.8, shift_s=0.0))
    assert centered.start_s == pytest.approx(default_start)
    assert centered.end_s == pytest.approx(default_start + length_s)
    assert centered.applied_shift_s == pytest.approx(0.0)
    assert centered.clamped is False

    shifted = window_bounds(sequence, WindowSpec(fraction=0.8, shift_s=0.5))
    assert shifted.start_s == pytest.approx(default_start + 0.5)
    assert shifted.end_s == pytest.approx(default_start + length_s + 0.5)
    assert shifted.applied_shift_s == pytest.approx(0.5)
    assert shifted.clamped is False

    clamped_high = window_bounds(sequence, WindowSpec(fraction=0.8, shift_s=2.0))
    max_start = float(sequence.time_s[-1]) - length_s
    assert clamped_high.start_s == pytest.approx(max_start)
    assert clamped_high.end_s == pytest.approx(float(sequence.time_s[-1]))
    assert clamped_high.applied_shift_s == pytest.approx(max_start - default_start)
    assert clamped_high.clamped is True

    clamped_low = window_bounds(sequence, WindowSpec(fraction=0.8, shift_s=-2.0))
    assert clamped_low.start_s == pytest.approx(float(sequence.time_s[0]))
    assert clamped_low.end_s == pytest.approx(float(sequence.time_s[0]) + length_s)
    assert clamped_low.applied_shift_s == pytest.approx(-default_start)
    assert clamped_low.clamped is True


def test_slice_pose_sequence_keeps_metadata_and_recomputes_missing(tmp_path: Path) -> None:
    path = tmp_path / "OAW03-Alphapose-top-front-1.csv"
    write_pose_csv(path, duration_s=10.0, noise_sd=0.0)
    frame = pd.read_csv(path)
    frame.loc[0:30, "LAnkle_y"] = np.nan
    frame.to_csv(path, index=False)
    sequence = load_pose_csv(path)

    cropped = slice_pose_sequence(sequence, 2.0, 8.0)

    assert cropped.time_s[0] == pytest.approx(2.0, abs=0.05)
    assert cropped.time_s[-1] == pytest.approx(8.0, abs=0.05)
    assert cropped.source_path == sequence.source_path
    assert cropped.participant_id == sequence.participant_id
    assert cropped.model == sequence.model
    assert cropped.camera_position == sequence.camera_position
    assert cropped.walking_direction == sequence.walking_direction
    assert cropped.trial_index == sequence.trial_index
    assert cropped.values["LAnkle_y"].shape == cropped.time_s.shape
    assert cropped.missing_frac["LAnkle_y"] == pytest.approx(0.0)


def test_drop_frames_is_seeded_and_keeps_the_requested_fraction(tmp_path: Path) -> None:
    path = tmp_path / "OAW03-Alphapose-top-front-1.csv"
    write_pose_csv(path, duration_s=20.0)
    sequence = load_pose_csv(path)

    first = drop_frames(sequence, 0.25, np.random.default_rng(11))
    second = drop_frames(sequence, 0.25, np.random.default_rng(11))
    other = drop_frames(sequence, 0.25, np.random.default_rng(12))

    expected = sequence.n_frames - int(round(0.25 * sequence.n_frames))
    assert first.n_frames == expected
    np.testing.assert_array_equal(first.time_s, second.time_s)
    assert not np.array_equal(first.time_s, other.time_s)
    assert np.all(np.diff(first.time_s) > 0.0)
    assert first.values["LAnkle_y"].shape == first.time_s.shape


def test_jitter_is_seeded_and_scaled_in_pixels(tmp_path: Path) -> None:
    path = tmp_path / "OAW03-Alphapose-top-front-1.csv"
    write_pose_csv(path, duration_s=20.0, noise_sd=0.0)
    sequence = load_pose_csv(path)

    first = add_ankle_jitter(sequence, 2.0, np.random.default_rng(5))
    second = add_ankle_jitter(sequence, 2.0, np.random.default_rng(5))
    zero = add_ankle_jitter(sequence, 0.0, np.random.default_rng(5))

    np.testing.assert_allclose(first.left.y_px, second.left.y_px)
    np.testing.assert_allclose(zero.left.y_px, sequence.left.y_px)
    difference = first.left.y_px - sequence.left.y_px
    assert float(np.std(difference)) == pytest.approx(2.0, rel=0.05)
    np.testing.assert_allclose(first.values["LAnkle_y"], first.left.y_px)


def test_mask_ankle_keypoints_is_seeded_and_removes_both_sides(tmp_path: Path) -> None:
    path = tmp_path / "OAW03-Alphapose-top-front-1.csv"
    write_pose_csv(path, duration_s=20.0, noise_sd=0.0, include_joints=True)
    sequence = load_pose_csv(path)

    first = mask_ankle_keypoints(sequence, 0.4, np.random.default_rng(5))
    second = mask_ankle_keypoints(sequence, 0.4, np.random.default_rng(5))
    other = mask_ankle_keypoints(sequence, 0.4, np.random.default_rng(6))
    zero = mask_ankle_keypoints(sequence, 0.0, np.random.default_rng(5))

    np.testing.assert_array_equal(
        np.isfinite(first.values["LAnkle_y"]),
        np.isfinite(second.values["LAnkle_y"]),
    )
    assert not np.array_equal(
        np.isfinite(first.values["LAnkle_y"]),
        np.isfinite(other.values["LAnkle_y"]),
    )
    masked = ~np.isfinite(first.values["LAnkle_y"])
    assert masked.mean() == pytest.approx(0.4, abs=0.01)
    np.testing.assert_array_equal(masked, ~np.isfinite(first.values["RAnkle_y"]))
    np.testing.assert_array_equal(masked, ~np.isfinite(first.left.confidence))
    np.testing.assert_array_equal(masked, ~np.isfinite(first.right.confidence))
    np.testing.assert_array_equal(first.values["LKnee_x"], sequence.values["LKnee_x"])
    np.testing.assert_allclose(zero.left.y_px, sequence.left.y_px)


def test_stress_condition_keeps_one_perturbation_family() -> None:
    with pytest.raises(ValueError, match="filter band"):
        StressCondition(
            condition_id="bad",
            family="jitter",
            description="bad",
            jitter_sd_px=1.0,
            band_low_hz=0.4,
        )
    with pytest.raises(ValueError, match="peak rules"):
        StressCondition(
            condition_id="bad",
            family="dropped_frames",
            description="bad",
            drop_fraction=0.1,
            peak_prominence_sd=0.4,
        )
    with pytest.raises(ValueError, match="resampling"):
        StressCondition(
            condition_id="bad",
            family="filter",
            description="bad",
            band_low_hz=0.4,
            resample_to_target=False,
        )
    with pytest.raises(ValueError, match="positive fraction"):
        StressCondition(
            condition_id="bad",
            family="missing",
            description="bad",
        )
    with pytest.raises(ValueError, match="window"):
        StressCondition(
            condition_id="bad",
            family="jitter",
            description="bad",
            jitter_sd_px=1.0,
            window=WindowSpec(),
        )


def test_preprocess_config_requires_an_explicit_target_rate() -> None:
    condition = StressCondition("clean_full", "reference", "full clip")

    with pytest.raises(TypeError):
        condition.preprocess_config(30.0)

    assert condition.preprocess_config(target_hz=25.0).target_hz == 25.0


def test_shift_ankle_track_delays_the_right_signal(tmp_path: Path) -> None:
    path = tmp_path / "OAW03-Alphapose-top-front-1.csv"
    write_pose_csv(path, duration_s=20.0, noise_sd=0.0)
    sequence = load_pose_csv(path)

    shifted = shift_ankle_track(sequence, "right", 0.2)

    np.testing.assert_allclose(shifted.left.y_px, sequence.left.y_px)
    np.testing.assert_allclose(shifted.right.confidence, sequence.right.confidence)
    np.testing.assert_allclose(shifted.values["RAnkle_y"], shifted.right.y_px)
    interior = (shifted.time_s >= 0.5) & (shifted.time_s <= 19.5)
    expected = np.interp(
        shifted.time_s[interior] - 0.2,
        sequence.time_s,
        sequence.right.y_px,
    )
    np.testing.assert_allclose(shifted.right.y_px[interior], expected, atol=1e-9)
    assert np.isnan(shifted.right.y_px[0])


def test_native_resampling_keeps_source_timestamps(tmp_path: Path) -> None:
    path = tmp_path / "OAW03-Alphapose-top-front-1.csv"
    write_pose_csv(path, irregular=True, noise_sd=0.0)
    sequence = load_pose_csv(path)

    signal = preprocess(sequence, PreprocessConfig(resample_to_target=False))

    assert signal.analysis_grid == "source_timestamps"
    assert signal.analysis_rate_hz == pytest.approx(signal.features.source_hz_median)
    assert signal.signal_kind == "bandpass_zero_phase_native_timestamps"
    np.testing.assert_allclose(signal.time_s, sequence.time_s - sequence.time_s[0])
    assert signal.time_s.size == sequence.n_frames

    events = detect_gait_events(signal, EventConfig())
    assert events.status == "ok"
    assert events.cadence_steps_min == pytest.approx(120.0, abs=2.0)
    record = summarize_clip(signal, events)
    assert record.target_hz == pytest.approx(30.0)
    assert record.analysis_rate_hz == pytest.approx(signal.features.source_hz_median)


def test_native_and_uniform_resampling_agree_on_a_regular_grid(tmp_path: Path) -> None:
    path = tmp_path / "OAW03-Alphapose-top-front-1.csv"
    write_pose_csv(path, irregular=False, noise_sd=0.0)
    sequence = load_pose_csv(path)

    uniform = detect_gait_events(preprocess(sequence, PreprocessConfig()), EventConfig())
    native = detect_gait_events(
        preprocess(sequence, PreprocessConfig(resample_to_target=False)),
        EventConfig(),
    )

    assert uniform.status == "ok"
    assert native.status == "ok"
    assert native.cadence_steps_min == pytest.approx(uniform.cadence_steps_min, abs=1.0)


def test_step_time_summary_reports_phase_offset(tmp_path: Path) -> None:
    path = tmp_path / "OAW03-Alphapose-top-front-1.csv"
    write_pose_csv(path, noise_sd=0.0)
    sequence = load_pose_csv(path)
    clean = detect_gait_events(preprocess(sequence, PreprocessConfig()), EventConfig())

    shifted_sequence = shift_ankle_track(sequence, "right", 0.2)
    shifted = detect_gait_events(
        preprocess(shifted_sequence, PreprocessConfig()),
        EventConfig(),
    )

    clean_summary = step_time_summary([(clean.left.peak_times_s, clean.right.peak_times_s)])
    shifted_summary = step_time_summary([(shifted.left.peak_times_s, shifted.right.peak_times_s)])

    assert clean_summary.pooled_median_s == pytest.approx(0.5, abs=0.03)
    assert shifted_summary.pooled_median_s == pytest.approx(0.5, abs=0.03)
    assert clean_summary.left_right_offset_median_abs_s == pytest.approx(0.5, abs=0.03)
    # Nearest-neighbour offset wraps at half a stride: +0.2 s from the clean
    # 0.5 s offset moves the nearest right heel strike to 0.3 s away. The
    # within-side stride, and therefore cadence, is unchanged.
    assert shifted_summary.left_right_offset_median_abs_s == pytest.approx(0.3, abs=0.03)
    assert (
        shifted_summary.left_right_offset_median_abs_s
        < clean_summary.left_right_offset_median_abs_s
    )
    assert shifted.cadence_steps_min == pytest.approx(clean.cadence_steps_min, abs=1.0)


def test_derive_seed_is_stable_and_condition_specific() -> None:
    first = derive_seed(20261118, "jitter_4", "OAW01-Alphapose-top-front-1.csv")
    second = derive_seed(20261118, "jitter_4", "OAW01-Alphapose-top-front-1.csv")
    other_condition = derive_seed(20261118, "drop_25", "OAW01-Alphapose-top-front-1.csv")
    other_clip = derive_seed(20261118, "jitter_4", "OAW02-Alphapose-top-front-1.csv")

    assert first == second
    assert first != other_condition
    assert first != other_clip
    assert 0 <= first < 2**32


def test_rank_methods_averages_tied_positions() -> None:
    def row(method: str, mae: float) -> MethodStressMetrics:
        return MethodStressMetrics(
            method=method,
            label=method,
            description="ranking fixture",
            n_subjects=3,
            n_clips=6,
            mae_steps_min=mae,
            pearson_r=None,
            bland_altman_bias_steps_min=None,
            bland_altman_loa_low_steps_min=None,
            bland_altman_loa_high_steps_min=None,
            worst_subject_mae_steps_min=mae,
            rank=None,
            subject_errors=(),
        )

    methods = (
        row("B5", 1.0),
        row("B3", 1.0 + 5e-10),
        row("P2", 1.0 + 2e-9),
    )
    ranked, ranks = rank_methods(methods)

    assert [method.method for method in ranked] == ["B5", "B3", "P2"]
    assert ranks["B5"] == pytest.approx(1.5)
    assert ranks["B3"] == pytest.approx(1.5)
    assert ranks["P2"] == pytest.approx(3.0)


def test_rank_methods_does_not_chain_tolerances() -> None:
    def row(method: str, mae: float) -> MethodStressMetrics:
        return MethodStressMetrics(
            method=method,
            label=method,
            description="ranking fixture",
            n_subjects=3,
            n_clips=6,
            mae_steps_min=mae,
            pearson_r=None,
            bland_altman_bias_steps_min=None,
            bland_altman_loa_low_steps_min=None,
            bland_altman_loa_high_steps_min=None,
            worst_subject_mae_steps_min=mae,
            rank=None,
            subject_errors=(),
        )

    methods = (
        row("B5", 1.0),
        row("B3", 1.0 + 0.8e-9),
        row("P2", 1.0 + 1.6e-9),
    )
    _, ranks = rank_methods(methods)

    assert ranks["B5"] == pytest.approx(1.5)
    assert ranks["B3"] == pytest.approx(1.5)
    assert ranks["P2"] == pytest.approx(3.0)


def test_step_time_uses_mapping_keys_when_they_are_not_file_names(tmp_path: Path) -> None:
    sequences, references = write_stress_corpus(tmp_path)
    remapped = {
        f"clip-{index:03d}": sequence
        for index, sequence in enumerate(
            sorted(sequences.values(), key=lambda item: item.source_path.name)
        )
    }
    condition = StressCondition("clean_full", "reference", "full clip")

    report = evaluate_stress(
        remapped,
        references,
        conditions=(condition,),
        config=StressConfig(seed=1),
    )

    clean = report.conditions[0]
    assert clean.n_clips_accepted == 18
    assert clean.step_time.n_clips == 18
    assert clean.step_time.n_step_intervals > 0
    assert clean.step_time.pooled_median_s is not None


def test_evaluate_stress_rejects_missing_reference_cadence(tmp_path: Path) -> None:
    sequences, references = write_stress_corpus(tmp_path)
    del references["OAW03"]
    condition = StressCondition("clean_full", "reference", "full clip")

    with pytest.raises(StageError) as excinfo:
        evaluate_stress(sequences, references, conditions=(condition,))

    assert excinfo.value.stage == "stress"
    assert "missing reference cadence" in excinfo.value.reason


def test_evaluate_condition_reports_all_preprocess_failures(tmp_path: Path) -> None:
    path = tmp_path / "OAW01-Alphapose-top-front-1.csv"
    write_pose_csv(path, hz=5.0, duration_s=20.0, noise_sd=0.0)
    sequence = load_pose_csv(path)
    condition = StressCondition("clean_full", "reference", "full clip")

    summary = evaluate_condition({"clip": sequence}, {"OAW01": 120.0}, condition)

    assert summary.n_clips_total == 1
    assert summary.n_clips_accepted == 0
    assert summary.n_stage_failures == 1
    assert summary.n_stage_failure_clips == 1
    assert summary.stage_failures_by_stage == {"preprocess": 1}
    assert summary.stage_failure_examples[0].clip_id == "clip"
    assert summary.stage_failure_examples[0].source_file == path.name
    assert "below" in summary.stage_failure_examples[0].reason
    assert summary.not_estimable_reason == "every clip failed before producing a cadence"
    assert summary.context.n_source_frames_total == 0
    assert summary.vs_control is None


def test_evaluate_condition_records_window_failure_by_mapping_key(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    path = tmp_path / "OAW01-Alphapose-top-front-1.csv"
    write_pose_csv(path, duration_s=20.0, noise_sd=0.0)
    sequence = load_pose_csv(path)

    def fail_slice(*args, **kwargs):
        raise PoseValidationError("window contains fewer than two frames")

    monkeypatch.setattr("gait_analysis.stress.slice_pose_sequence", fail_slice)
    condition = StressCondition(
        "clean_center80",
        "reference",
        "central window",
        window=WindowSpec(),
    )

    summary = evaluate_condition({"clip-001": sequence}, {"OAW01": 120.0}, condition)

    assert summary.n_stage_failures == 1
    assert summary.stage_failures_by_stage == {"window": 1}
    assert summary.stage_failure_examples[0].clip_id == "clip-001"
    assert summary.stage_failure_examples[0].source_file == path.name


def test_native_resampling_fails_closed_above_source_nyquist(tmp_path: Path) -> None:
    path = tmp_path / "OAW01-Alphapose-top-front-1.csv"
    write_pose_csv(path, hz=10.0, duration_s=20.0, noise_sd=0.0)
    sequence = load_pose_csv(path)

    with pytest.raises(StageError) as excinfo:
        preprocess(
            sequence,
            PreprocessConfig(resample_to_target=False, band_high_hz=6.0),
        )

    assert excinfo.value.stage == "preprocess"
    assert "Nyquist" in excinfo.value.reason


def test_native_path_fills_missing_values_against_source_timestamps(tmp_path: Path) -> None:
    path = tmp_path / "OAW01-Alphapose-top-front-1.csv"
    write_pose_csv(path, irregular=True, noise_sd=0.0)
    raw = pd.read_csv(path)
    times = raw["time"].to_numpy(dtype=float)
    values = raw["LAnkle_y"].to_numpy(dtype=float).copy()
    missing_index = 37
    finite = np.isfinite(values)
    values[missing_index] = np.nan

    missing_frame = raw.copy()
    missing_frame["LAnkle_y"] = values
    missing_dir = tmp_path / "missing"
    missing_dir.mkdir()
    missing_path = missing_dir / path.name
    missing_frame.to_csv(missing_path, index=False)

    filled_frame = raw.copy()
    filled_frame.loc[missing_index, "LAnkle_y"] = float(
        np.interp(times[missing_index], times[finite], values[finite])
    )
    filled_dir = tmp_path / "filled"
    filled_dir.mkdir()
    filled_path = filled_dir / path.name
    filled_frame.to_csv(filled_path, index=False)

    config = PreprocessConfig(resample_to_target=False)
    missing_signal = preprocess(load_pose_csv(missing_path), config)
    filled_signal = preprocess(load_pose_csv(filled_path), config)

    assert missing_signal.gap_fill_strategy == "source_time_linear"
    np.testing.assert_allclose(
        missing_signal.left_ankle_y_px,
        filled_signal.left_ankle_y_px,
        atol=1e-10,
    )


def test_stress_config_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        StressConfig(window_fraction=1.0)
    with pytest.raises(ValueError):
        StressConfig(drop_fractions=(0.0,))
    with pytest.raises(ValueError):
        StressConfig(jitter_sd_px=(-1.0,))
    with pytest.raises(ValueError):
        StressConfig(channel_shifts_s=(0.0,))
    with pytest.raises(ValueError):
        StressConfig(missing_fractions=(0.0,))
    with pytest.raises(ValueError):
        StressCondition(
            condition_id="bad",
            family="channel_shift",
            description="bad",
            channel_shift_s=0.0,
        )


def test_evaluate_stress_pairs_clean_and_perturbed_conditions(tmp_path: Path) -> None:
    sequences, references = write_stress_corpus(tmp_path)
    conditions = (
        StressCondition("clean_full", "reference", "full clip, default rules"),
        StressCondition(
            "clean_center80",
            "reference",
            "central 80% window",
            control_id="clean_full",
            window=WindowSpec(fraction=0.8, shift_s=0.0),
        ),
        StressCondition(
            "window_shift_p0p5",
            "window",
            "central 80% window shifted +0.5 s",
            control_id="clean_center80",
            window=WindowSpec(fraction=0.8, shift_s=0.5),
        ),
        StressCondition(
            "channel_shift_p0p2",
            "channel_shift",
            "right ankle delayed by 0.2 s",
            control_id="clean_full",
            channel_shift_s=0.2,
        ),
        StressCondition(
            "filter_0p4_4",
            "filter",
            "0.4-4 Hz band-pass",
            control_id="clean_full",
            band_low_hz=0.4,
        ),
        StressCondition(
            "peak_sep0p4_prom0p4",
            "peak",
            "0.4 s separation and 0.4 SD prominence",
            control_id="clean_full",
            peak_min_separation_s=0.4,
            peak_prominence_sd=0.4,
        ),
        StressCondition(
            "resampling_30hz",
            "resampling",
            "30 Hz analysis grid",
            control_id="clean_full",
        ),
        StressCondition(
            "resampling_native",
            "resampling",
            "source timestamps",
            control_id="clean_full",
            resample_to_target=False,
        ),
        StressCondition(
            "drop_25",
            "dropped_frames",
            "drop 25% of source frames",
            control_id="clean_full",
            drop_fraction=0.25,
        ),
        StressCondition(
            "jitter_4",
            "jitter",
            "Gaussian ankle jitter sigma 4 px",
            control_id="clean_full",
            jitter_sd_px=4.0,
        ),
        StressCondition(
            "missing_40",
            "missing",
            "mask 40% of ankle samples",
            control_id="clean_full",
            missing_fraction=0.4,
        ),
    )
    config = StressConfig(seed=123)

    report = evaluate_stress(
        sequences,
        references,
        conditions=conditions,
        config=config,
    )

    assert isinstance(report, StressReport)
    assert report.config.seed == 123
    assert report.n_clips_total == 18
    assert report.n_unique_clips == 6
    assert report.n_participants == 3
    by_id = {condition.condition_id: condition for condition in report.conditions}

    clean = by_id["clean_full"]
    assert clean.control_id is None
    assert clean.vs_control is None
    assert clean.n_clips_accepted == 18
    assert clean.n_clips_rejected == 0
    assert clean.n_stage_failures == 0
    assert clean.n_stage_failure_clips == 0
    assert clean.stage_failures_by_stage == {}
    assert clean.stage_failure_examples == ()
    assert clean.n_common_mode_failures == 0
    assert clean.n_fusion_clips == 6
    assert clean.n_complete_case_clips == 6
    assert clean.n_complete_case_subjects == 3
    assert clean.context.coordinate_frames == {"image_px_y_down": 18}
    assert clean.context.calibration_statuses == {"pixels_only": 18}
    assert clean.context.n_clips == 18
    assert clean.context.gap_fill_strategies == {"grid_index_after_uniform_resampling": 18}
    assert clean.context.source_hz_median == pytest.approx(30.0)
    assert clean.context.analysis_rate_hz_median == pytest.approx(30.0)
    assert clean.context.dt_iqr_s_median is not None
    assert clean.context.gap_frac_median is not None
    assert clean.context.dropped_frame_frac_median is not None
    assert clean.context.n_source_frames_total > 0
    assert clean.n_events_total == clean.n_events_total_all_clips
    assert clean.n_events_total > 0
    assert clean.parameters.analysis_grid == "uniform_target_hz"
    assert clean.parameters.gap_fill_strategy == "grid_index_after_uniform_resampling"
    assert clean.parameters.filter_design_rate_hz_median == pytest.approx(30.0)
    assert clean.parameters.filter_irregular_spacing is False
    assert clean.parameters.peak_rule == "scipy_find_peaks_distance_frames"
    assert clean.complete_case_clip_keys
    assert clean.complete_case_participants == ("OAW01", "OAW02", "OAW03")
    assert clean.abstain_fraction_fusion_clips is not None
    assert len(clean.ranking) == 7
    assert "Oracle" not in clean.ranking
    p2 = next(row for row in clean.methods if row.method == "P2")
    assert math.isfinite(p2.mae_steps_min)
    assert p2.subject_errors
    assert p2.rank is not None

    center = by_id["clean_center80"]
    assert center.control_id == "clean_full"
    assert center.parameters.window_requested_shift_s == 0.0
    assert center.parameters.window_clamped_fraction == 0.0
    assert center.vs_control is not None
    assert center.vs_control.control_id == "clean_full"

    window = by_id["window_shift_p0p5"]
    assert window.control_id == "clean_center80"
    assert window.parameters.window is not None
    assert window.parameters.window.shift_s == 0.5
    assert window.parameters.window_requested_shift_s == 0.5
    assert window.parameters.window_applied_median_s == pytest.approx(0.5)
    assert window.vs_control is not None
    assert window.vs_control.control_id == "clean_center80"

    channel = by_id["channel_shift_p0p2"]
    assert channel.parameters.channel_shift_s == 0.2
    assert channel.parameters.channel_shift_confidence_rule is not None
    assert channel.step_time.left_right_offset_median_abs_s is not None
    assert channel.vs_control is not None
    assert channel.vs_control.method_changes
    assert channel.vs_control.control_top_methods
    assert channel.vs_control.condition_top_methods
    assert channel.vs_control.top_method_changed in (True, False)
    p2_change = next(row for row in channel.vs_control.method_changes if row.method == "P2")
    assert p2_change.mae_delta_unpaired_steps_min is not None
    assert p2_change.paired_subject_mae_control_steps_min is not None
    assert p2_change.paired_subject_mae_condition_steps_min is not None
    assert p2_change.paired_subject_mae_delta_steps_min is not None
    assert p2_change.subject_estimate_change_mae_steps_min is not None
    assert p2_change.n_subjects_common == 3
    assert p2_change.control_n_clips == 6
    assert p2_change.condition_n_clips == 6
    assert p2_change.paired_control_n_clips == 6
    assert p2_change.paired_condition_n_clips == 6

    filt = by_id["filter_0p4_4"]
    assert filt.parameters.preprocess.band_low_hz == 0.4
    assert filt.parameters.peak_min_separation_frames_at_target_hz == 15
    assert filt.vs_control is not None
    assert filt.vs_control.rank_spearman is not None
    assert filt.vs_control.max_abs_rank_delta is not None

    peak = by_id["peak_sep0p4_prom0p4"]
    assert peak.parameters.event.peak_min_separation_s == 0.4
    assert peak.parameters.event.peak_prominence_sd == 0.4
    assert peak.parameters.peak_min_separation_frames_at_target_hz == 12
    assert peak.n_events_total > 0
    assert peak.n_events_median_per_clip is not None
    assert peak.n_events_total_all_clips >= peak.n_events_total

    native = by_id["resampling_native"]
    assert native.parameters.preprocess.resample_to_target is False
    assert native.parameters.analysis_grid == "source_timestamps"
    assert native.parameters.gap_fill_strategy == "source_time_linear"
    assert native.parameters.filter_irregular_spacing is True
    assert native.parameters.peak_rule == "greedy_prominence_time_separated"
    assert native.signal_kind_counts["bandpass_zero_phase_native_timestamps"] > 0
    assert native.context.gap_fill_strategies == {"source_time_linear": 18}
    assert native.context.analysis_rate_hz_median == pytest.approx(30.0, abs=0.1)
    assert native.vs_control is not None
    p2_native = next(row for row in native.methods if row.method == "P2")
    assert math.isfinite(p2_native.mae_steps_min)

    drop = by_id["drop_25"]
    assert drop.parameters.drop_fraction == 0.25
    assert drop.parameters.drop_fraction_actual_median == pytest.approx(0.25, abs=0.01)
    actual_range = drop.parameters.drop_fraction_actual_range
    assert actual_range is not None
    assert actual_range[0] <= drop.parameters.drop_fraction_actual_median <= actual_range[1]
    assert drop.parameters.seed_rule
    assert drop.n_clips_total == 18
    assert drop.vs_control is not None

    jitter = by_id["jitter_4"]
    assert jitter.parameters.jitter_sd_px == 4.0
    assert jitter.vs_control is not None

    missing = by_id["missing_40"]
    assert missing.parameters.missing_fraction == 0.40
    assert missing.parameters.missing_fraction_actual_median == pytest.approx(0.40, abs=0.01)
    assert missing.parameters.missing_mask_rule is not None
    assert missing.vs_control is not None

    for condition in report.conditions:
        if condition.control_id is None:
            continue
        assert condition.vs_control is not None
        assert condition.vs_control.control_id == condition.control_id
        assert condition.vs_control.max_abs_rank_delta is not None
        assert condition.vs_control.top_method_changed in (True, False)


def test_stress_report_is_deterministic(tmp_path: Path) -> None:
    sequences, references = write_stress_corpus(tmp_path)
    conditions = (
        StressCondition("clean_full", "reference", "full clip"),
        StressCondition(
            "drop_25",
            "dropped_frames",
            "drop 25%",
            control_id="clean_full",
            drop_fraction=0.25,
        ),
        StressCondition(
            "jitter_4",
            "jitter",
            "jitter 4 px",
            control_id="clean_full",
            jitter_sd_px=4.0,
        ),
    )
    config = StressConfig(seed=99)

    first = evaluate_stress(sequences, references, conditions=conditions, config=config)
    second = evaluate_stress(sequences, references, conditions=conditions, config=config)

    assert asdict(first) == asdict(second)
    payload = json.dumps(asdict(first), allow_nan=False)
    assert payload.startswith("{")


def test_evaluate_stress_rejects_unknown_control(tmp_path: Path) -> None:
    sequences, references = write_stress_corpus(tmp_path)
    conditions = (
        StressCondition("clean_full", "reference", "full clip"),
        StressCondition(
            "jitter_4",
            "jitter",
            "jitter 4 px",
            control_id="missing",
            jitter_sd_px=4.0,
        ),
    )

    with pytest.raises(StageError) as excinfo:
        evaluate_stress(sequences, references, conditions=conditions)

    assert excinfo.value.stage == "stress"
    assert "missing" in excinfo.value.reason
