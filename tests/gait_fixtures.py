"""Shared synthetic clip fixtures for event and parity tests."""

from __future__ import annotations

from gait_analysis.events import ClipCadence, EventStatus, clip_key
from gait_analysis.preprocessing import SignalFeatures


def make_features() -> SignalFeatures:
    return SignalFeatures(
        n_source_frames=600,
        n_resampled_frames=600,
        duration_s=20.0,
        source_time_offset_s=0.0,
        dt_median_s=1.0 / 30.0,
        dt_iqr_s=0.0,
        source_hz_median=30.0,
        source_hz_effective=30.0,
        dropped_frame_frac=0.0,
        gap_frac=0.0,
        max_gap_s=1.0 / 30.0,
        filter_padlen_frames=15,
        left_nan_source_frac=0.0,
        right_nan_source_frac=0.0,
        left_edge_fill_grid_frac=0.0,
        right_edge_fill_grid_frac=0.0,
        left_invalid_source_frac=0.0,
        right_invalid_source_frac=0.0,
        left_low_conf_source_frac=0.0,
        right_low_conf_source_frac=0.0,
        left_conf_mean=0.9,
        right_conf_mean=0.9,
        left_conf_missing_source_frac=0.0,
        right_conf_missing_source_frac=0.0,
        left_confidence_available=True,
        right_confidence_available=True,
    )


def make_clip(
    model: str = "Alphapose",
    *,
    participant_id: str = "OAW03",
    camera_position: str = "top",
    walking_direction: str = "front",
    trial: int = 1,
    status: EventStatus = "ok",
    cadence: float | None = 110.0,
    detail: str | None = None,
) -> ClipCadence:
    return ClipCadence(
        clip_id=f"{participant_id}-{model}-{camera_position}-{walking_direction}-{trial}.csv",
        clip_key=clip_key(participant_id, camera_position, walking_direction, trial),
        participant_id=participant_id,
        model=model,
        camera_position=camera_position,
        walking_direction=walking_direction,
        trial_index=trial,
        status=status,
        detail=detail,
        n_events_left=8,
        n_events_right=8,
        n_events=16,
        n_stride_intervals=14,
        n_out_of_range_intervals_left=0,
        n_out_of_range_intervals_right=0,
        acf_left=0.5,
        acf_right=0.6,
        acf_peak=0.5,
        stride_s=120.0 / cadence if cadence else None,
        cadence_steps_min=cadence,
        target_hz=30.0,
        analysis_rate_hz=30.0,
        coordinate_frame="image_px_y_down",
        signal_kind="bandpass_zero_phase",
        time_origin="first_pose_sample",
        source_time_offset_s=0.0,
        calibration_status="pixels_only",
        stride_outside_periodicity_support=False,
        features=make_features(),
    )
