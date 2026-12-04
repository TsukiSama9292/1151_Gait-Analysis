from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from gait_analysis.errors import StageError
from gait_analysis.events import clip_key
from gait_analysis.fusion import (
    COMMON_MODE_MIN_ESS_FLAG,
    COMMON_MODE_RISK_FLAG,
    COMMON_MODE_SIGNAL_UNAVAILABLE_FLAG,
    SHARPNESS_UNAVAILABLE_FLAG,
    ClipFusion,
    CommonModeObservation,
    CommonModeSignals,
    CommonModeThresholds,
    FusionConfig,
    SignalThreshold,
    aggregate_common_mode,
    common_mode_worst_signals,
    effective_sample_size,
    evaluate_fusion,
    fit_common_mode_thresholds,
    fuse_clip,
    fuse_clip_from_signals,
    fusion_weights,
    pose_common_mode_observation,
    select_coverage,
    weighted_median,
)
from gait_analysis.pose import AnkleTrack, PoseSequence
from gait_analysis.reliability import (
    ReliabilityFeatures,
    ReliabilityPrediction,
    load_reliability_predictions,
)


def make_signals(
    *,
    sharpness: float | None = None,
    occlusion: float = 0.0,
    jitter: float = 0.0,
    bone: float = 0.0,
) -> CommonModeSignals:
    return CommonModeSignals(
        sharpness_laplacian_variance=sharpness,
        occlusion_fraction=occlusion,
        jitter_normalised_per_s2=jitter,
        bone_length_cv_mean=bone,
    )


def make_thresholds(*, sharpness: bool = False) -> CommonModeThresholds:
    low_bad = SignalThreshold(center=0.5, scale=1.0, threshold=-0.5, high_is_bad=False)
    high_bad = SignalThreshold(center=0.0, scale=1.0, threshold=0.5, high_is_bad=True)
    return CommonModeThresholds(
        sharpness=low_bad if sharpness else None,
        occlusion=high_bad,
        jitter=high_bad,
        bone_length_cv=high_bad,
        n_training_clips=4,
    )


def make_prediction(
    participant: str,
    key: str,
    model: str,
    *,
    cadence: float = 100.0,
    sigma: float = 1.0,
    flags: tuple[str, ...] = (),
) -> ReliabilityPrediction:
    reference = 100.0
    features = ReliabilityFeatures(
        clip_id=f"{key}-{model}.csv",
        clip_key=key,
        participant_id=participant,
        model=model,
        cadence_steps_min=cadence,
        cross_model_deviation_steps_min=1.0,
        ankle_confidence_mean=0.9,
        missing_rate=0.0,
        acf_peak=0.5,
        flags=flags,
    )
    return ReliabilityPrediction(
        clip_id=features.clip_id,
        clip_key=key,
        participant_id=participant,
        model=model,
        cadence_steps_min=cadence,
        reference_cadence_steps_min=reference,
        abs_error_steps_min=abs(cadence - reference),
        target_log_error=math.log(abs(cadence - reference) + 1.0),
        sigma_hat_steps_min=sigma,
        features=features,
        imputed_features=(),
        flags=flags,
    )


def make_observation(
    key: str,
    model: str,
    *,
    sharpness: float | None = None,
    occlusion: float = 0.0,
    jitter: float = 0.0,
    bone: float = 0.0,
) -> CommonModeObservation:
    return CommonModeObservation(
        clip_id=f"{key}-{model}.csv",
        clip_key=key,
        model=model,
        signals=make_signals(
            sharpness=sharpness,
            occlusion=occlusion,
            jitter=jitter,
            bone=bone,
        ),
    )


def make_fusion(
    key: str,
    participant: str,
    predicted_error: float,
    *,
    excluded: str | None = None,
) -> ClipFusion:
    flags: set[str] = set()
    if excluded == "ess":
        models = ("Alphapose",)
        weights = (1.0,)
        ess = 1.0
        flags.add(COMMON_MODE_MIN_ESS_FLAG)
        worst: tuple[str, ...] = ()
    else:
        models = ("Alphapose", "Detectron", "OpenPose")
        weights = (1.0 / 3.0,) * 3
        ess = 3.0
        if excluded == "common_mode":
            flags.add(COMMON_MODE_RISK_FLAG)
            worst = ("occlusion", "jitter")
        else:
            worst = ()
    flags.add(SHARPNESS_UNAVAILABLE_FLAG)
    count = len(models)
    return ClipFusion(
        clip_key=key,
        participant_id=participant,
        models=models,
        cadence_steps_min=(100.0,) * count,
        sigma_hat_steps_min=(1.0,) * count,
        weights=weights,
        fused_cadence_steps_min=100.0,
        predicted_error_steps_min=predicted_error,
        ess=ess,
        flags=tuple(sorted(flags)),
        common_mode=make_signals(),
        common_mode_worst_signals=worst,
        common_mode_available_signals=("occlusion", "jitter", "bone_length_cv"),
        common_mode_min_signals=2,
    )


def test_weighted_median_uses_cumulative_weight() -> None:
    assert weighted_median([1.0, 2.0, 100.0], [1.0, 1.0, 0.01]) == 2.0


def test_weighted_median_handles_a_dominant_first_value() -> None:
    assert weighted_median([1.0, 2.0, 3.0], [0.98, 0.01, 0.01]) == 1.0


def test_equal_weights_have_ess_three() -> None:
    assert effective_sample_size([1.0 / 3.0] * 3) == pytest.approx(3.0)


def test_dominant_weight_has_ess_close_to_one() -> None:
    assert effective_sample_size([0.999, 0.0005, 0.0005]) == pytest.approx(1.002002502, rel=1e-6)


def test_inverse_variance_weights_normalise_to_one() -> None:
    weights = fusion_weights([0.0, 1.0, 3.0], epsilon=1.0)

    assert weights.sum() == pytest.approx(1.0)
    assert weights[0] == pytest.approx(0.625)
    assert weights[1] == pytest.approx(0.3125)
    assert weights[2] == pytest.approx(0.0625)


def test_unequal_two_model_weights_fall_below_the_ess_threshold() -> None:
    clip = fuse_clip(
        [
            make_prediction("OAW01", "OAW01|top|front|1", "Alphapose", sigma=0.1),
            make_prediction("OAW01", "OAW01|top|front|1", "Detectron", sigma=10.0),
        ],
        [
            make_observation("OAW01|top|front|1", "Alphapose"),
            make_observation("OAW01|top|front|1", "Detectron"),
        ],
        make_thresholds(),
    )

    assert clip.ess < 2.0
    assert clip.ess_below_minimum is True
    assert clip.excluded_at_80_percent is True


def test_equal_two_model_weights_do_not_abstain() -> None:
    clip = fuse_clip(
        [
            make_prediction("OAW01", "OAW01|top|front|1", "Alphapose"),
            make_prediction("OAW01", "OAW01|top|front|1", "Detectron"),
        ],
        [
            make_observation("OAW01|top|front|1", "Alphapose"),
            make_observation("OAW01|top|front|1", "Detectron"),
        ],
        make_thresholds(),
    )

    assert clip.ess == pytest.approx(2.0)
    assert clip.ess_below_minimum is False


def test_predicted_error_is_the_weighted_sigma_mean() -> None:
    key = "OAW01|top|front|1"
    clip = fuse_clip(
        [
            make_prediction("OAW01", key, "Alphapose", sigma=1.0),
            make_prediction("OAW01", key, "Detectron", sigma=3.0),
        ],
        [
            make_observation(key, "Alphapose"),
            make_observation(key, "Detectron"),
        ],
        make_thresholds(),
    )

    assert clip.weights == pytest.approx((5.0 / 6.0, 1.0 / 6.0))
    assert clip.predicted_error_steps_min == pytest.approx(4.0 / 3.0)


def test_two_worst_common_mode_signals_flag_but_one_does_not() -> None:
    thresholds = make_thresholds(sharpness=True)

    one = common_mode_worst_signals(make_signals(sharpness=0.0), thresholds)
    two = common_mode_worst_signals(make_signals(sharpness=0.0, occlusion=1.0), thresholds)

    assert one == ("sharpness",)
    assert two == ("sharpness", "occlusion")


def test_fused_clip_flags_only_when_two_signals_are_worst() -> None:
    key = "OAW01|top|front|1"
    predictions = [
        make_prediction("OAW01", key, "Alphapose"),
        make_prediction("OAW01", key, "Detectron"),
        make_prediction("OAW01", key, "OpenPose"),
    ]
    one_signal = fuse_clip(
        predictions,
        [
            make_observation(key, "Alphapose", occlusion=1.0),
            make_observation(key, "Detectron", occlusion=1.0),
            make_observation(key, "OpenPose", occlusion=1.0),
        ],
        make_thresholds(),
    )
    two_signals = fuse_clip(
        predictions,
        [
            make_observation(key, "Alphapose", occlusion=1.0, jitter=2.0),
            make_observation(key, "Detectron", occlusion=1.0, jitter=2.0),
            make_observation(key, "OpenPose", occlusion=1.0, jitter=2.0),
        ],
        make_thresholds(),
    )

    assert one_signal.common_mode_risk is False
    assert two_signals.common_mode_risk is True
    assert SHARPNESS_UNAVAILABLE_FLAG in two_signals.flags


def test_fuse_clip_from_signals_matches_the_hand_calculated_weighted_median() -> None:
    key = "OAW01|top|front|1"
    predictions = [
        make_prediction("OAW01", key, "Alphapose", cadence=100.0, sigma=1.0),
        make_prediction("OAW01", key, "Detectron", cadence=104.0, sigma=2.0),
        make_prediction("OAW01", key, "OpenPose", cadence=110.0, sigma=4.0),
    ]
    signals = make_signals(occlusion=0.1, jitter=2.0, bone=0.05)
    config = FusionConfig()

    fused = fuse_clip_from_signals(predictions, signals, make_thresholds(), config)

    # Hand calculation with epsilon = 1:
    # raw weights 1/(1+1)=0.5, 1/(4+1)=0.2, 1/(16+1)=0.058823...
    # normalised weights 0.65886..., 0.26354..., 0.07759...
    # The first cadence already carries >50% of the weight, so the weighted
    # median is 100.0; ESS = 1 / sum(w^2); predicted error = sum(w * sigma).
    expected_weights = (0.6589147286821706, 0.26356589147286824, 0.07751937984496124)

    assert fused.models == ("Alphapose", "Detectron", "OpenPose")
    np.testing.assert_allclose(fused.weights, expected_weights, atol=1e-12)
    assert fused.ess == pytest.approx(1.9621506897771486)
    assert fused.fused_cadence_steps_min == pytest.approx(100.0)
    assert fused.predicted_error_steps_min == pytest.approx(1.496124031007752)
    assert fused.common_mode == signals
    assert fused.common_mode_risk is False


def test_fuse_clip_from_signals_rejects_predictions_from_different_clips() -> None:
    predictions = [
        make_prediction("OAW01", "OAW01|top|front|1", "Alphapose"),
        make_prediction("OAW01", "OAW01|top|front|2", "Detectron"),
    ]

    with pytest.raises(StageError) as excinfo:
        fuse_clip_from_signals(
            predictions,
            make_signals(),
            make_thresholds(),
            FusionConfig(),
        )

    assert excinfo.value.stage == "fusion"


def test_fuse_clip_from_signals_flags_two_worst_signals() -> None:
    key = "OAW01|top|front|1"
    predictions = [
        make_prediction("OAW01", key, "Alphapose"),
        make_prediction("OAW01", key, "Detectron"),
        make_prediction("OAW01", key, "OpenPose"),
    ]

    fused = fuse_clip_from_signals(
        predictions,
        make_signals(occlusion=0.9, jitter=0.9, bone=0.0),
        make_thresholds(),
        FusionConfig(),
    )

    assert fused.common_mode_worst_signals == ("occlusion", "jitter")
    assert fused.common_mode_risk is True
    assert "common_mode_risk" in fused.flags


def test_aggregate_common_mode_uses_the_model_median() -> None:
    key = "OAW01|top|front|1"

    aggregated = aggregate_common_mode(
        [
            make_observation(key, "Alphapose", occlusion=0.2, jitter=1.0, bone=0.1),
            make_observation(key, "Detectron", occlusion=0.8, jitter=3.0, bone=0.3),
            make_observation(key, "OpenPose", occlusion=0.4, jitter=2.0, bone=0.2),
        ]
    )

    assert aggregated.occlusion_fraction == pytest.approx(0.4)
    assert aggregated.jitter_normalised_per_s2 == pytest.approx(2.0)
    assert aggregated.bone_length_cv_mean == pytest.approx(0.2)


def test_aggregate_common_mode_rejects_mixed_sharpness() -> None:
    key = "OAW01|top|front|1"

    with pytest.raises(StageError):
        aggregate_common_mode(
            [
                make_observation(key, "Alphapose", sharpness=12.0),
                make_observation(key, "Detectron", sharpness=None),
            ]
        )


def test_pose_signals_count_low_confidence_frames() -> None:
    n = 60
    values: dict[str, np.ndarray] = {}
    joint_y = {
        "LHip": 100.0,
        "RHip": 100.0,
        "LKnee": 150.0,
        "RKnee": 150.0,
        "LAnkle": 200.0,
        "RAnkle": 200.0,
    }
    for joint, y_value in joint_y.items():
        values[f"{joint}_x"] = np.full(n, 100.0)
        values[f"{joint}_y"] = np.full(n, y_value)
        values[f"{joint}_conf"] = np.full(n, 0.9)
    values["LHip_conf"][10:20] = 0.1
    sequence = PoseSequence(
        source_path=Path("OAW01-Alphapose-top-front-1.csv"),
        participant_id="OAW01",
        model="Alphapose",
        camera_position="top",
        walking_direction="front",
        trial_index=1,
        time_s=np.arange(n, dtype=float) / 30.0,
        left=AnkleTrack(
            x_px=values["LAnkle_x"],
            y_px=values["LAnkle_y"],
            confidence=values["LAnkle_conf"],
        ),
        right=AnkleTrack(
            x_px=values["RAnkle_x"],
            y_px=values["RAnkle_y"],
            confidence=values["RAnkle_conf"],
        ),
        values=values,
        missing_frac={},
    )

    observation = pose_common_mode_observation(sequence)

    assert observation.clip_key == clip_key("OAW01", "top", "front", 1)
    assert observation.signals.occlusion_fraction == pytest.approx(10.0 / n)
    assert observation.signals.sharpness_laplacian_variance is None
    assert observation.signals.jitter_normalised_per_s2 == pytest.approx(0.0)
    assert observation.signals.bone_length_cv_mean == pytest.approx(0.0)


def test_thresholds_are_fitted_without_sharpness_when_video_is_absent() -> None:
    rows = [
        make_signals(occlusion=value / 10.0, jitter=value, bone=value / 100.0)
        for value in range(1, 6)
    ]

    thresholds = fit_common_mode_thresholds(rows)

    assert thresholds.sharpness is None
    assert thresholds.available_signals == ("occlusion", "jitter", "bone_length_cv")
    assert thresholds.n_training_clips == 5


def test_ten_clips_retain_eight_and_share_one_set() -> None:
    clips = [
        make_fusion(
            f"OAW0{1 + index // 5}|top|front|{index % 5 + 1}",
            f"OAW0{1 + index // 5}",
            float(index),
        )
        for index in range(10)
    ]

    selection = select_coverage(clips, FusionConfig())

    assert selection.target_retained == 8
    assert len(selection.retained_clip_keys) == 8
    assert selection.actual_coverage == pytest.approx(0.8)
    assert selection.n_eligible == 10
    assert selection.retained_clip_keys[0] == "OAW01|top|front|1"
    assert selection.retained_clip_keys[-1] == "OAW02|top|front|3"


def test_subject_below_half_retention_is_excluded_and_marks_the_set_unstable() -> None:
    clips = [
        make_fusion("OAW01|top|front|1", "OAW01", 100.0),
        make_fusion("OAW01|top|front|2", "OAW01", 101.0),
        make_fusion("OAW02|top|front|1", "OAW02", 0.0),
        make_fusion("OAW02|top|front|2", "OAW02", 1.0),
        make_fusion("OAW02|top|front|3", "OAW02", 2.0),
        make_fusion("OAW02|top|front|4", "OAW02", 3.0),
        make_fusion("OAW03|top|front|1", "OAW03", 4.0),
        make_fusion("OAW03|top|front|2", "OAW03", 5.0),
        make_fusion("OAW03|top|front|3", "OAW03", 6.0),
        make_fusion("OAW03|top|front|4", "OAW03", 7.0),
    ]

    selection = select_coverage(clips, FusionConfig())

    assert len(selection.retained_clip_keys) == 8
    assert selection.coverage_shortfall is False
    assert selection.excluded_subjects == ("OAW01",)
    assert selection.subject_exclusion_fraction == pytest.approx(1.0 / 3.0)
    assert selection.unstable is True
    assert selection.primary_presentation == "coverage_error_curve"


def test_gate_exclusions_reduce_the_retained_set_below_the_target() -> None:
    clips = [
        make_fusion(f"OAW01|top|front|{index + 1}", "OAW01", float(index)) for index in range(10)
    ]
    clips[0] = make_fusion("OAW01|top|front|1", "OAW01", 0.0, excluded="ess")
    clips[1] = make_fusion("OAW01|top|front|2", "OAW01", 1.0, excluded="common_mode")

    selection = select_coverage(clips, FusionConfig())

    assert selection.n_eligible == 8
    assert selection.target_retained == 8
    assert len(selection.retained_clip_keys) == 8
    assert "OAW01|top|front|1" in selection.ess_excluded_clip_keys
    assert "OAW01|top|front|2" in selection.common_mode_excluded_clip_keys


def test_fusion_thresholds_never_use_the_test_subject() -> None:
    keys = {
        "OAW01": ["OAW01|top|front|1", "OAW01|top|front|2"],
        "OAW02": ["OAW02|top|front|1", "OAW02|top|front|2"],
    }
    predictions = [
        make_prediction(participant, key, model)
        for participant, participant_keys in keys.items()
        for key in participant_keys
        for model in ("Alphapose", "Detectron")
    ]
    observations = []
    for index, participant_keys in enumerate(keys.values()):
        for key_index, key in enumerate(participant_keys):
            value = 1.0 + index * 2.0 + key_index
            for model in ("Alphapose", "Detectron"):
                observations.append(
                    make_observation(
                        key,
                        model,
                        occlusion=0.1 * value,
                        jitter=value,
                        bone=value / 100.0,
                    )
                )

    result = evaluate_fusion(
        predictions,
        observations,
        FusionConfig(min_training_clips_for_thresholds=2),
    )

    by_participant = {row.participant_id: row.thresholds for row in result.thresholds}
    assert by_participant["OAW01"].n_training_clips == 2
    assert by_participant["OAW02"].n_training_clips == 2
    assert by_participant["OAW01"].occlusion is not None
    assert by_participant["OAW02"].occlusion is not None
    assert by_participant["OAW01"].occlusion.center == pytest.approx(0.35)
    assert by_participant["OAW02"].occlusion.center == pytest.approx(0.15)
    assert result.n_clips == 4
    assert result.n_participants == 2


def make_pose_sequence(
    time_s: np.ndarray,
    acceleration_px_s2: float,
    *,
    leg_scale_px: float = 100.0,
) -> PoseSequence:
    """Pose sequence whose hips and ankles follow ``0.5 * a * t**2``."""

    n = int(time_s.size)
    displacement = 0.5 * acceleration_px_s2 * np.square(time_s)
    values: dict[str, np.ndarray] = {}
    joint_y = {
        "LHip": 0.0,
        "RHip": 0.0,
        "LKnee": 50.0,
        "RKnee": 50.0,
        "LAnkle": leg_scale_px,
        "RAnkle": leg_scale_px,
    }
    for joint, y_offset in joint_y.items():
        values[f"{joint}_x"] = displacement.copy()
        values[f"{joint}_y"] = displacement + y_offset
        values[f"{joint}_conf"] = np.full(n, 0.9)
    return PoseSequence(
        source_path=Path("OAW01-Alphapose-top-front-1.csv"),
        participant_id="OAW01",
        model="Alphapose",
        camera_position="top",
        walking_direction="front",
        trial_index=1,
        time_s=np.asarray(time_s, dtype=float),
        left=AnkleTrack(
            x_px=values["LAnkle_x"],
            y_px=values["LAnkle_y"],
            confidence=values["LAnkle_conf"],
        ),
        right=AnkleTrack(
            x_px=values["RAnkle_x"],
            y_px=values["RAnkle_y"],
            confidence=values["RAnkle_conf"],
        ),
        values=values,
        missing_frac={},
    )


def test_jitter_is_dt_normalised_and_reported_per_second_squared() -> None:
    acceleration_px_s2 = 300.0
    slow = make_pose_sequence(np.arange(0.0, 2.0, 1.0 / 30.0), acceleration_px_s2)
    fast = make_pose_sequence(np.arange(0.0, 2.0, 1.0 / 60.0), acceleration_px_s2)

    slow_observation = pose_common_mode_observation(slow)
    fast_observation = pose_common_mode_observation(fast)

    assert slow_observation.signals.jitter_normalised_per_s2 == pytest.approx(3.0)
    assert fast_observation.signals.jitter_normalised_per_s2 == pytest.approx(3.0)


def test_jitter_uses_the_non_uniform_second_derivative() -> None:
    acceleration_px_s2 = 300.0
    time_s = np.array([0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.45, 1.6])
    sequence = make_pose_sequence(time_s, acceleration_px_s2)

    observation = pose_common_mode_observation(sequence)

    assert observation.signals.jitter_normalised_per_s2 == pytest.approx(3.0)


def test_constant_training_signal_is_unavailable_instead_of_flagging_every_clip() -> None:
    rows = [
        make_signals(occlusion=0.0, jitter=float(value), bone=value / 100.0)
        for value in range(1, 6)
    ]

    thresholds = fit_common_mode_thresholds(rows)

    assert thresholds.occlusion is None
    assert thresholds.pose_signal_unavailable is True
    assert thresholds.available_signals == ("jitter", "bone_length_cv")
    assert "occlusion" not in common_mode_worst_signals(make_signals(occlusion=1.0), thresholds)


def test_fused_clip_records_an_unavailable_common_mode_signal() -> None:
    key = "OAW01|top|front|1"
    thresholds = fit_common_mode_thresholds(
        [
            make_signals(occlusion=0.0, jitter=float(value), bone=value / 100.0)
            for value in range(1, 6)
        ]
    )

    clip = fuse_clip(
        [
            make_prediction("OAW01", key, "Alphapose"),
            make_prediction("OAW01", key, "Detectron"),
        ],
        [
            make_observation(key, "Alphapose"),
            make_observation(key, "Detectron"),
        ],
        thresholds,
    )

    assert clip.common_mode_available_signals == ("jitter", "bone_length_cv")
    assert COMMON_MODE_SIGNAL_UNAVAILABLE_FLAG in clip.flags
    assert clip.common_mode_risk is False


def test_four_signal_common_mode_flags_two_worst_with_sharpness_present() -> None:
    key = "OAW01|top|front|1"
    thresholds = make_thresholds(sharpness=True)
    predictions = [
        make_prediction("OAW01", key, model) for model in ("Alphapose", "Detectron", "OpenPose")
    ]

    clip = fuse_clip(
        predictions,
        [
            make_observation(key, model, sharpness=0.0, occlusion=1.0)
            for model in ("Alphapose", "Detectron", "OpenPose")
        ],
        thresholds,
    )

    assert clip.common_mode_available_signals == (
        "sharpness",
        "occlusion",
        "jitter",
        "bone_length_cv",
    )
    assert clip.common_mode_worst_signals == ("sharpness", "occlusion")
    assert clip.common_mode_risk is True
    assert SHARPNESS_UNAVAILABLE_FLAG not in clip.flags


def test_mixed_sharpness_in_a_training_fold_is_rejected() -> None:
    rows = [
        make_signals(sharpness=value, jitter=float(value), bone=value / 100.0)
        if value > 1
        else make_signals(sharpness=None, jitter=float(value), bone=value / 100.0)
        for value in range(1, 6)
    ]

    with pytest.raises(StageError):
        fit_common_mode_thresholds(rows)


def test_three_ineligible_clips_make_the_coverage_shortfall_explicit() -> None:
    clips = [
        make_fusion("OAW01|top|front|1", "OAW01", 0.0, excluded="ess"),
        make_fusion("OAW01|top|front|2", "OAW01", 1.0),
        make_fusion("OAW01|top|front|3", "OAW01", 2.0),
        make_fusion("OAW02|top|front|1", "OAW02", 3.0, excluded="common_mode"),
        make_fusion("OAW02|top|front|2", "OAW02", 4.0),
        make_fusion("OAW02|top|front|3", "OAW02", 5.0),
        make_fusion("OAW03|top|front|1", "OAW03", 6.0, excluded="ess"),
        make_fusion("OAW03|top|front|2", "OAW03", 7.0),
        make_fusion("OAW03|top|front|3", "OAW03", 8.0),
        make_fusion("OAW03|top|front|4", "OAW03", 9.0),
    ]

    selection = select_coverage(clips, FusionConfig())

    assert selection.target_retained == 8
    assert selection.n_eligible == 7
    assert len(selection.retained_clip_keys) == 7
    assert selection.actual_coverage == pytest.approx(0.7)
    assert selection.coverage_shortfall is True
    assert len(selection.primary_clip_keys) == 7
    assert selection.primary_coverage == pytest.approx(0.7)
    assert selection.excluded_subjects == ()
    assert selection.unstable is True
    assert selection.primary_presentation == "coverage_error_curve"


def test_primary_set_removes_clips_from_excluded_subjects() -> None:
    clips = [
        make_fusion("OAW01|top|front|1", "OAW01", 0.0),
        make_fusion("OAW01|top|front|2", "OAW01", 100.0),
        make_fusion("OAW01|top|front|3", "OAW01", 101.0),
        make_fusion("OAW01|top|front|4", "OAW01", 102.0),
        make_fusion("OAW02|top|front|1", "OAW02", 1.0),
        make_fusion("OAW02|top|front|2", "OAW02", 2.0),
        make_fusion("OAW02|top|front|3", "OAW02", 3.0),
        make_fusion("OAW02|top|front|4", "OAW02", 4.0),
        make_fusion("OAW03|top|front|1", "OAW03", 5.0),
        make_fusion("OAW03|top|front|2", "OAW03", 6.0),
        make_fusion("OAW03|top|front|3", "OAW03", 7.0),
        make_fusion("OAW03|top|front|4", "OAW03", 8.0),
    ]

    selection = select_coverage(clips, FusionConfig())

    assert selection.coverage_shortfall is False
    assert len(selection.retained_clip_keys) == 9
    assert selection.excluded_subjects == ("OAW01",)
    assert "OAW01|top|front|1" in selection.retained_clip_keys
    assert "OAW01|top|front|1" not in selection.primary_clip_keys
    assert len(selection.primary_clip_keys) == 8
    assert selection.primary_coverage == pytest.approx(8.0 / 12.0)


def test_fold_with_constant_sharpness_marks_only_its_clips_unavailable() -> None:
    participant_keys = {
        "OAW01": ["OAW01|top|front|1", "OAW01|top|front|2"],
        "OAW02": ["OAW02|top|front|1", "OAW02|top|front|2"],
        "OAW03": ["OAW03|top|front|1", "OAW03|top|front|2"],
    }
    sharpness = {
        "OAW01": (10.0, 10.0),
        "OAW02": (10.0, 10.0),
        "OAW03": (10.0, 20.0),
    }
    predictions: list[ReliabilityPrediction] = []
    observations: list[CommonModeObservation] = []
    clip_index = 0
    for participant, keys in participant_keys.items():
        for key_index, key in enumerate(keys):
            clip_index += 1
            for model in ("Alphapose", "Detectron"):
                predictions.append(make_prediction(participant, key, model))
                observations.append(
                    make_observation(
                        key,
                        model,
                        sharpness=sharpness[participant][key_index],
                        occlusion=0.05 * clip_index,
                        jitter=float(clip_index),
                        bone=clip_index / 100.0,
                    )
                )

    result = evaluate_fusion(predictions, observations, FusionConfig())

    thresholds = {row.participant_id: row.thresholds for row in result.thresholds}
    assert thresholds["OAW01"].sharpness is not None
    assert thresholds["OAW02"].sharpness is not None
    assert thresholds["OAW03"].sharpness is None
    by_key = {clip.clip_key: clip for clip in result.clips}
    for key in participant_keys["OAW03"]:
        assert SHARPNESS_UNAVAILABLE_FLAG in by_key[key].flags
        assert "sharpness" not in by_key[key].common_mode_available_signals
    for participant in ("OAW01", "OAW02"):
        for key in participant_keys[participant]:
            assert SHARPNESS_UNAVAILABLE_FLAG not in by_key[key].flags
            assert "sharpness" in by_key[key].common_mode_available_signals


def test_load_reliability_predictions_round_trip() -> None:
    prediction = make_prediction(
        "OAW01",
        "OAW01|top|front|1",
        "Alphapose",
        flags=("confidence_unavailable",),
    )

    loaded = load_reliability_predictions({"predictions": [asdict(prediction)]})

    assert loaded == (prediction,)
