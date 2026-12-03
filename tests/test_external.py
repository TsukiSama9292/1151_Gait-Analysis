from __future__ import annotations

import math
from dataclasses import asdict, replace

import pytest
from external_fixtures import (
    ACF_FALLBACK_ADAPTER,
    ALL_WRONG_ADAPTER,
    MEDIAN_ADAPTER,
    MIXED_MODEL_ADAPTER,
    MODELS,
    PARTICIPANTS,
    PRIMARY_VS_RETAINED_ADAPTER,
    SINGLE_MODEL_ADAPTER,
    SOURCE_VIDEO_ADAPTER,
    SOURCE_VIDEO_RUNNER_ADAPTER,
    SYNTHETIC_ADAPTER,
    UNIFORM_COMMON_MODE_ADAPTER,
)

from gait_analysis.errors import StageError
from gait_analysis.external import (
    ACF_FALLBACK_FLAG,
    ExternalDataset,
    ExternalJointTrack,
    ExternalTransportConfig,
    TransportEvaluator,
    external_dataset_from_payload,
    validate_external_dataset,
)


def _minimal_payload() -> dict:
    return {
        "dataset_id": "SYNTHETIC",
        "reference_system": "reference",
        "clips": [
            {
                "clip_id": "P01-easy.mp4",
                "clip_key": "P01|easy|1",
                "participant_id": "P01",
                "reference_cadence_steps_min": 100.0,
                "fps": 30.0,
                "view": "sagittal",
                "models": [
                    {
                        "model": "A",
                        "cadence_steps_min": 101.0,
                        "timestamps_s": [0.0, 1.0 / 30.0, 2.0 / 30.0],
                        "joints": {
                            joint: {
                                "x_px": [0.0, 0.0, 0.0],
                                "y_px": [0.0, 0.0, 0.0],
                                "confidence": [0.9, 0.9, 0.9],
                            }
                            for joint in ("LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle")
                        },
                    },
                    {
                        "model": "B",
                        "cadence_steps_min": 101.0,
                        "timestamps_s": [0.0, 1.0 / 30.0, 2.0 / 30.0],
                        "joints": {
                            joint: {
                                "x_px": [0.0, 0.0, 0.0],
                                "y_px": [0.0, 0.0, 0.0],
                                "confidence": [0.9, 0.9, 0.9],
                            }
                            for joint in ("LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle")
                        },
                    },
                ],
            }
        ],
    }


def test_external_payload_round_trips_a_minimal_dataset() -> None:
    dataset = external_dataset_from_payload(_minimal_payload())

    assert dataset.dataset_id == "SYNTHETIC"
    assert len(dataset.clips) == 1
    assert dataset.clips[0].models[0].model == "A"


@pytest.mark.parametrize(
    ("path", "field"),
    [
        (("participant_id",), "participant_id"),
        (("reference_cadence_steps_min",), "reference_cadence_steps_min"),
        (("fps",), "fps"),
        (("view",), "view"),
        (("models",), "models"),
    ],
)
def test_external_payload_reports_missing_clip_fields(path: tuple[str, ...], field: str) -> None:
    payload = _minimal_payload()
    clip = payload["clips"][0]
    if path == ("models",):
        clip["models"] = []
        clip["source_video"] = None
    else:
        del clip[path[0]]

    with pytest.raises(StageError) as excinfo:
        external_dataset_from_payload(payload)

    assert excinfo.value.stage == "transport"
    assert field in excinfo.value.reason


def test_external_payload_reports_missing_model_fields() -> None:
    payload = _minimal_payload()
    del payload["clips"][0]["models"][0]["timestamps_s"]

    with pytest.raises(StageError) as excinfo:
        external_dataset_from_payload(payload)

    assert "timestamps_s" in excinfo.value.reason


def test_external_payload_reports_missing_joint_fields() -> None:
    payload = _minimal_payload()
    del payload["clips"][0]["models"][0]["joints"]["LAnkle"]["confidence"]

    with pytest.raises(StageError) as excinfo:
        external_dataset_from_payload(payload)

    assert "confidence" in excinfo.value.reason


def test_external_payload_rejects_non_increasing_timestamps() -> None:
    payload = _minimal_payload()
    payload["clips"][0]["models"][0]["timestamps_s"] = [0.0, 0.0, 1.0 / 30.0]

    with pytest.raises(StageError) as excinfo:
        external_dataset_from_payload(payload)

    assert "timestamps" in excinfo.value.reason


def test_external_payload_rejects_mismatched_keypoint_lengths() -> None:
    payload = _minimal_payload()
    payload["clips"][0]["models"][0]["joints"]["LAnkle"]["x_px"] = [0.0, 0.0]

    with pytest.raises(StageError) as excinfo:
        external_dataset_from_payload(payload)

    assert "length" in excinfo.value.reason


def test_external_payload_rejects_a_clip_without_models_or_source_video() -> None:
    payload = _minimal_payload()
    payload["clips"][0]["models"] = []

    with pytest.raises(StageError) as excinfo:
        external_dataset_from_payload(payload)

    assert "source_video" in excinfo.value.reason


def test_external_payload_rejects_an_unsupported_contract_version() -> None:
    payload = _minimal_payload()
    payload["contract_version"] = "2.0"

    with pytest.raises(StageError) as excinfo:
        external_dataset_from_payload(payload)

    assert "unsupported" in excinfo.value.reason


def test_external_payload_rejects_duplicate_model_names() -> None:
    payload = _minimal_payload()
    payload["clips"][0]["models"][1]["model"] = "A"

    with pytest.raises(StageError) as excinfo:
        external_dataset_from_payload(payload)

    assert "duplicate" in excinfo.value.reason


def test_external_payload_rejects_negative_confidence() -> None:
    payload = _minimal_payload()
    payload["clips"][0]["models"][0]["joints"]["LAnkle"]["confidence"][0] = -0.1

    with pytest.raises(StageError) as excinfo:
        external_dataset_from_payload(payload)

    assert "confidence" in excinfo.value.reason


def test_external_payload_rejects_null_required_text() -> None:
    payload = _minimal_payload()
    payload["dataset_id"] = None

    with pytest.raises(StageError) as excinfo:
        external_dataset_from_payload(payload)

    assert "non-empty string" in excinfo.value.reason


def test_validation_warns_about_a_short_clip() -> None:
    dataset = SYNTHETIC_ADAPTER.load()
    first = dataset.clips[0]
    short_models = tuple(
        replace(
            track,
            timestamps_s=track.timestamps_s[:2],
            joints={
                joint: replace(
                    joint_track,
                    x_px=joint_track.x_px[:2],
                    y_px=joint_track.y_px[:2],
                    confidence=joint_track.confidence[:2],
                )
                for joint, joint_track in track.joints.items()
            },
        )
        for track in first.models
    )
    clip = replace(first, models=short_models)

    result = validate_external_dataset(replace(dataset, clips=(clip, *dataset.clips[1:])))

    assert result.ok
    assert any(
        issue.code == "short_clip" and issue.clip_key == first.clip_key for issue in result.warnings
    )


def test_single_model_dataset_is_not_testable() -> None:
    report = TransportEvaluator().evaluate(SINGLE_MODEL_ADAPTER.load(), "run")

    assert report.status == "not_testable"
    assert report.reason == "insufficient_models"
    assert report.n_models == 1
    assert report.n_clips == 20
    assert report.n_participants == 10
    assert report.folds == ()
    assert report.clips == ()
    assert report.participants == ()
    assert report.accuracy is None
    assert report.coverage is None
    assert report.false_confidence is None
    assert report.calibration is None
    assert report.t1 is None
    assert report.t2 is None
    assert report.overall_status == "not_testable"


def test_source_video_without_a_runner_is_not_testable() -> None:
    report = TransportEvaluator().evaluate(SOURCE_VIDEO_ADAPTER.load(), "run")

    assert report.status == "not_testable"
    assert report.reason == "pose_extraction_unavailable"
    assert report.coverage is None
    assert report.t1 is None


def test_multi_model_fixture_runs_end_to_end_with_hand_calculated_values() -> None:
    report = TransportEvaluator().evaluate(SYNTHETIC_ADAPTER.load(), "run")

    assert report.status == "tested"
    assert report.reason is None
    assert report.models == MODELS
    assert report.n_models == 3
    assert report.n_clips == 20
    assert report.n_participants == 10
    assert len(report.folds) == 10
    assert len(report.clips) == 20
    assert all(row.view == "sagittal" for row in report.clips)

    by_key = {row.clip_key: row for row in report.clips}
    for participant_index, participant_id in enumerate(PARTICIPANTS):
        reference = 100.0 + participant_index
        easy = by_key[f"{participant_id}|easy|1"]
        hard = by_key[f"{participant_id}|hard|2"]
        assert easy.fused_cadence_steps_min == pytest.approx(reference + 1.0)
        assert easy.abs_error_steps_min == pytest.approx(1.0)
        assert hard.fused_cadence_steps_min == pytest.approx(reference + 2.0)
        assert hard.abs_error_steps_min == pytest.approx(2.0)
        assert sum(easy.weights) == pytest.approx(1.0)
        assert sum(hard.weights) == pytest.approx(1.0)
        assert len(easy.sigma_hat_steps_min) == 3
        assert len(easy.weights) == 3

    for fold in report.folds:
        assert fold.common_mode_thresholds.n_training_clips == 18
        assert fold.common_mode_thresholds.available_signals

    participant = next(row for row in report.participants if row.participant_id == "P00")
    assert participant.n_clips == 2
    assert participant.estimated_cadence_steps_min == pytest.approx(101.5)
    assert participant.reference_cadence_steps_min == pytest.approx(100.0)
    assert participant.mae_steps_min == pytest.approx(1.5)
    assert participant.bias_steps_min == pytest.approx(1.5)

    assert report.t1 is not None
    assert report.t1.spearman_rho == pytest.approx(1.0)
    assert report.t1.ci_low == pytest.approx(1.0)
    assert report.t1.ci_high == pytest.approx(1.0)
    assert report.t1.status == "supported"
    assert report.t1.n_clips == 20
    assert report.t1.n_participants == 10

    assert report.t2 is not None
    assert report.t2.status == "reached"
    assert report.t2.target_retained == 16
    assert report.t2.n_retained == 16
    assert report.t2.n_primary_participants == 10
    assert report.t2.actual_coverage == pytest.approx(0.8)

    assert report.accuracy is not None
    assert report.accuracy.participant_mae_steps_min == pytest.approx(1.5)
    assert report.accuracy.participant_mae_ci_low_steps_min == pytest.approx(1.5)
    assert report.accuracy.participant_mae_ci_high_steps_min == pytest.approx(1.5)
    assert report.accuracy.worst_participant_mae_steps_min == pytest.approx(1.5)
    assert report.accuracy.clip_mae_steps_min == pytest.approx(1.5)
    assert report.accuracy.bias_steps_min == pytest.approx(1.5)
    assert report.accuracy.pearson_r == pytest.approx(1.0)
    assert report.accuracy.retained_n_clips == 16
    assert report.accuracy.retained_clip_mae_steps_min == pytest.approx(1.375)
    assert report.accuracy.primary_participant_mae_steps_min == pytest.approx(1.3)
    assert report.accuracy.primary_clip_mae_steps_min == pytest.approx(1.375)
    assert report.accuracy.primary_n_clips == 16
    assert report.accuracy.primary_n_participants == 10

    model_accuracy = {row.model: row for row in report.accuracy.per_model}
    assert model_accuracy["A"].mae_steps_min == pytest.approx(1.0)
    assert model_accuracy["B"].mae_steps_min == pytest.approx(1.5)
    assert model_accuracy["C"].mae_steps_min == pytest.approx(2.5)

    assert report.calibration is not None
    assert report.calibration.n_predictions == 60
    assert report.calibration.n_participants == 10
    assert report.calibration.overall_spearman is not None
    assert report.calibration.overall_spearman > 0.0

    assert report.false_confidence is not None
    assert report.false_confidence.denominator_clips == 0
    assert report.false_confidence.rate is None

    assert report.overall_status == "test_supported"


def test_clip_rows_keep_sigma_and_weights_aligned_with_model_names() -> None:
    dataset = SYNTHETIC_ADAPTER.load()
    reordered = replace(
        dataset,
        clips=tuple(replace(clip, models=tuple(reversed(clip.models))) for clip in dataset.clips),
    )

    baseline = TransportEvaluator().evaluate(dataset, "run")
    shuffled = TransportEvaluator().evaluate(reordered, "run")

    baseline_by_key = {row.clip_key: row for row in baseline.clips}
    for row in shuffled.clips:
        expected = baseline_by_key[row.clip_key]
        assert row.models == expected.models
        for index, model in enumerate(row.models):
            expected_index = expected.models.index(model)
            assert row.model_cadences_steps_min[index] == pytest.approx(
                expected.model_cadences_steps_min[expected_index]
            )
            assert row.sigma_hat_steps_min[index] == pytest.approx(
                expected.sigma_hat_steps_min[expected_index]
            )
            assert row.weights[index] == pytest.approx(expected.weights[expected_index])


def test_insufficient_participants_fails_closed() -> None:
    dataset = SYNTHETIC_ADAPTER.load()
    only_p00 = tuple(clip for clip in dataset.clips if clip.participant_id == "P00")

    report = TransportEvaluator().evaluate(replace(dataset, clips=only_p00), "run")

    assert report.status == "not_testable"
    assert report.reason == "insufficient_participants"
    assert report.accuracy is None
    assert report.coverage is None
    assert report.t1 is None
    assert report.t2 is None


def test_insufficient_training_clips_fails_closed() -> None:
    dataset = SYNTHETIC_ADAPTER.load()
    two_clips = (dataset.clips[0], dataset.clips[2])

    report = TransportEvaluator().evaluate(replace(dataset, clips=two_clips), "run")

    assert report.status == "not_testable"
    assert report.reason == "insufficient_training_clips"
    assert report.accuracy is None
    assert report.coverage is None
    assert report.t1 is None
    assert report.t2 is None


def test_common_mode_threshold_failure_fails_closed() -> None:
    report = TransportEvaluator().evaluate(UNIFORM_COMMON_MODE_ADAPTER.load(), "run")

    assert report.status == "not_testable"
    assert report.reason is not None
    assert report.reason.startswith("common_mode_signals_unavailable")
    assert report.accuracy is None
    assert report.coverage is None
    assert report.t1 is None
    assert report.t2 is None


def test_all_models_wrong_dataset_reports_false_confidence() -> None:
    report = TransportEvaluator().evaluate(ALL_WRONG_ADAPTER.load(), "run")

    assert report.status == "tested"
    assert report.false_confidence is not None
    assert report.false_confidence.denominator_clips == 20
    assert report.false_confidence.numerator_clips == 20
    assert report.false_confidence.rate == pytest.approx(1.0)
    assert report.t1 is not None
    assert report.t1.status == "not_estimable"


def test_external_evaluation_is_deterministic() -> None:
    dataset = SYNTHETIC_ADAPTER.load()
    config = ExternalTransportConfig(bootstrap_resamples=200)

    first = TransportEvaluator(config).evaluate(dataset, "run")
    second = TransportEvaluator(config).evaluate(dataset, "run")

    assert asdict(first) == asdict(second)


def test_external_dataset_rejects_duplicate_clip_keys() -> None:
    dataset = SYNTHETIC_ADAPTER.load()

    with pytest.raises(StageError) as excinfo:
        ExternalDataset(
            dataset_id=dataset.dataset_id,
            reference_system=dataset.reference_system,
            clips=(dataset.clips[0], dataset.clips[0]),
        )

    assert "duplicate" in excinfo.value.reason


def test_external_dataset_requires_finite_reference_cadence() -> None:
    dataset = SYNTHETIC_ADAPTER.load()
    first = dataset.clips[0]

    with pytest.raises(ValueError):
        type(first)(
            clip_id=first.clip_id,
            clip_key=first.clip_key,
            participant_id=first.participant_id,
            reference_cadence_steps_min=math.nan,
            fps=first.fps,
            view=first.view,
            models=first.models,
        )


def test_external_dataset_rejects_an_unknown_contract_version() -> None:
    dataset = SYNTHETIC_ADAPTER.load()

    with pytest.raises(StageError) as excinfo:
        replace(dataset, contract_version="2.0")

    assert "unsupported" in excinfo.value.reason


def test_joint_track_requires_two_finite_keypoints() -> None:
    with pytest.raises(ValueError, match="finite"):
        ExternalJointTrack(
            x_px=(0.0, math.nan, math.nan),
            y_px=(0.0, math.nan, math.nan),
            confidence=(0.9, 0.9, 0.9),
        )


def test_pose_track_rejects_an_out_of_range_acf_peak() -> None:
    track = SYNTHETIC_ADAPTER.load().clips[0].models[0]

    with pytest.raises(ValueError, match="acf_peak"):
        replace(track, acf_peak=1.5)


def test_external_clip_rejects_an_empty_source_video() -> None:
    clip = SOURCE_VIDEO_ADAPTER.load().clips[0]

    with pytest.raises(ValueError, match="source_video"):
        replace(clip, source_video="")


def test_validation_names_every_single_model_clip() -> None:
    result = validate_external_dataset(SINGLE_MODEL_ADAPTER.load())

    assert result.ok
    assert [issue.code for issue in result.warnings].count("insufficient_models") == 21
    assert any(
        issue.code == "insufficient_models" and issue.clip_key == "P00|easy|1"
        for issue in result.warnings
    )


def test_validation_accepts_source_video_when_a_runner_can_supply_models() -> None:
    result = validate_external_dataset(SOURCE_VIDEO_RUNNER_ADAPTER.load())

    assert result.ok
    assert result.warnings == ()


def test_validation_warns_when_camera_views_are_pooled() -> None:
    dataset = SYNTHETIC_ADAPTER.load()
    clips = list(dataset.clips)
    clips[0] = replace(clips[0], view="frontal")

    result = validate_external_dataset(replace(dataset, clips=tuple(clips)))

    assert result.ok
    assert [issue.code for issue in result.warnings] == ["mixed_views"]


def test_validation_warns_when_timestamps_do_not_match_fps() -> None:
    dataset = SYNTHETIC_ADAPTER.load()
    first = dataset.clips[0]
    track = replace(
        first.models[0],
        timestamps_s=tuple(index / 60.0 for index in range(len(first.models[0].timestamps_s))),
    )
    clip = replace(first, models=(track, *first.models[1:]))

    result = validate_external_dataset(replace(dataset, clips=(clip, *dataset.clips[1:])))

    assert result.ok
    assert any(
        issue.code == "timestamp_fps_mismatch" and issue.clip_key == first.clip_key
        for issue in result.warnings
    )


def test_source_video_runner_produces_a_testable_report() -> None:
    dataset = SOURCE_VIDEO_RUNNER_ADAPTER.load()

    report = TransportEvaluator().evaluate(dataset, "run")

    assert report.status == "tested"
    assert report.reason is None
    assert report.models == ("A", "B")
    assert report.n_models == 2
    assert report.n_clips == 10
    assert report.n_participants == 10
    assert report.accuracy is not None
    assert report.accuracy.participant_mae_steps_min == pytest.approx(1.0)
    assert sorted(dataset.pose_runner.calls) == sorted(clip.clip_key for clip in dataset.clips)


def test_malformed_source_video_runner_fails_closed() -> None:
    class MalformedRunner:
        def run(self, clip: object) -> tuple[str, ...]:
            return ("not a pose track",)

    dataset = replace(SOURCE_VIDEO_RUNNER_ADAPTER.load(), pose_runner=MalformedRunner())

    report = TransportEvaluator().evaluate(dataset, "run")

    assert report.status == "not_testable"
    assert report.reason == "pose_extraction_unavailable"
    assert report.n_excluded_incomplete == len(dataset.clips)
    assert report.accuracy is None


@pytest.mark.parametrize(
    "exception",
    [RuntimeError("decoder failed"), OSError("cannot read video"), StageError("ingest", "bad")],
)
def test_pose_runner_exceptions_fail_closed(exception: Exception) -> None:
    class FailingRunner:
        def run(self, clip: object) -> tuple[object, ...]:
            raise exception

    dataset = replace(SOURCE_VIDEO_RUNNER_ADAPTER.load(), pose_runner=FailingRunner())

    report = TransportEvaluator().evaluate(dataset, "run")

    assert report.status == "not_testable"
    assert report.reason == "pose_extraction_unavailable"
    assert report.n_excluded_incomplete == len(dataset.clips)
    assert report.accuracy is None


def test_mixed_model_dataset_fails_closed_instead_of_dropping_a_clip() -> None:
    dataset = MIXED_MODEL_ADAPTER.load()

    report = TransportEvaluator().evaluate(dataset, "run")

    assert report.status == "not_testable"
    assert report.reason == "insufficient_models"
    assert report.models == MODELS
    assert report.n_clips == 20
    assert report.n_excluded_incomplete == 1
    assert report.excluded_clip_keys == ("P01|hard|2",)
    assert report.folds == ()
    assert report.clips == ()
    assert report.participants == ()
    assert report.accuracy is None
    assert report.coverage is None
    assert report.false_confidence is None
    assert report.calibration is None
    assert report.t1 is None
    assert report.t2 is None
    assert report.overall_status == "not_testable"


def test_participant_cadence_uses_the_median_not_the_clip_mean() -> None:
    report = TransportEvaluator().evaluate(MEDIAN_ADAPTER.load(), "run")

    assert report.status == "tested"
    assert report.accuracy is not None
    participant = next(row for row in report.participants if row.participant_id == "P00")
    assert participant.n_clips == 3
    assert participant.estimated_cadence_steps_min == pytest.approx(101.5)
    assert participant.reference_cadence_steps_min == pytest.approx(100.0)
    assert participant.mae_steps_min == pytest.approx(1.5)
    assert participant.bias_steps_min == pytest.approx(1.5)
    assert report.accuracy.clip_mae_steps_min == pytest.approx(34.5 / 21)
    assert report.accuracy.participant_mae_steps_min == pytest.approx(1.5)
    assert report.accuracy.worst_participant_mae_steps_min == pytest.approx(1.5)


def test_primary_accuracy_uses_the_subject_filtered_set() -> None:
    report = TransportEvaluator().evaluate(PRIMARY_VS_RETAINED_ADAPTER.load(), "run")

    assert report.status == "tested"
    assert report.coverage is not None
    assert report.accuracy is not None
    assert len(report.coverage.retained_clip_keys) == 16
    assert len(report.coverage.primary_clip_keys) == 15
    assert report.coverage.excluded_subjects == ("P00",)
    assert report.accuracy.retained_n_clips == 16
    assert report.accuracy.primary_n_clips == 15
    assert report.accuracy.primary_n_participants == 9


def test_acf_fallback_uses_the_periodic_signal_and_min_reduction() -> None:
    report = TransportEvaluator().evaluate(ACF_FALLBACK_ADAPTER.load(), "run")

    assert report.status == "tested"
    by_key = {row.clip_key: row for row in report.clips}
    flat_right = by_key["P00|easy|1"]
    periodic = by_key["P01|easy|1"]
    assert all(value == pytest.approx(0.0) for value in flat_right.acf_peaks)
    assert all(value is not None and value > 0.5 for value in periodic.acf_peaks)
    assert all("acf_unavailable" not in row.flags for row in report.clips)
    assert all(row.acf_fallback_models for row in report.clips)
    assert all(ACF_FALLBACK_FLAG in row.flags for row in report.clips)


def test_acf_fallback_marks_a_too_short_clip_unavailable() -> None:
    dataset = ACF_FALLBACK_ADAPTER.load()
    first = dataset.clips[0]
    short_track = replace(
        first.models[0],
        timestamps_s=first.models[0].timestamps_s[:10],
        joints={
            joint: replace(
                track,
                x_px=track.x_px[:10],
                y_px=track.y_px[:10],
                confidence=track.confidence[:10],
            )
            for joint, track in first.models[0].joints.items()
        },
        acf_peak=None,
    )
    short_clip = replace(first, models=(short_track, *first.models[1:]))
    report = TransportEvaluator().evaluate(
        replace(dataset, clips=(short_clip, *dataset.clips[1:])),
        "run",
    )

    assert report.status == "tested"
    row = next(row for row in report.clips if row.clip_key == first.clip_key)
    assert row.acf_peaks[0] is None
    assert ACF_FALLBACK_FLAG in row.flags
    assert "acf_unavailable" in row.flags


def test_report_carries_adapter_provenance() -> None:
    report = TransportEvaluator().evaluate(SYNTHETIC_ADAPTER.load(), "run")

    assert report.adapter_name == "tests.external_fixtures:SyntheticAdapter"
    assert report.is_synthetic is True
    assert report.contract_version == "1.0"
