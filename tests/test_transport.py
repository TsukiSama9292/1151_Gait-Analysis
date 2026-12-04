from __future__ import annotations

import math
from dataclasses import asdict

import pytest

from gait_analysis.errors import StageError
from gait_analysis.evaluation import MODEL_ORDER
from gait_analysis.fusion import (
    COMMON_MODE_MIN_ESS_FLAG,
    COMMON_MODE_RISK_FLAG,
    SHARPNESS_UNAVAILABLE_FLAG,
    ClipFusion,
    CommonModeSignals,
    FusionConfig,
    select_coverage,
)
from gait_analysis.reliability import ReliabilityFeatures, ReliabilityPrediction
from gait_analysis.transport import (
    TransportClip,
    TransportClipResult,
    TransportConfig,
    TransportParticipantResult,
    build_transport_clips,
    build_transport_folds,
    classify_transport_spearman,
    evaluate_transport,
    subject_abs_error_steps_min,
    t1_check,
    t2_check,
    t3_check,
)


def make_signals(
    *,
    occlusion: float = 0.1,
    jitter: float = 1.0,
    bone: float = 0.05,
) -> CommonModeSignals:
    return CommonModeSignals(
        sharpness_laplacian_variance=None,
        occlusion_fraction=occlusion,
        jitter_normalised_per_s2=jitter,
        bone_length_cv_mean=bone,
    )


def make_clip(
    participant_id: str,
    camera_position: str,
    trial: int,
    *,
    walking_direction: str = "front",
    reference: float = 100.0,
    cadence_offset: float = 0.0,
    cross_model: float = 1.0,
    confidence: float = 0.9,
    missing_rate: float = 0.0,
    acf_peak: float = 0.5,
    occlusion: float = 0.1,
    jitter: float = 1.0,
    bone: float = 0.05,
) -> TransportClip:
    models = MODEL_ORDER
    features = tuple(
        ReliabilityFeatures(
            clip_id=(f"{participant_id}-{model}-{camera_position}-{walking_direction}-{trial}.csv"),
            clip_key=f"{participant_id}|{camera_position}|{walking_direction}|{trial}",
            participant_id=participant_id,
            model=model,
            cadence_steps_min=reference + cadence_offset + index,
            cross_model_deviation_steps_min=cross_model,
            ankle_confidence_mean=confidence,
            missing_rate=missing_rate,
            acf_peak=acf_peak,
            flags=(),
        )
        for index, model in enumerate(models)
    )
    return TransportClip(
        clip_key=f"{participant_id}|{camera_position}|{walking_direction}|{trial}",
        participant_id=participant_id,
        camera_position=camera_position,
        walking_direction=walking_direction,
        reference_cadence_steps_min=reference,
        features=features,
        common_mode=make_signals(
            occlusion=occlusion,
            jitter=jitter,
            bone=bone,
        ),
    )


def make_corpus(
    participants: tuple[str, ...] = ("P1", "P2", "P3", "P4"),
    clips_per_camera: int = 2,
) -> tuple[TransportClip, ...]:
    clips: list[TransportClip] = []
    for participant_index, participant_id in enumerate(participants):
        for camera in ("top", "bottom"):
            for trial in range(1, clips_per_camera + 1):
                clips.append(
                    make_clip(
                        participant_id,
                        camera,
                        trial,
                        reference=100.0 + participant_index,
                    )
                )
    return tuple(clips)


def test_build_transport_folds_is_participant_and_camera_disjoint() -> None:
    clips = make_corpus()
    by_key = {clip.clip_key: clip for clip in clips}

    folds = build_transport_folds(clips, TransportConfig())

    assert len(folds) == 8
    for fold in folds:
        held_out_keys = {
            key for key, clip in by_key.items() if clip.participant_id == fold.test_participant_id
        }
        assert held_out_keys.isdisjoint(fold.train_clip_keys)
        assert held_out_keys.isdisjoint(fold.same_camera_train_clip_keys)
        assert fold.test_participant_id not in fold.train_participant_ids
        assert fold.source_camera != fold.target_camera
        assert set(fold.train_clip_keys).isdisjoint(fold.test_clip_keys)
        assert all(
            by_key[key].camera_position == fold.source_camera for key in fold.train_clip_keys
        )
        assert all(by_key[key].camera_position == fold.target_camera for key in fold.test_clip_keys)
        assert all(
            by_key[key].participant_id == fold.test_participant_id for key in fold.test_clip_keys
        )
        assert all(
            by_key[key].participant_id != fold.test_participant_id for key in fold.train_clip_keys
        )
        assert fold.test_participant_id not in fold.same_camera_train_participant_ids
        assert set(fold.same_camera_train_clip_keys).isdisjoint(fold.test_clip_keys)
        assert all(
            by_key[key].camera_position == fold.target_camera
            for key in fold.same_camera_train_clip_keys
        )
        assert all(
            by_key[key].participant_id != fold.test_participant_id
            for key in fold.same_camera_train_clip_keys
        )


def test_transport_clip_fails_closed_on_a_single_model() -> None:
    base = make_clip("P1", "top", 1)

    with pytest.raises(StageError) as excinfo:
        TransportClip(
            clip_key=base.clip_key,
            participant_id=base.participant_id,
            camera_position=base.camera_position,
            walking_direction=base.walking_direction,
            reference_cadence_steps_min=base.reference_cadence_steps_min,
            features=base.features[:1],
            common_mode=base.common_mode,
        )

    assert excinfo.value.stage == "transport"


def test_transport_clip_rejects_mixed_participants() -> None:
    base = make_clip("P1", "top", 1)
    foreign = make_clip("P2", "top", 1).features[0]

    with pytest.raises(ValueError):
        TransportClip(
            clip_key=base.clip_key,
            participant_id=base.participant_id,
            camera_position=base.camera_position,
            walking_direction=base.walking_direction,
            reference_cadence_steps_min=base.reference_cadence_steps_min,
            features=(*base.features[:2], foreign),
            common_mode=base.common_mode,
        )


def test_transport_clip_rejects_non_finite_cadence() -> None:
    base = make_clip("P1", "top", 1)
    bad = base.features[0]

    with pytest.raises(ValueError):
        TransportClip(
            clip_key=base.clip_key,
            participant_id=base.participant_id,
            camera_position=base.camera_position,
            walking_direction=base.walking_direction,
            reference_cadence_steps_min=math.nan,
            features=(bad, *base.features[1:]),
            common_mode=base.common_mode,
        )


def make_result(
    participant_id: str,
    predicted_error: float,
    abs_error: float,
    index: int,
    *,
    arm: str = "cross_camera",
    flags: tuple[str, ...] = (),
    clip_key: str | None = None,
) -> TransportClipResult:
    return TransportClipResult(
        arm=arm,
        clip_key=clip_key or f"{participant_id}-{index}",
        participant_id=participant_id,
        source_camera="top",
        target_camera="bottom",
        camera_position="bottom",
        walking_direction="front",
        reference_cadence_steps_min=100.0,
        fused_cadence_steps_min=100.0 + abs_error,
        abs_error_steps_min=abs_error,
        predicted_error_steps_min=predicted_error,
        ess=3.0,
        flags=flags,
        common_mode_worst_signals=(),
        retained=None,
        abstention_reason=None,
    )


def make_fusion_row(
    key: str,
    participant_id: str,
    predicted_error: float,
    *,
    excluded: str | None = None,
) -> ClipFusion:
    flags = {SHARPNESS_UNAVAILABLE_FLAG}
    if excluded == "ess":
        models = ("Alphapose",)
        weights = (1.0,)
        ess = 1.0
        flags.add(COMMON_MODE_MIN_ESS_FLAG)
        worst: tuple[str, ...] = ()
    else:
        models = MODEL_ORDER
        weights = (1.0 / 3.0,) * 3
        ess = 3.0
        worst = ()
        if excluded == "common_mode":
            flags.add(COMMON_MODE_RISK_FLAG)
            worst = ("occlusion", "jitter")
    count = len(models)
    return ClipFusion(
        clip_key=key,
        participant_id=participant_id,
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


def make_end_to_end_corpus(n_participants: int = 10) -> tuple[TransportClip, ...]:
    clips: list[TransportClip] = []
    for participant_index in range(n_participants):
        participant_id = f"P{participant_index:02d}"
        for camera in ("top", "bottom"):
            for trial in (1, 2):
                index = participant_index * 4 + (0 if camera == "top" else 2) + trial - 1
                cross_model = 0.2 + 0.1 * participant_index + 0.05 * trial
                offset = 1.0 + 2.0 * cross_model
                category = index % 3
                if category == 0:
                    occlusion, jitter, bone = 0.5 + 0.01 * index, 0.1, 0.01
                elif category == 1:
                    occlusion, jitter, bone = 0.01, 5.0 + 0.1 * index, 0.01
                else:
                    occlusion, jitter, bone = 0.01, 0.1, 0.5 + 0.01 * index
                clips.append(
                    make_clip(
                        participant_id,
                        camera,
                        trial,
                        reference=100.0 + participant_index,
                        cadence_offset=offset,
                        cross_model=cross_model,
                        occlusion=occlusion,
                        jitter=jitter,
                        bone=bone,
                    )
                )
    return tuple(clips)


def test_classify_transport_spearman_applies_the_preregistered_rule() -> None:
    assert classify_transport_spearman(0.5, 0.1, 0.8, 0.3) == "supported"
    assert classify_transport_spearman(0.5, -0.1, 0.8, 0.3) == "inconclusive"
    assert classify_transport_spearman(0.1, -0.2, 0.25, 0.3) == "not_supported"
    assert classify_transport_spearman(None, None, None, 0.3) == "not_estimable"


def test_t1_is_one_for_a_perfect_ranking() -> None:
    rows = [
        make_result(f"P{participant}", value, value, index)
        for participant in range(4)
        for index, value in enumerate((1.0, 2.0, 3.0))
    ]

    check = t1_check(rows, TransportConfig(bootstrap_resamples=200))

    assert check.spearman_rho == pytest.approx(1.0)
    assert check.within_subject_spearman_rho == pytest.approx(1.0)
    assert check.ci_low == pytest.approx(1.0)
    assert check.ci_high == pytest.approx(1.0)
    assert check.status == "supported"
    assert check.n_clips == 12
    assert check.n_participants == 4
    assert check.n_bootstrap_valid == 200


def test_t1_is_negative_for_an_inverted_ranking() -> None:
    rows = [
        make_result(f"P{participant}", value, 4.0 - value, index)
        for participant in range(4)
        for index, value in enumerate((1.0, 2.0, 3.0))
    ]

    check = t1_check(rows, TransportConfig(bootstrap_resamples=200))

    assert check.spearman_rho == pytest.approx(-1.0)
    assert check.ci_low == pytest.approx(-1.0)
    assert check.ci_high == pytest.approx(-1.0)
    assert check.status == "not_supported"


def test_t1_is_not_estimable_for_a_constant_ranking() -> None:
    rows = [
        make_result(f"P{participant}", 1.0, float(index + 1), index)
        for participant in range(4)
        for index in range(3)
    ]

    check = t1_check(rows, TransportConfig(bootstrap_resamples=200))

    assert check.spearman_rho is None
    assert check.within_subject_spearman_rho is None
    assert check.ci_low is None
    assert check.ci_high is None
    assert check.status == "not_estimable"


def test_t2_is_reached_when_the_target_and_participant_floor_are_met() -> None:
    fusions = [
        make_fusion_row(f"P{index:02d}|bottom|front|1", f"P{index:02d}", float(index + 1))
        for index in range(10)
    ]
    rows = [
        make_result(
            f"P{index:02d}",
            float(index + 1),
            1.0,
            index,
            clip_key=f"P{index:02d}|bottom|front|1",
        )
        for index in range(10)
    ]
    coverage = select_coverage(fusions, FusionConfig())

    check = t2_check(rows, coverage, TransportConfig())

    assert check.status == "reached"
    assert check.target_retained == 8
    assert check.n_retained == 8
    assert check.n_retained_participants == 8
    assert check.n_participants == 10
    assert check.rank_excluded == 2
    assert check.ess_excluded == 0
    assert check.common_mode_excluded == 0
    assert check.both_excluded == 0


def test_t2_is_not_estimable_when_abstention_breaks_the_target() -> None:
    fusions = [
        make_fusion_row(
            f"P{index:02d}|bottom|front|1",
            f"P{index:02d}",
            float(index + 1),
            excluded="ess" if index < 3 else "common_mode" if index < 5 else None,
        )
        for index in range(10)
    ]
    rows = [
        make_result(
            f"P{index:02d}",
            float(index + 1),
            1.0,
            index,
            clip_key=f"P{index:02d}|bottom|front|1",
        )
        for index in range(10)
    ]
    coverage = select_coverage(fusions, FusionConfig())

    check = t2_check(rows, coverage, TransportConfig())

    assert check.status == "not_estimable"
    assert check.coverage_shortfall is True
    assert check.n_retained == 5
    assert check.n_retained_participants == 5
    assert check.ess_excluded == 3
    assert check.common_mode_excluded == 2
    assert check.both_excluded == 0
    assert check.rank_excluded == 0


def test_t3_is_descriptive_and_handles_equal_deltas() -> None:
    participants = [
        TransportParticipantResult(
            participant_id=f"P{index}",
            n_target_clips=2,
            n_directions=2,
            cross_camera_mae_steps_min=11.0,
            same_camera_mae_steps_min=10.0,
            delta_mae_steps_min=1.0,
        )
        for index in range(4)
    ]

    check = t3_check(participants, TransportConfig(bootstrap_resamples=200))

    assert check.status == "descriptive"
    assert check.median_delta_mae_steps_min == pytest.approx(1.0)
    assert check.ci_low_steps_min == pytest.approx(1.0)
    assert check.ci_high_steps_min == pytest.approx(1.0)
    assert check.n_participants == 4
    assert check.n_positive == 4
    assert check.n_negative == 0
    assert check.n_zero == 0


def test_t3_counts_positive_negative_and_zero_deltas() -> None:
    participants = [
        TransportParticipantResult(
            participant_id=f"P{index}",
            n_target_clips=2,
            n_directions=2,
            cross_camera_mae_steps_min=10.0 + delta,
            same_camera_mae_steps_min=10.0,
            delta_mae_steps_min=delta,
        )
        for index, delta in enumerate((-2.0, -1.0, 0.0, 1.0, 3.0))
    ]

    check = t3_check(participants, TransportConfig(bootstrap_resamples=200))

    assert check.median_delta_mae_steps_min == pytest.approx(0.0)
    assert check.ci_low_steps_min <= check.median_delta_mae_steps_min <= check.ci_high_steps_min
    assert check.n_participants == 5
    assert check.n_positive == 2
    assert check.n_negative == 2
    assert check.n_zero == 1


def test_subject_abs_error_requires_one_participant_and_averages_clips() -> None:
    rows = [
        make_result("P1", 1.0, 1.0, 0),
        make_result("P1", 2.0, 3.0, 1),
    ]

    assert subject_abs_error_steps_min(rows) == pytest.approx(2.0)

    with pytest.raises(StageError) as excinfo:
        subject_abs_error_steps_min([*rows, make_result("P2", 1.0, 1.0, 2)])

    assert excinfo.value.stage == "transport"


def test_evaluate_transport_runs_both_arms_and_reports_all_checks() -> None:
    corpus = make_end_to_end_corpus()
    config = TransportConfig(bootstrap_resamples=200)

    report = evaluate_transport(corpus, "run", config)

    assert len(report.folds) == 20
    assert len([row for row in report.clips if row.arm == "cross_camera"]) == 40
    assert len([row for row in report.clips if row.arm == "same_camera"]) == 40
    assert report.n_clips == 40
    assert report.n_participants == 10
    assert report.t1.n_clips == 40
    assert report.t1.n_participants == 10
    assert report.t1.spearman_rho is not None
    assert report.t1.spearman_rho > 0.0
    assert report.t2.target_retained == 32
    assert report.t2.status == "reached"
    assert report.t2.n_primary_participants == 8
    assert report.t3.n_participants == 10
    assert report.t3.status == "descriptive"
    assert report.overall_status in {"transport_supported", "inconclusive"}
    assert len(report.t1_by_direction) == 2
    assert len(report.t2_by_direction) == 2
    assert len(report.t3_by_direction) == 2
    assert all(row.check.startswith("T2 ") for row in report.t2_by_direction)
    assert report.direction_counts == {
        "bottom->top": {"front": 20},
        "top->bottom": {"front": 20},
    }
    assert report.design_warnings == ()
    assert all(row.n_target_clips == 4 for row in report.participants)
    assert all(row.n_directions == 2 for row in report.participants)
    assert all(row.retained is not None for row in report.clips if row.arm == "cross_camera")
    assert all(row.retained is None for row in report.clips if row.arm == "same_camera")


def test_evaluate_transport_flags_a_small_target_camera_cell() -> None:
    clips: list[TransportClip] = []
    for participant_index, participant in enumerate(("P1", "P2", "P3", "P4")):
        trials = 1 if participant == "P1" else 2
        for trial in range(1, trials + 1):
            for camera_index, camera in enumerate(("top", "bottom")):
                index = participant_index * 4 + camera_index * 2 + trial
                clips.append(
                    make_clip(
                        participant,
                        camera,
                        trial,
                        occlusion=0.1 + 0.03 * index,
                        jitter=1.0 + 0.2 * index,
                        bone=0.02 + 0.01 * index,
                    )
                )

    report = evaluate_transport(
        tuple(clips),
        "run",
        TransportConfig(bootstrap_resamples=50),
    )

    assert any(
        warning.startswith("target_camera_cell_too_small") for warning in report.design_warnings
    )


def test_evaluate_transport_flags_a_direction_confound() -> None:
    clips: list[TransportClip] = []
    for participant_index, participant in enumerate(("P1", "P2", "P3", "P4")):
        for trial in (1, 2):
            index = participant_index * 4 + trial
            signals = {
                "occlusion": 0.1 + 0.03 * index,
                "jitter": 1.0 + 0.2 * index,
                "bone": 0.02 + 0.01 * index,
            }
            clips.append(
                make_clip(
                    participant,
                    "top",
                    trial,
                    walking_direction="front",
                    **signals,
                )
            )
            clips.append(
                make_clip(
                    participant,
                    "bottom",
                    trial,
                    walking_direction="back",
                    **signals,
                )
            )

    report = evaluate_transport(
        tuple(clips),
        "run",
        TransportConfig(bootstrap_resamples=50),
    )

    assert any(warning.startswith("direction_confounded") for warning in report.design_warnings)


def test_evaluate_transport_flags_a_thin_direction_cell() -> None:
    clips: list[TransportClip] = []
    for participant_index, participant in enumerate(("P1", "P2", "P3", "P4")):
        for trial in (1, 2):
            index = participant_index * 4 + trial
            signals = {
                "occlusion": 0.1 + 0.03 * index,
                "jitter": 1.0 + 0.2 * index,
                "bone": 0.02 + 0.01 * index,
            }
            clips.append(make_clip(participant, "top", trial, walking_direction="front", **signals))
            clips.append(
                make_clip(participant, "bottom", trial, walking_direction="front", **signals)
            )
    clips.append(
        make_clip(
            "P4",
            "bottom",
            3,
            walking_direction="back",
            occlusion=0.9,
            jitter=7.0,
            bone=0.7,
        )
    )

    report = evaluate_transport(
        tuple(clips),
        "run",
        TransportConfig(bootstrap_resamples=50),
    )

    assert any(
        warning.startswith("direction_confounded") and "back" in warning
        for warning in report.design_warnings
    )


def test_evaluate_transport_is_deterministic_for_a_fixed_seed() -> None:
    corpus = make_end_to_end_corpus()
    config = TransportConfig(bootstrap_resamples=200)

    first = evaluate_transport(corpus, "run", config)
    second = evaluate_transport(corpus, "run", config)

    assert asdict(first) == asdict(second)


def test_evaluate_transport_rejects_an_inconsistent_participant_reference() -> None:
    corpus = (
        make_clip("P1", "top", 1, reference=100.0),
        make_clip("P1", "bottom", 1, reference=101.0),
        make_clip("P2", "top", 1, reference=102.0),
        make_clip("P2", "bottom", 1, reference=102.0),
    )

    with pytest.raises(StageError) as excinfo:
        evaluate_transport(corpus, "run")

    assert excinfo.value.stage == "transport"


def test_evaluate_transport_rejects_duplicate_clip_keys() -> None:
    first = make_clip("P1", "top", 1)
    second = make_clip("P2", "top", 1)

    with pytest.raises(StageError) as excinfo:
        evaluate_transport((first, first, second), "run")

    assert excinfo.value.stage == "transport"


def make_predictions(clip: TransportClip) -> list[ReliabilityPrediction]:
    return [
        ReliabilityPrediction(
            clip_id=feature.clip_id,
            clip_key=feature.clip_key,
            participant_id=feature.participant_id,
            model=feature.model,
            cadence_steps_min=feature.cadence_steps_min,
            reference_cadence_steps_min=clip.reference_cadence_steps_min,
            abs_error_steps_min=abs(feature.cadence_steps_min - clip.reference_cadence_steps_min),
            target_log_error=math.log(
                abs(feature.cadence_steps_min - clip.reference_cadence_steps_min) + 1.0
            ),
            sigma_hat_steps_min=1.0,
            features=feature,
            imputed_features=(),
            flags=(),
        )
        for feature in clip.features
    ]


def make_fusion_payload(
    clips: tuple[TransportClip, ...],
    *,
    single_model_key: str | None = None,
) -> dict:
    rows = []
    for clip in clips:
        models = clip.features if single_model_key != clip.clip_key else clip.features[:1]
        rows.append(
            {
                "clip_key": clip.clip_key,
                "participant_id": clip.participant_id,
                "models": [feature.model for feature in models],
                "cadence_steps_min": [feature.cadence_steps_min for feature in models],
                "sigma_hat_steps_min": [1.0 for _ in models],
                "common_mode": asdict(clip.common_mode),
            }
        )
    return {"clips": rows}


def test_build_transport_clips_joins_complete_triples() -> None:
    corpus = make_corpus()
    predictions = [row for clip in corpus for row in make_predictions(clip)]

    clips, excluded = build_transport_clips(predictions, make_fusion_payload(corpus))

    assert excluded == []
    assert [clip.clip_key for clip in clips] == sorted(clip.clip_key for clip in corpus)
    by_key = {clip.clip_key: clip for clip in corpus}
    for clip in clips:
        assert clip.features == by_key[clip.clip_key].features
        assert clip.common_mode == by_key[clip.clip_key].common_mode


def test_build_transport_clips_excludes_a_single_model_clip() -> None:
    corpus = make_corpus()
    predictions = [row for clip in corpus for row in make_predictions(clip)]
    single_key = corpus[0].clip_key

    clips, excluded = build_transport_clips(
        predictions,
        make_fusion_payload(corpus, single_model_key=single_key),
    )

    assert excluded == [single_key]
    assert single_key not in {clip.clip_key for clip in clips}
    assert len(clips) == len(corpus) - 1


def test_build_transport_clips_rejects_a_cadence_mismatch() -> None:
    corpus = make_corpus()
    predictions = [row for clip in corpus for row in make_predictions(clip)]
    payload = make_fusion_payload(corpus)
    payload["clips"][0]["cadence_steps_min"][0] += 5.0

    with pytest.raises(StageError) as excinfo:
        build_transport_clips(predictions, payload)

    assert excinfo.value.stage == "transport"
    assert "cadence mismatch" in excinfo.value.reason


def test_build_transport_clips_rejects_a_malformed_common_mode_row() -> None:
    corpus = make_corpus()
    predictions = [row for clip in corpus for row in make_predictions(clip)]
    payload = make_fusion_payload(corpus)
    payload["clips"][0]["common_mode"] = {"occlusion_fraction": 0.1}

    with pytest.raises(StageError) as excinfo:
        build_transport_clips(predictions, payload)

    assert excinfo.value.stage == "transport"
