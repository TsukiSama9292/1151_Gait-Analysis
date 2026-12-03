from __future__ import annotations

import math

import pytest

from gait_analysis.agreement import (
    AgreementObservation,
    analyze_agreement,
    build_agreement_observations,
    common_mode_failure_rate,
    is_common_mode_failure,
    summarize_heuristic_flags,
)
from gait_analysis.errors import StageError
from gait_analysis.evaluation import EvaluationConfig, FusionClipRecord
from gait_analysis.reliability import ReliabilityFeatures, ReliabilityPrediction

MODELS = ("Alphapose", "Detectron", "OpenPose")


def _observation(
    clip_key: str,
    participant_id: str,
    cadences: tuple[float, float, float],
    *,
    reference: float | None = None,
    ess: float = 2.5,
    risk: bool = False,
    failure: bool | None = None,
) -> AgreementObservation:
    resolved_reference = cadences[0] if reference is None else reference
    errors = tuple(abs(cadence - resolved_reference) for cadence in cadences)
    if failure is None:
        failure = is_common_mode_failure(errors, ess)
    return AgreementObservation(
        clip_key=clip_key,
        participant_id=participant_id,
        reference_cadence_steps_min=resolved_reference,
        models=MODELS,
        cadence_steps_min=cadences,
        abs_errors_steps_min=errors,
        ess=ess,
        common_mode_risk=risk,
        common_mode_failure=failure,
    )


def _prediction(
    participant: str,
    clip_key: str,
    model: str,
    cadence: float,
    reference: float,
) -> ReliabilityPrediction:
    clip_id = f"{clip_key.replace('|', '-')}-{model}.csv"
    return ReliabilityPrediction(
        clip_id=clip_id,
        clip_key=clip_key,
        participant_id=participant,
        model=model,
        cadence_steps_min=cadence,
        reference_cadence_steps_min=reference,
        abs_error_steps_min=abs(cadence - reference),
        target_log_error=math.log1p(abs(cadence - reference)),
        sigma_hat_steps_min=1.0,
        features=ReliabilityFeatures(
            clip_id=clip_id,
            clip_key=clip_key,
            participant_id=participant,
            model=model,
            cadence_steps_min=cadence,
            cross_model_deviation_steps_min=0.0,
            ankle_confidence_mean=0.9,
            missing_rate=0.0,
            acf_peak=0.6,
            flags=(),
        ),
        imputed_features=(),
        flags=(),
    )


def _fusion_clip(
    clip_key: str,
    participant: str,
    cadences: tuple[float, ...],
    *,
    ess: float = 2.5,
    flags: tuple[str, ...] = (),
) -> FusionClipRecord:
    return FusionClipRecord(
        clip_key=clip_key,
        participant_id=participant,
        models=tuple(MODELS[: len(cadences)]),
        cadence_steps_min=cadences,
        fused_cadence_steps_min=float(sorted(cadences)[len(cadences) // 2]),
        predicted_error_steps_min=1.0,
        ess=ess,
        flags=flags,
    )


def test_range_and_max_error_are_computed_from_model_cadences() -> None:
    observation = _observation("P01|top|front|1", "P01", (100.0, 105.0, 104.0))

    assert observation.cadence_range_steps_min == pytest.approx(5.0)
    assert observation.max_abs_error_steps_min == pytest.approx(5.0)


def test_common_mode_boundary_uses_strict_error_threshold_and_inclusive_ess() -> None:
    config = EvaluationConfig(
        confidence_error_threshold_steps_min=5.0,
        min_ess=2.0,
    )

    assert is_common_mode_failure((5.01, 6.0, 7.0), 2.0, config) is True
    assert is_common_mode_failure((5.0, 6.0, 7.0), 2.0, config) is False
    assert is_common_mode_failure((5.01, 6.0, 7.0), 1.999, config) is False
    with pytest.raises(StageError, match="3 model"):
        is_common_mode_failure((5.01, 6.0), 2.0, config)


def test_empty_input_returns_an_explicit_empty_report() -> None:
    report = analyze_agreement((), EvaluationConfig(bootstrap_replicates=50))

    assert report.n_clips == 0
    assert report.n_participants == 0
    assert report.overall.estimate is None
    assert report.overall.ci_low is None
    assert report.overall.reason == "no complete-case clips"
    assert report.within_subject.estimate is None
    assert report.median_cadence_range_steps_min is None
    assert report.median_max_abs_error_steps_min is None
    assert report.n_common_mode_failures == 0
    assert report.common_mode_cases == ()
    assert report.n_heuristic_risk_flags == 0


def test_single_common_mode_case_is_reported_without_generalising() -> None:
    observations = (
        _observation("P01|top|front|1", "P01", (100.0, 101.0, 102.0)),
        _observation(
            "P01|top|front|2",
            "P01",
            (106.0, 107.0, 108.0),
            reference=100.0,
            failure=True,
        ),
        _observation("P02|bottom|back|1", "P02", (120.0, 121.0, 122.0)),
    )

    report = analyze_agreement(observations, EvaluationConfig(bootstrap_replicates=50))

    assert report.n_common_mode_failures == 1
    assert [case.clip_key for case in report.common_mode_cases] == ["P01|top|front|2"]
    assert report.n_clips == 3
    assert report.n_participants == 2


def test_spearman_detects_monotone_agreement_with_true_error() -> None:
    observations = tuple(
        _observation(
            f"{participant}|top|front|{index}",
            participant,
            (reference, reference + index, reference + 2 * index),
        )
        for participant, reference in (("P01", 100.0), ("P02", 120.0))
        for index in range(1, 5)
    )

    report = analyze_agreement(observations, EvaluationConfig(bootstrap_replicates=200))

    assert report.overall.estimate == pytest.approx(1.0)
    assert report.overall.ci_low == pytest.approx(1.0)
    assert report.overall.ci_high == pytest.approx(1.0)
    assert report.within_subject.estimate == pytest.approx(1.0)
    assert report.median_cadence_range_steps_min == pytest.approx(5.0)
    assert report.median_max_abs_error_steps_min == pytest.approx(5.0)


def test_within_subject_interval_centers_each_participant() -> None:
    within_errors = (18.0, 26.0, 14.0, 22.0)
    observations = []
    for offset, participant in ((0.0, "P01"), (10.0, "P02")):
        for index, error in enumerate(within_errors, start=1):
            span = index + offset
            shifted = error + offset
            cadences = (100.0 + shifted - span, 100.0 + shifted, 100.0 + shifted)
            observations.append(
                _observation(
                    f"{participant}|top|front|{index}",
                    participant,
                    cadences,
                    reference=100.0,
                )
            )

    report = analyze_agreement(tuple(observations), EvaluationConfig(bootstrap_replicates=200))

    # Between-participant offsets make the pooled rank association positive,
    # while the within-participant pattern has zero rank association.
    assert report.overall.estimate == pytest.approx(1.0 - 180.0 / 504.0)
    assert report.within_subject.estimate == pytest.approx(0.0)
    assert report.within_subject.ci_low == pytest.approx(0.0)
    assert report.within_subject.ci_high == pytest.approx(0.0)


def test_analysis_is_invariant_to_observation_order() -> None:
    observations = tuple(
        _observation(
            f"{participant}|top|front|{index}",
            participant,
            (reference, reference + index, reference + 2 * index),
        )
        for participant, reference in (("P01", 100.0), ("P02", 120.0))
        for index in range(1, 5)
    )
    config = EvaluationConfig(bootstrap_replicates=100)

    forward = analyze_agreement(observations, config)
    backward = analyze_agreement(tuple(reversed(observations)), config)

    assert forward == backward


def test_zero_cadence_is_rejected_as_a_missing_measurement() -> None:
    with pytest.raises(ValueError, match="cadence_steps_min"):
        _observation("P01|top|front|1", "P01", (0.0, 100.0, 100.0), reference=100.0)


def test_single_participant_keeps_the_estimate_and_explains_the_missing_interval() -> None:
    observations = tuple(
        _observation(
            f"P01|top|front|{index}",
            "P01",
            (100.0, 100.0 + index, 100.0 + 2 * index),
        )
        for index in range(1, 5)
    )

    report = analyze_agreement(observations, EvaluationConfig(bootstrap_replicates=50))

    assert report.overall.estimate is not None
    assert report.overall.ci_low is None
    assert report.overall.ci_high is None
    assert report.overall.reason is not None
    assert "participant clusters" in report.overall.reason


def test_common_mode_failure_rate_requires_the_descriptive_case_floor() -> None:
    rate, reason = common_mode_failure_rate(1, 88)

    assert rate is None
    assert reason is not None
    assert "1 observed" in reason

    rate, reason = common_mode_failure_rate(5, 10)

    assert rate == pytest.approx(0.5)
    assert reason is None

    with pytest.raises(StageError, match="invalid"):
        common_mode_failure_rate(2, 1)


def test_heuristic_flags_are_counted_separately_from_common_mode_failures() -> None:
    observations = (
        _observation("P01|top|front|1", "P01", (100.0, 101.0, 102.0), risk=True),
        _observation("P01|top|front|2", "P01", (100.0, 102.0, 104.0), risk=True),
        _observation("P02|bottom|back|1", "P02", (120.0, 121.0, 122.0)),
    )

    report = analyze_agreement(observations, EvaluationConfig(bootstrap_replicates=50))

    assert report.n_heuristic_risk_flags == 2
    assert report.heuristic_risk_clip_keys == ("P01|top|front|1", "P01|top|front|2")
    assert report.n_common_mode_failures == 0


def test_build_joins_complete_triplets_and_ignores_incomplete_clips() -> None:
    predictions = []
    clips = []
    for participant, reference in (("P01", 100.0), ("P02", 120.0)):
        complete_key = f"{participant}|top|front|1"
        cadences = (reference, reference + 2.0, reference + 4.0)
        for model, cadence in zip(MODELS, cadences, strict=True):
            predictions.append(_prediction(participant, complete_key, model, cadence, reference))
        clips.append(_fusion_clip(complete_key, participant, cadences))

        incomplete_key = f"{participant}|top|front|2"
        incomplete_cadences = (reference, reference + 3.0)
        for model, cadence in zip(MODELS[:2], incomplete_cadences, strict=True):
            predictions.append(_prediction(participant, incomplete_key, model, cadence, reference))
        clips.append(
            FusionClipRecord(
                clip_key=incomplete_key,
                participant_id=participant,
                models=MODELS[:2],
                cadence_steps_min=incomplete_cadences,
                fused_cadence_steps_min=reference + 1.0,
                predicted_error_steps_min=1.0,
                ess=1.7,
                flags=("single_model",),
            )
        )

    observations = build_agreement_observations(
        predictions, clips, EvaluationConfig(bootstrap_replicates=50)
    )

    assert [row.clip_key for row in observations] == ["P01|top|front|1", "P02|top|front|1"]
    assert observations[0].cadence_steps_min == (100.0, 102.0, 104.0)
    assert observations[0].abs_errors_steps_min == (0.0, 2.0, 4.0)


def test_build_rejects_a_cadence_mismatch_between_fusion_and_reliability() -> None:
    key = "P01|top|front|1"
    predictions = [
        _prediction("P01", key, model, cadence, 100.0)
        for model, cadence in zip(MODELS, (100.0, 102.0, 104.0), strict=True)
    ]
    clips = [_fusion_clip(key, "P01", (100.0, 102.0, 105.0))]

    with pytest.raises(StageError, match="cadence"):
        build_agreement_observations(predictions, clips, EvaluationConfig())


def test_heuristic_summary_separates_all_clips_from_complete_case_clips() -> None:
    clips = [
        _fusion_clip("P01|top|front|1", "P01", (100.0, 101.0, 102.0), flags=("common_mode_risk",)),
        _fusion_clip("P01|top|front|2", "P01", (100.0, 102.0, 104.0)),
        _fusion_clip(
            "P02|bottom|back|1", "P02", (120.0, 121.0, 122.0), flags=("common_mode_risk",)
        ),
    ]

    summary = summarize_heuristic_flags(clips)

    assert summary.n_clips_total == 3
    assert summary.n_flagged_total == 2
    assert summary.n_complete_case_clips == 3
    assert summary.n_flagged_complete_case == 2
    assert summary.flagged_clip_keys == ("P01|top|front|1", "P02|bottom|back|1")


def test_heuristic_summary_rejects_duplicate_clip_keys() -> None:
    clips = [
        _fusion_clip("P01|top|front|1", "P01", (100.0, 101.0, 102.0)),
        _fusion_clip("P01|top|front|1", "P01", (100.0, 102.0, 104.0)),
    ]

    with pytest.raises(StageError, match="duplicate"):
        summarize_heuristic_flags(clips)


def test_build_rejects_a_complete_clip_with_a_missing_model_prediction() -> None:
    key = "P01|top|front|1"
    predictions = [
        _prediction("P01", key, model, cadence, 100.0)
        for model, cadence in zip(MODELS[:2], (100.0, 102.0), strict=True)
    ]
    clips = [_fusion_clip(key, "P01", (100.0, 102.0, 104.0))]

    with pytest.raises(StageError, match="missing"):
        build_agreement_observations(predictions, clips, EvaluationConfig())


def test_analyze_rejects_a_common_mode_flag_that_disagrees_with_the_gate() -> None:
    observation = _observation("P01|top|front|1", "P01", (100.0, 101.0, 102.0))
    forged = AgreementObservation(
        clip_key=observation.clip_key,
        participant_id=observation.participant_id,
        reference_cadence_steps_min=observation.reference_cadence_steps_min,
        models=observation.models,
        cadence_steps_min=observation.cadence_steps_min,
        abs_errors_steps_min=observation.abs_errors_steps_min,
        ess=observation.ess,
        common_mode_risk=observation.common_mode_risk,
        common_mode_failure=True,
    )

    with pytest.raises(StageError, match="common-mode"):
        analyze_agreement((forged,), EvaluationConfig(bootstrap_replicates=50))
