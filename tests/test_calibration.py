from __future__ import annotations

import pytest

from gait_analysis.calibration import (
    RISK_GROUP_MIN_PARTICIPANTS,
    CalibrationDecision,
    ClipSetSummary,
    ConformalCalibrationConfig,
    RiskScore,
    bootstrap_mean_interval,
    build_calibration_analysis,
    build_risk_conditional_analysis,
    build_target_calibration,
    calibration_decision,
    clopper_pearson,
    compare_subject_estimates,
    conformal_quantile,
    conformal_rank,
    design_is_complete,
    internal_detectron_subjects,
    load_detectron_subjects,
    risk_scores_from_reliability,
)
from gait_analysis.errors import StageError
from gait_analysis.evaluation import (
    ParticipantClipValue,
    SubjectError,
    participant_estimates,
)


def subjects_from_errors(errors: list[float]) -> tuple[SubjectError, ...]:
    return tuple(
        SubjectError(
            participant_id=f"P{index + 1:02d}",
            n_clips=1,
            estimated_cadence_steps_min=100.0 + error,
            reference_cadence_steps_min=100.0,
            abs_error_steps_min=error,
        )
        for index, error in enumerate(errors)
    )


def test_conformal_quantile_uses_the_finite_sample_rank() -> None:
    residuals = list(range(10))

    assert conformal_quantile(residuals, 0.8) == 8.0
    assert conformal_quantile(residuals, 0.9) == 9.0
    assert conformal_quantile(residuals, 0.5) == 5.0
    assert conformal_quantile(residuals, 0.95) is None


def test_conformal_quantile_with_eleven_residuals() -> None:
    residuals = list(range(11))

    assert conformal_quantile(residuals, 0.8) == 9.0
    assert conformal_quantile(residuals, 0.9) == 10.0
    assert conformal_quantile(residuals, 0.95) is None


def test_conformal_rank_reports_not_estimable() -> None:
    assert conformal_rank(10, 0.8) == 9
    assert conformal_rank(10, 0.9) == 10
    assert conformal_rank(10, 0.95) is None
    assert conformal_rank(11, 0.9) == 11
    assert conformal_rank(11, 0.95) is None


def test_conformal_rank_handles_an_exact_integer_boundary() -> None:
    assert conformal_rank(9, 0.9) == 9
    assert conformal_rank(19, 0.95) == 19


def test_conformal_quantile_rejects_negative_residuals() -> None:
    with pytest.raises(ValueError):
        conformal_quantile([1.0, -1.0], 0.8)


def test_clopper_pearson_matches_the_exact_binomial_interval() -> None:
    eight = clopper_pearson(8, 11)
    nine = clopper_pearson(9, 11)
    ten = clopper_pearson(10, 11)

    assert eight.estimate == pytest.approx(8 / 11)
    assert eight.ci_low == pytest.approx(0.39025744042757876)
    assert eight.ci_high == pytest.approx(0.9397822658270933)
    assert nine.ci_low == pytest.approx(0.4822441476398273)
    assert nine.ci_high == pytest.approx(0.9771688017000404)
    assert ten.ci_low == pytest.approx(0.5872200830116173)
    assert ten.ci_high == pytest.approx(0.9977010277861857)


def test_clopper_pearson_handles_the_boundaries() -> None:
    zero = clopper_pearson(0, 11)
    full = clopper_pearson(11, 11)

    assert zero.ci_low == 0.0
    assert zero.ci_high == pytest.approx(0.28491415291815436)
    assert full.ci_low == pytest.approx(0.7150858470818455)
    assert full.ci_high == 1.0


def test_bootstrap_mean_interval_is_reproducible_and_degenerate_safe() -> None:
    config = ConformalCalibrationConfig(bootstrap_replicates=200, bootstrap_seed=7)
    first = bootstrap_mean_interval([4.0] * 11, config)
    second = bootstrap_mean_interval([4.0] * 11, config)

    assert first.estimate == 4.0
    assert first.ci_low == 4.0
    assert first.ci_high == 4.0
    assert first == second
    assert first.n_valid == 200


def test_bootstrap_mean_interval_uses_the_frozen_defaults() -> None:
    interval = bootstrap_mean_interval([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0])

    assert interval.n_valid == 10_000
    assert interval.ci_low is not None
    assert interval.ci_high is not None
    assert interval.ci_low <= interval.estimate <= interval.ci_high


def test_leave_one_out_intervals_and_deployment_are_hand_computable() -> None:
    config = ConformalCalibrationConfig(bootstrap_replicates=50)
    subjects = subjects_from_errors([float(value) for value in range(11)])
    target = build_target_calibration(subjects, 0.8, config)

    assert target.hits == 9
    assert target.n_participants == 11
    assert target.coverage == pytest.approx(9 / 11)
    assert target.mean_width_steps_min == pytest.approx(2 * 97 / 11)
    assert target.median_width_steps_min == 18.0
    assert target.min_width_steps_min == 16.0
    assert target.max_width_steps_min == 18.0
    assert target.width_bootstrap_degenerate is False
    assert target.intervals[0].width_steps_min == 18.0
    assert target.coverage_interval is not None
    assert target.coverage_interval.ci_low == pytest.approx(0.4822441476398273)
    assert target.deployment.quantile_rank == 10
    assert target.deployment.half_width_steps_min == 9.0
    assert target.deployment.width_steps_min == 18.0
    assert target.decision.status == "supported_too_wide"


def test_ninety_percent_uses_the_tenth_of_ten_calibration_residuals() -> None:
    config = ConformalCalibrationConfig(bootstrap_replicates=50)
    subjects = subjects_from_errors([float(value) for value in range(11)])
    target = build_target_calibration(subjects, 0.9, config)

    assert target.hits == 10
    assert target.mean_width_steps_min == pytest.approx(2 * 109 / 11)
    assert target.deployment.quantile_rank == 11
    assert target.deployment.half_width_steps_min == 10.0
    assert target.decision.status == "supported_too_wide"


def test_eighty_percent_with_narrow_widths_is_supported() -> None:
    config = ConformalCalibrationConfig(bootstrap_replicates=50)
    target = build_target_calibration(subjects_from_errors([2.0] * 11), 0.8, config)

    assert target.hits == 11
    assert target.mean_width_steps_min == 4.0
    assert target.width_bootstrap_degenerate is True
    assert target.width_bootstrap_note is not None
    assert target.decision.status == "supported"
    assert "80% 區間達到預先設定的命中與寬度門檻" in target.decision.message
    assert "校準結果支持這個區間" in target.decision.message


def test_ninety_percent_with_narrow_widths_is_supported() -> None:
    config = ConformalCalibrationConfig(bootstrap_replicates=50)
    target = build_target_calibration(subjects_from_errors([3.0] * 11), 0.9, config)

    assert target.hits == 11
    assert target.mean_width_steps_min == 6.0
    assert target.decision.status == "supported"
    assert "90% 區間達到預先設定的命中與寬度門檻" in target.decision.message
    assert "校準結果支持這個區間" in target.decision.message


def test_eight_of_eleven_is_reported_as_close_but_not_reached() -> None:
    config = ConformalCalibrationConfig()
    decision = calibration_decision(
        coverage_target=0.8,
        hits=8,
        n=11,
        coverage=8 / 11,
        mean_width_steps_min=4.0,
        config=config,
    )

    assert decision.status == "coverage_below_target"
    assert decision.message.startswith("接近但未達 80%")


def test_fewer_than_eight_hits_is_reported_without_the_close_wording() -> None:
    config = ConformalCalibrationConfig()
    decision = calibration_decision(
        coverage_target=0.8,
        hits=7,
        n=11,
        coverage=7 / 11,
        mean_width_steps_min=4.0,
        config=config,
    )

    assert decision.status == "coverage_below_target"
    assert not decision.message.startswith("接近")


def test_decision_distinguishes_supported_from_too_wide() -> None:
    config = ConformalCalibrationConfig()

    supported = calibration_decision(
        coverage_target=0.8,
        hits=9,
        n=11,
        coverage=9 / 11,
        mean_width_steps_min=4.9,
        config=config,
    )
    too_wide = calibration_decision(
        coverage_target=0.8,
        hits=9,
        n=11,
        coverage=9 / 11,
        mean_width_steps_min=5.1,
        config=config,
    )
    ninety_supported = calibration_decision(
        coverage_target=0.9,
        hits=10,
        n=11,
        coverage=10 / 11,
        mean_width_steps_min=7.9,
        config=config,
    )
    ninety_below = calibration_decision(
        coverage_target=0.9,
        hits=9,
        n=11,
        coverage=9 / 11,
        mean_width_steps_min=6.0,
        config=config,
    )

    assert supported.status == "supported"
    assert too_wide.status == "supported_too_wide"
    assert ninety_supported.status == "supported"
    assert ninety_below.status == "coverage_below_target"
    assert ninety_below.message.startswith("接近但未達 90%")


def test_decision_status_must_match_its_thresholds() -> None:
    with pytest.raises(ValueError, match="coverage_below_target"):
        CalibrationDecision(
            coverage_target=0.8,
            status="coverage_below_target",
            hits=9,
            n=11,
            coverage=9 / 11,
            mean_width_steps_min=4.0,
            min_hits=9,
            max_mean_width_steps_min=5.0,
            message="inconsistent",
        )
    with pytest.raises(ValueError, match="supported_too_wide"):
        CalibrationDecision(
            coverage_target=0.8,
            status="supported_too_wide",
            hits=9,
            n=11,
            coverage=9 / 11,
            mean_width_steps_min=4.0,
            min_hits=9,
            max_mean_width_steps_min=5.0,
            message="inconsistent",
        )


def test_not_estimable_target_does_not_use_the_maximum_residual() -> None:
    config = ConformalCalibrationConfig(
        coverage_targets=(0.95,),
        min_hits=(11,),
        max_mean_width_steps_min=(10.0,),
        bootstrap_replicates=20,
    )
    target = build_target_calibration(
        subjects_from_errors([float(value) for value in range(11)]), 0.95, config
    )

    assert target.estimable is False
    assert target.hits is None
    assert target.coverage is None
    assert target.mean_width_steps_min is None
    assert target.decision.status == "not_estimable"
    assert target.deployment.estimable is False
    assert target.deployment.half_width_steps_min is None
    assert all(not interval.estimable for interval in target.intervals)
    assert all(interval.covered is None for interval in target.intervals)


def test_interval_lower_bounds_are_not_clipped_to_zero() -> None:
    config = ConformalCalibrationConfig(bootstrap_replicates=20)
    subjects = (
        SubjectError("P01", 1, 1.0, 0.0, 1.0),
        *tuple(SubjectError(f"P{index:02d}", 1, 50.0, 45.0, 5.0) for index in range(2, 12)),
    )
    target = build_target_calibration(subjects, 0.8, config)
    first = target.intervals[0]

    assert first.low_steps_min is not None
    assert first.low_steps_min < 0.0
    assert first.high_steps_min == pytest.approx(6.0)


def test_participant_estimates_uses_the_median_and_counts_clips() -> None:
    rows = (
        ParticipantClipValue("a", "P01", 100.0, 101.0),
        ParticipantClipValue("b", "P01", 102.0, 101.0),
        ParticipantClipValue("c", "P01", 104.0, 101.0),
        ParticipantClipValue("d", "P02", 90.0, 91.0),
    )
    estimates = participant_estimates(rows)

    assert [row.participant_id for row in estimates] == ["P01", "P02"]
    assert estimates[0].estimated_cadence_steps_min == 102.0
    assert estimates[0].n_clips == 3
    assert estimates[0].abs_error_steps_min == pytest.approx(1.0)
    assert estimates[1].estimated_cadence_steps_min == 90.0


def test_participant_estimates_rejects_conflicting_references() -> None:
    rows = (
        ParticipantClipValue("a", "P01", 100.0, 101.0),
        ParticipantClipValue("b", "P01", 102.0, 100.0),
    )

    with pytest.raises(StageError):
        participant_estimates(rows)


def test_participant_estimates_rejects_duplicate_clip_keys() -> None:
    rows = (
        ParticipantClipValue("a", "P01", 100.0, 101.0),
        ParticipantClipValue("a", "P01", 102.0, 101.0),
    )

    with pytest.raises(StageError):
        participant_estimates(rows)


def test_build_calibration_analysis_keeps_primary_and_sensitivity_keys_separate() -> None:
    config = ConformalCalibrationConfig(
        bootstrap_replicates=20,
        expected_primary_clips=11,
        expected_sensitivity_clips=11,
    )
    subjects = subjects_from_errors([1.0] * 11)
    clip_set = ClipSetSummary(
        n_unique_clips=11,
        missing_by_model=(("Alphapose", 0), ("Detectron", 0), ("OpenPose", 0)),
        excluded=(),
    )
    analysis = build_calibration_analysis(
        subjects,
        label="primary",
        n_clips=11,
        clip_keys=tuple(f"clip-{index}" for index in range(11)),
        clip_set=clip_set,
        config=config,
    )

    assert analysis.label == "primary"
    assert analysis.n_clips == 11
    assert analysis.clip_keys[0] == "clip-0"
    assert len(analysis.targets) == 2

    with pytest.raises(StageError):
        build_calibration_analysis(
            subjects,
            label="primary",
            n_clips=10,
            clip_keys=tuple(f"clip-{index}" for index in range(10)),
            clip_set=clip_set,
            config=config,
        )


def test_build_target_calibration_rejects_duplicate_participants() -> None:
    rows = (
        SubjectError("P01", 1, 100.0, 100.0, 0.0),
        SubjectError("P01", 1, 101.0, 100.0, 1.0),
    )

    with pytest.raises(StageError):
        build_target_calibration(rows, 0.8, ConformalCalibrationConfig(bootstrap_replicates=20))


def test_design_is_complete_checks_both_sets_and_participant_counts() -> None:
    config = ConformalCalibrationConfig(
        bootstrap_replicates=20,
        expected_primary_clips=11,
        expected_sensitivity_clips=11,
    )
    subjects = subjects_from_errors([1.0] * 11)
    clip_set = ClipSetSummary(
        n_unique_clips=11,
        missing_by_model=(("Alphapose", 0), ("Detectron", 0), ("OpenPose", 0)),
        excluded=(),
    )
    keys = tuple(f"clip-{index}" for index in range(11))
    primary = build_calibration_analysis(
        subjects,
        label="primary",
        n_clips=11,
        clip_keys=keys,
        clip_set=clip_set,
        config=config,
    )
    sensitivity = build_calibration_analysis(
        subjects,
        label="sensitivity",
        n_clips=11,
        clip_keys=keys,
        clip_set=clip_set,
        config=config,
    )

    assert design_is_complete(primary, sensitivity, config) is True

    small_subjects = subjects_from_errors([1.0] * 10)
    small_set = ClipSetSummary(
        n_unique_clips=10,
        missing_by_model=(("Alphapose", 0), ("Detectron", 0), ("OpenPose", 0)),
        excluded=(),
    )
    small = build_calibration_analysis(
        small_subjects,
        label="primary",
        n_clips=10,
        clip_keys=tuple(f"clip-{index}" for index in range(10)),
        clip_set=small_set,
        config=config,
    )

    assert design_is_complete(small, sensitivity, config) is False


def test_compare_subject_estimates_records_mismatches() -> None:
    left = subjects_from_errors([1.0, 2.0])
    right = subjects_from_errors([1.0, 2.5])

    check = compare_subject_estimates(left, right, reference="fixture")

    assert check.match is False
    assert check.n_subjects == 2
    assert check.max_abs_difference_steps_min == pytest.approx(0.5)
    assert any("P02" in message for message in check.mismatches)


def _detectron_payloads() -> tuple[dict, dict]:
    fusion = {
        "clips": [
            {
                "clip_key": "P01|top|front|1",
                "participant_id": "P01",
                "models": ["Alphapose", "Detectron", "OpenPose"],
                "cadence_steps_min": [100.0, 102.0, 104.0],
            },
            {
                "clip_key": "P01|top|front|2",
                "participant_id": "P01",
                "models": ["Alphapose", "Detectron", "OpenPose"],
                "cadence_steps_min": [100.0, 104.0, 104.0],
            },
            {
                "clip_key": "P02|top|front|1",
                "participant_id": "P02",
                "models": ["Detectron", "OpenPose"],
                "cadence_steps_min": [110.0, 112.0],
            },
        ]
    }
    predictions = {
        "predictions": [
            {
                "clip_key": "P01|top|front|1",
                "participant_id": "P01",
                "model": "Detectron",
                "cadence_steps_min": 102.0,
                "reference_cadence_steps_min": 100.0,
            },
            {
                "clip_key": "P01|top|front|2",
                "participant_id": "P01",
                "model": "Detectron",
                "cadence_steps_min": 104.0,
                "reference_cadence_steps_min": 100.0,
            },
            {
                "clip_key": "P02|top|front|1",
                "participant_id": "P02",
                "model": "Detectron",
                "cadence_steps_min": 110.0,
                "reference_cadence_steps_min": 110.0,
            },
        ]
    }
    return fusion, predictions


def test_load_detectron_subjects_separates_complete_case_and_sensitivity() -> None:
    fusion, predictions = _detectron_payloads()

    primary = load_detectron_subjects(fusion, predictions, complete_case_only=True)
    sensitivity = load_detectron_subjects(fusion, predictions, complete_case_only=False)

    assert primary.clip_keys == ("P01|top|front|1", "P01|top|front|2")
    assert sensitivity.clip_keys == (
        "P01|top|front|1",
        "P01|top|front|2",
        "P02|top|front|1",
    )
    assert [row.participant_id for row in primary.subjects] == ["P01"]
    assert primary.subjects[0].estimated_cadence_steps_min == 103.0
    assert [row.participant_id for row in sensitivity.subjects] == ["P01", "P02"]
    assert sensitivity.subjects[1].estimated_cadence_steps_min == 110.0
    assert primary.summary.n_unique_clips == 3
    assert dict(primary.summary.missing_by_model) == {
        "Alphapose": 1,
        "Detectron": 0,
        "OpenPose": 0,
    }
    assert [row.reason for row in primary.summary.excluded] == ["incomplete_triplet"]
    assert sensitivity.summary.excluded == ()


def test_load_detectron_subjects_rejects_a_cadence_disagreement() -> None:
    fusion, predictions = _detectron_payloads()
    predictions["predictions"][0]["cadence_steps_min"] = 101.0

    with pytest.raises(StageError):
        load_detectron_subjects(fusion, predictions, complete_case_only=True)


def test_load_detectron_subjects_rejects_duplicate_predictions() -> None:
    fusion, predictions = _detectron_payloads()
    predictions["predictions"].append(dict(predictions["predictions"][0]))

    with pytest.raises(StageError):
        load_detectron_subjects(fusion, predictions, complete_case_only=True)


def test_loader_parity_with_internal_subject_errors_is_exact() -> None:
    fusion, predictions = _detectron_payloads()
    loaded = load_detectron_subjects(fusion, predictions, complete_case_only=True)
    # Hand-computed from the fixture: P01 has Detectron cadences 102 and 104,
    # so the participant median is 103 against a reference of 100 (error 3).
    internal = {
        "coverage_100": [
            {
                "method": "B3",
                "subject_errors": [
                    {
                        "participant_id": "P01",
                        "n_clips": 2,
                        "estimated_cadence_steps_min": 103.0,
                        "reference_cadence_steps_min": 100.0,
                        "abs_error_steps_min": 3.0,
                    }
                ],
            }
        ]
    }

    parity = compare_subject_estimates(
        loaded.subjects,
        internal_detectron_subjects(internal),
        reference="fixture internal",
    )

    assert parity.match is True
    assert parity.n_subjects == 1
    assert parity.max_abs_difference_steps_min == 0.0


def test_loader_rejects_a_missing_clip_identifier() -> None:
    fusion, predictions = _detectron_payloads()
    del fusion["clips"][0]["clip_key"]

    with pytest.raises(StageError):
        load_detectron_subjects(fusion, predictions, complete_case_only=True)


def test_loader_rejects_a_missing_prediction_identifier() -> None:
    fusion, predictions = _detectron_payloads()
    del predictions["predictions"][0]["model"]

    with pytest.raises(StageError):
        load_detectron_subjects(fusion, predictions, complete_case_only=True)


def test_internal_detectron_subjects_reads_the_b3_row() -> None:
    payload = {
        "coverage_100": [
            {
                "method": "B3",
                "subject_errors": [
                    {
                        "participant_id": "P01",
                        "n_clips": 2,
                        "estimated_cadence_steps_min": 100.0,
                        "reference_cadence_steps_min": 101.0,
                        "abs_error_steps_min": 1.0,
                    }
                ],
            }
        ]
    }

    rows = internal_detectron_subjects(payload)

    assert rows[0].participant_id == "P01"
    assert rows[0].abs_error_steps_min == pytest.approx(1.0)


def _risk_scores(values: dict[str, float]) -> tuple[RiskScore, ...]:
    return tuple(
        RiskScore(
            participant_id=participant_id,
            n_clips=1,
            median_predicted_error_steps_min=score,
        )
        for participant_id, score in sorted(values.items())
    )


def _prediction(
    participant_id: str,
    clip_key: str,
    sigma: float,
    model: str = "Detectron",
) -> dict:
    return {
        "participant_id": participant_id,
        "clip_key": clip_key,
        "model": model,
        "sigma_hat_steps_min": sigma,
    }


def test_risk_scores_use_the_median_predicted_error_per_participant() -> None:
    payload = {
        "predictions": [
            _prediction("P01", "P01|a", 1.0),
            _prediction("P01", "P01|b", 3.0),
            _prediction("P01", "P01|c", 2.0),
            _prediction("P02", "P02|a", 5.0),
            _prediction("P02", "P02|b", 7.0),
            _prediction("P02", "P02|c", 100.0, model="Alphapose"),
        ]
    }

    scores = risk_scores_from_reliability(payload)

    assert [
        (row.participant_id, row.n_clips, row.median_predicted_error_steps_min) for row in scores
    ] == [("P01", 3, 2.0), ("P02", 2, 6.0)]


def test_risk_scores_require_every_requested_participant() -> None:
    payload = {
        "predictions": [
            _prediction("P01", "P01|a", 1.0),
            _prediction("P02", "P02|a", 2.0),
        ]
    }

    with pytest.raises(StageError):
        risk_scores_from_reliability(payload, participant_ids=("P01", "P03"))


def test_risk_scores_reject_a_missing_or_negative_predicted_error() -> None:
    missing = {
        "predictions": [{"participant_id": "P01", "clip_key": "P01|a", "model": "Detectron"}]
    }
    negative = {"predictions": [_prediction("P01", "P01|a", -1.0)]}

    with pytest.raises(StageError):
        risk_scores_from_reliability(missing)
    with pytest.raises(StageError):
        risk_scores_from_reliability(negative)


def test_risk_split_uses_score_order_and_participant_id_for_ties() -> None:
    subjects = subjects_from_errors([1.0] * 11)
    scores = (
        RiskScore("P06", 1, 5.0),
        RiskScore("P05", 1, 5.0),
        RiskScore("P01", 1, 1.0),
        RiskScore("P02", 1, 2.0),
        RiskScore("P03", 1, 3.0),
        RiskScore("P04", 1, 4.0),
        RiskScore("P07", 1, 6.0),
        RiskScore("P08", 1, 7.0),
        RiskScore("P09", 1, 8.0),
        RiskScore("P10", 1, 9.0),
        RiskScore("P11", 1, 10.0),
    )

    analysis = build_risk_conditional_analysis(subjects, scores, score_clip_set="fixture")

    assert analysis.low.participants == ("P01", "P02", "P03", "P04", "P05")
    assert analysis.high.participants == ("P06", "P07", "P08", "P09", "P10", "P11")
    assert analysis.boundary_tie is True
    assert analysis.tied_participants == ("P05", "P06")
    assert analysis.median_risk_score_steps_min == 5.0
    assert analysis.role == "secondary_descriptive"
    assert analysis.size_gate_passed is True
    assert analysis.caveat


def test_risk_split_is_independent_of_input_order() -> None:
    subjects = subjects_from_errors([1.0] * 10)
    scores = _risk_scores({f"P{index:02d}": float(index) for index in range(1, 11)})

    first = build_risk_conditional_analysis(subjects, scores, score_clip_set="fixture")
    second = build_risk_conditional_analysis(
        subjects, tuple(reversed(scores)), score_clip_set="fixture"
    )

    assert first.low.participants == second.low.participants
    assert first.high.participants == second.high.participants


def test_risk_groups_below_five_are_not_estimable() -> None:
    subjects = subjects_from_errors([1.0] * 8)
    scores = _risk_scores({f"P{index:02d}": float(index) for index in range(1, 9)})

    analysis = build_risk_conditional_analysis(subjects, scores, score_clip_set="fixture")

    assert analysis.low.n_participants == 4
    assert analysis.high.n_participants == 4
    assert analysis.low.size_sufficient is False
    assert analysis.high.size_sufficient is False
    assert analysis.low.targets == ()
    assert analysis.high.targets == ()
    assert analysis.low.size_failure_reason is not None
    assert f"至少 {RISK_GROUP_MIN_PARTICIPANTS}" in analysis.low.size_failure_reason
    assert analysis.size_gate_passed is False


def test_risk_split_marks_only_the_small_group_not_estimable() -> None:
    subjects = subjects_from_errors([1.0] * 9)
    scores = _risk_scores({f"P{index:02d}": float(index) for index in range(1, 10)})

    analysis = build_risk_conditional_analysis(subjects, scores, score_clip_set="fixture")

    assert analysis.low.n_participants == 4
    assert analysis.high.n_participants == 5
    assert analysis.low.size_sufficient is False
    assert analysis.high.size_sufficient is True
    assert analysis.size_gate_passed is False
    assert analysis.high.targets[0].summary.estimable is True


def test_risk_group_intervals_are_hand_computable() -> None:
    subjects = subjects_from_errors([float(value) for value in (0, 1, 2, 3, 4, 10, 11, 12, 13, 14)])
    scores = _risk_scores({f"P{index:02d}": float(index) for index in range(1, 11)})

    analysis = build_risk_conditional_analysis(subjects, scores, score_clip_set="fixture")
    low = analysis.low
    target_80 = low.targets[0]
    target_90 = low.targets[1]

    assert low.size_sufficient is True
    assert target_80.summary.estimable is True
    assert target_80.summary.hits == 4
    assert target_80.summary.coverage == pytest.approx(4 / 5)
    assert target_80.summary.mean_width_steps_min == pytest.approx(7.6)
    assert target_80.summary.median_width_steps_min == 8.0
    assert target_80.summary.min_width_steps_min == 6.0
    assert target_80.summary.max_width_steps_min == 8.0
    assert target_80.n_calibration == 4
    assert target_80.quantile_rank == 4
    assert target_80.not_estimable_reason is None
    assert target_80.intervals[0].width_steps_min == 8.0
    assert target_80.intervals[-1].width_steps_min == 6.0
    assert target_90.summary.estimable is False
    assert target_90.summary.hits is None
    assert target_90.n_calibration == 4
    assert target_90.quantile_rank is None
    assert target_90.not_estimable_reason is not None
    assert "第 5 小" in target_90.not_estimable_reason
    assert all(not row.estimable for row in target_90.intervals)
    assert analysis.high.targets[0].summary.hits == 4


def test_risk_scores_reject_duplicate_predictions() -> None:
    payload = {
        "predictions": [
            _prediction("P01", "P01|a", 1.0),
            _prediction("P01", "P01|a", 2.0),
        ]
    }

    with pytest.raises(StageError):
        risk_scores_from_reliability(payload)


def test_risk_scores_verify_the_expected_clip_universe() -> None:
    payload = {
        "predictions": [
            _prediction("P01", "P01|a", 1.0),
            _prediction("P01", "P01|b", 2.0),
        ]
    }
    expected = {"P01|a": "P01", "P01|b": "P01"}

    scores = risk_scores_from_reliability(payload, expected_clip_participants=expected)

    assert scores[0].n_clips == 2
    with pytest.raises(StageError):
        risk_scores_from_reliability(payload, expected_clip_participants={"P01|a": "P01"})
    with pytest.raises(StageError):
        risk_scores_from_reliability(
            payload,
            expected_clip_participants={"P01|a": "P01", "P01|b": "P02"},
        )


def test_risk_group_minimum_is_part_of_the_frozen_config() -> None:
    config = ConformalCalibrationConfig(risk_group_min_participants=6)

    assert config.risk_group_min_participants == 6
    with pytest.raises(ValueError):
        ConformalCalibrationConfig(risk_group_min_participants=0)


def test_risk_conditional_rejects_mismatched_participants() -> None:
    subjects = subjects_from_errors([1.0] * 5)
    scores = _risk_scores({"P01": 1.0, "P02": 2.0, "P03": 3.0, "P04": 4.0, "P06": 5.0})

    with pytest.raises(StageError):
        build_risk_conditional_analysis(subjects, scores, score_clip_set="fixture")
