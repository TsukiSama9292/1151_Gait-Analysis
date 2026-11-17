from __future__ import annotations

import math

import pytest

from gait_analysis.evaluation import (
    CoveragePlan,
    EvaluationConfig,
    FusionClipRecord,
    bootstrap_comparisons,
    bootstrap_methods,
    build_units,
    calibration_report,
    compute_metrics,
    coverage_error_curve,
    evaluate_internal,
    false_confidence_report,
    holm_adjust,
    load_coverage_plan,
    load_fusion_clips,
    paired_wilcoxon,
)
from gait_analysis.reliability import ReliabilityFeatures, ReliabilityPrediction

MODELS = ("Alphapose", "Detectron", "OpenPose")


def make_prediction(
    participant: str,
    clip_key: str,
    model: str,
    cadence: float,
    reference: float,
    *,
    confidence: float | None = 0.6,
    sigma: float = 1.0,
) -> ReliabilityPrediction:
    error = abs(cadence - reference)
    flags = () if confidence is not None else ("confidence_unavailable",)
    return ReliabilityPrediction(
        clip_id=f"{clip_key}-{model}.csv",
        clip_key=clip_key,
        participant_id=participant,
        model=model,
        cadence_steps_min=cadence,
        reference_cadence_steps_min=reference,
        abs_error_steps_min=error,
        target_log_error=math.log(error + 1.0),
        sigma_hat_steps_min=sigma,
        features=ReliabilityFeatures(
            clip_id=f"{clip_key}-{model}.csv",
            clip_key=clip_key,
            participant_id=participant,
            model=model,
            cadence_steps_min=cadence,
            cross_model_deviation_steps_min=0.0,
            ankle_confidence_mean=confidence,
            missing_rate=0.0,
            acf_peak=0.5,
            flags=flags,
        ),
        imputed_features=(),
        flags=flags,
    )


def make_clip(
    participant: str,
    clip_key: str,
    cadences: tuple[float, float, float],
    fused: float,
    *,
    predicted_error: float = 1.0,
    ess: float = 3.0,
    flags: tuple[str, ...] = (),
    models: tuple[str, ...] = MODELS,
) -> FusionClipRecord:
    return FusionClipRecord(
        clip_key=clip_key,
        participant_id=participant,
        models=models,
        cadence_steps_min=cadences,
        fused_cadence_steps_min=fused,
        predicted_error_steps_min=predicted_error,
        ess=ess,
        flags=flags,
    )


def simple_fixture(
    *,
    p2_offset: float = 0.0,
    ess: float = 3.0,
    flags: tuple[str, ...] = (),
) -> tuple[tuple[FusionClipRecord, ...], tuple[ReliabilityPrediction, ...]]:
    references = {"OAW01": 100.0, "OAW02": 110.0, "OAW03": 120.0}
    clips = []
    predictions = []
    for participant, reference in references.items():
        key = f"{participant}|top|front|1"
        cadence = reference + p2_offset
        clips.append(
            make_clip(
                participant,
                key,
                (cadence, cadence, cadence),
                cadence,
                ess=ess,
                flags=flags,
            )
        )
        for model in MODELS:
            predictions.append(make_prediction(participant, key, model, cadence, reference))
    return tuple(clips), tuple(predictions)


def positioning_fixture() -> tuple[tuple[FusionClipRecord, ...], tuple[ReliabilityPrediction, ...]]:
    """P2 beats Median3 but loses Detectron, the D17 positioning scenario."""

    rows = {
        "OAW01": (100.0, (101.0, 100.1, 103.0)),
        "OAW02": (110.0, (111.0, 110.2, 113.0)),
        "OAW03": (120.0, (121.0, 120.1, 123.0)),
    }
    clips = []
    predictions = []
    for participant, (reference, cadences) in rows.items():
        key = f"{participant}|top|front|1"
        fused = reference + 0.5
        clips.append(make_clip(participant, key, cadences, fused))
        for model, cadence in zip(MODELS, cadences, strict=True):
            predictions.append(make_prediction(participant, key, model, cadence, reference))
    return tuple(clips), tuple(predictions)


def small_config(**overrides: object) -> EvaluationConfig:
    values = {
        "expected_participants": 3,
        "expected_complete_case_clips": 3,
        "bootstrap_replicates": 200,
        "calibration_bins": 2,
        "coverage_curve_targets": (0.5,),
    }
    values.update(overrides)
    return EvaluationConfig(**values)


def full_plan(
    keys: tuple[str, ...] = ("OAW01|top|front|1", "OAW02|top|front|1", "OAW03|top|front|1"),
) -> CoveragePlan:
    return CoveragePlan(
        n_clips=3,
        target_retained=3,
        actual_coverage=1.0,
        primary_coverage=1.0,
        coverage_shortfall=False,
        unstable=False,
        primary_presentation="subject_mae",
        retained_clip_keys=keys,
        primary_clip_keys=keys,
        excluded_subjects=(),
        subject_exclusion_fraction=0.0,
    )


def test_build_units_drops_clips_without_all_three_models() -> None:
    complete, predictions = simple_fixture()
    incomplete = make_clip(
        "OAW04",
        "OAW04|top|front|1",
        (100.0, 101.0),
        100.5,
        models=("Alphapose", "OpenPose"),
    )

    units, confidence = build_units((*complete, incomplete), predictions, small_config())

    assert len(units) == 3
    assert "OAW04|top|front|1" not in {unit.clip_key for unit in units}
    assert {code for code, _ in units[0].values} == {
        "B1",
        "B2",
        "B3",
        "B4",
        "B5",
        "B6",
        "P2",
        "Oracle",
    }
    assert confidence.n_complete_case_clips == 3
    assert confidence.n_equal_weight_fallback == 0


def test_confidence_weighted_baseline_uses_raw_confidence_and_equal_fallback() -> None:
    key = "OAW01|top|front|1"
    clip = make_clip("OAW01", key, (100.0, 110.0, 120.0), 110.0)
    predictions = (
        make_prediction("OAW01", key, "Alphapose", 100.0, 100.0, confidence=0.5),
        make_prediction("OAW01", key, "Detectron", 110.0, 100.0, confidence=0.3),
        make_prediction("OAW01", key, "OpenPose", 120.0, 100.0, confidence=0.2),
    )

    units, confidence = build_units(
        (clip,), predictions, small_config(expected_complete_case_clips=1)
    )

    assert units[0].value("B4") == pytest.approx(110.0)
    assert units[0].value("B5") == pytest.approx(110.0)
    assert units[0].value("B6") == pytest.approx(107.0)
    assert confidence.n_equal_weight_fallback == 0

    missing = (
        make_prediction("OAW01", key, "Alphapose", 100.0, 100.0, confidence=0.5),
        make_prediction("OAW01", key, "Detectron", 110.0, 100.0, confidence=None),
        make_prediction("OAW01", key, "OpenPose", 120.0, 100.0, confidence=0.2),
    )
    units, confidence = build_units((clip,), missing, small_config(expected_complete_case_clips=1))

    assert units[0].value("B6") == pytest.approx(110.0)
    assert confidence.n_equal_weight_fallback == 1
    assert confidence.fallback_clip_keys == (key,)

    zero = (
        make_prediction("OAW01", key, "Alphapose", 100.0, 100.0, confidence=0.0),
        make_prediction("OAW01", key, "Detectron", 110.0, 100.0, confidence=0.0),
        make_prediction("OAW01", key, "OpenPose", 120.0, 100.0, confidence=0.0),
    )
    units, confidence = build_units((clip,), zero, small_config(expected_complete_case_clips=1))

    assert units[0].value("B6") == pytest.approx(110.0)
    assert confidence.n_equal_weight_fallback == 1
    assert confidence.fallback_clip_keys == (key,)


def test_oracle_selects_the_closest_model_and_records_the_upper_bound() -> None:
    key = "OAW01|top|front|1"
    clip = make_clip("OAW01", key, (101.0, 104.0, 106.0), 104.0)
    predictions = (
        make_prediction("OAW01", key, "Alphapose", 101.0, 100.0),
        make_prediction("OAW01", key, "Detectron", 104.0, 100.0),
        make_prediction("OAW01", key, "OpenPose", 106.0, 100.0),
    )

    units, _ = build_units((clip,), predictions, small_config(expected_complete_case_clips=1))

    assert units[0].value("Oracle") == pytest.approx(101.0)


def test_subject_metrics_use_the_median_clip_value_and_bland_altman_limits() -> None:
    key_one = "OAW01|top|front|1"
    key_two = "OAW01|top|front|2"
    clips = (
        make_clip("OAW01", key_one, (100.0, 100.0, 100.0), 100.0),
        make_clip("OAW01", key_two, (102.0, 102.0, 102.0), 102.0),
    )
    predictions = tuple(
        make_prediction("OAW01", key, model, cadence, 100.0)
        for key, cadence in ((key_one, 100.0), (key_two, 102.0))
        for model in MODELS
    )
    units, _ = build_units(clips, predictions, small_config())

    metrics = compute_metrics(units, "B5", small_config())

    assert metrics.n_subjects == 1
    assert metrics.n_clips == 2
    assert metrics.subject_errors[0].estimated_cadence_steps_min == pytest.approx(101.0)
    assert metrics.mae_steps_min == pytest.approx(1.0)
    assert metrics.worst_subject_mae_steps_min == pytest.approx(1.0)
    assert metrics.bland_altman_bias_steps_min == pytest.approx(1.0)
    assert metrics.bland_altman_loa_low_steps_min is None


def test_holm_adjust_matches_the_step_down_definition() -> None:
    assert holm_adjust([0.01, 0.04]) == pytest.approx((0.02, 0.04))
    assert holm_adjust([0.01, 0.02, 0.03]) == pytest.approx((0.03, 0.04, 0.04))


def test_paired_wilcoxon_reports_an_exact_two_sided_p_value() -> None:
    units = []
    for index, participant in enumerate(("OAW01", "OAW02", "OAW03", "OAW04")):
        key = f"{participant}|top|front|1"
        delta = float(index + 1)
        cadences = (100.0 - delta, 100.0, 100.0 + delta)
        clips = (make_clip(participant, key, cadences, 100.0 + delta),)
        predictions = tuple(
            make_prediction(participant, key, model, cadence, 100.0)
            for model, cadence in zip(MODELS, cadences, strict=True)
        )
        built, _ = build_units(
            clips,
            predictions,
            small_config(expected_participants=4, expected_complete_case_clips=4),
        )
        units.extend(built)

    result = paired_wilcoxon(units, "P2", "B5")

    assert result.n_pairs == 4
    assert result.n_nonzero == 4
    assert result.p_value == pytest.approx(0.125)
    assert result.rank_biserial == pytest.approx(1.0)


def test_bootstrap_is_deterministic_for_a_fixed_seed() -> None:
    clips, predictions = simple_fixture(p2_offset=0.5)
    units, _ = build_units(clips, predictions, small_config())
    config = small_config(bootstrap_replicates=500, bootstrap_seed=7)

    first = bootstrap_methods(units, ("P2", "B5"), config)
    second = bootstrap_methods(units, ("P2", "B5"), config)
    first_comparisons = bootstrap_comparisons(units, ("P2",), ("B5", "B3"), config)
    second_comparisons = bootstrap_comparisons(units, ("P2",), ("B5", "B3"), config)

    assert first == second
    assert first[0].mae_steps_min.n_valid == 500
    assert first_comparisons == second_comparisons
    assert {(row.method, row.reference_method) for row in first_comparisons} == {
        ("P2", "B5"),
        ("P2", "B3"),
    }


def test_bootstrap_comparisons_report_both_preregistered_references() -> None:
    clips, predictions = positioning_fixture()
    units, _ = build_units(clips, predictions, small_config())
    config = small_config(bootstrap_replicates=200, bootstrap_seed=7)

    comparisons = {
        (row.method, row.reference_method): row
        for row in bootstrap_comparisons(units, ("P2",), ("B5", "B3"), config)
    }

    assert comparisons[("P2", "B5")].mae_difference_steps_min.estimate == pytest.approx(-0.5)
    assert comparisons[("P2", "B3")].mae_difference_steps_min.estimate == pytest.approx(
        0.5 - (0.1 + 0.2 + 0.1) / 3.0
    )


def test_false_confidence_reports_numerator_denominator_and_rate() -> None:
    clips = []
    predictions = []
    for index, participant in enumerate(("OAW01", "OAW02", "OAW03", "OAW04")):
        key = f"{participant}|top|front|1"
        error = 6.0 if index < 2 else 1.0
        cadence = 100.0 + error
        flags = ("common_mode_risk",) if index == 1 else ()
        clips.append(
            make_clip(
                participant,
                key,
                (cadence, cadence, cadence),
                cadence,
                flags=flags,
            )
        )
        predictions.extend(
            make_prediction(participant, key, model, cadence, 100.0) for model in MODELS
        )
    units, _ = build_units(
        tuple(clips),
        tuple(predictions),
        small_config(expected_participants=4, expected_complete_case_clips=4),
    )

    report = false_confidence_report(units, small_config())

    assert report.denominator_clips == 2
    assert report.numerator_clips == 1
    assert report.rate == pytest.approx(0.5)
    assert len(report.denominator_clip_keys) == 2


def test_coverage_curve_target_is_a_fraction_of_the_universe() -> None:
    clips = []
    predictions = []
    for subject_index in range(5):
        participant = f"OAW0{subject_index + 1}"
        reference = 100.0 + 10.0 * subject_index
        for clip_index in range(2):
            key = f"{participant}|top|front|{clip_index + 1}"
            cadence = reference + 0.5
            clips.append(
                make_clip(
                    participant,
                    key,
                    (cadence, cadence, cadence),
                    cadence,
                    predicted_error=float(subject_index * 2 + clip_index),
                )
            )
            predictions.extend(
                make_prediction(participant, key, model, cadence, reference) for model in MODELS
            )

    config = small_config(
        expected_participants=5,
        expected_complete_case_clips=10,
        coverage_curve_targets=(0.4,),
    )
    units, _ = build_units(tuple(clips), tuple(predictions), config)

    curve = coverage_error_curve(units, units, (), config)

    assert curve.universe_n_clips == 10
    assert curve.universe_n_subjects == 5
    ranked = [point for point in curve.points if point.kind == "ranked"]
    assert len(ranked) == 1
    assert ranked[0].coverage == pytest.approx(0.4)
    assert ranked[0].n_clips == 4


def test_calibration_report_keeps_prediction_and_within_subject_views() -> None:
    predictions = []
    for index, (sigma, error) in enumerate([(0.5, 0.5), (1.0, 1.0), (2.0, 2.0), (4.0, 4.0)]):
        participant = f"OAW0{index + 1}"
        key = f"{participant}|top|front|1"
        cadence = 100.0 + error
        predictions.append(
            make_prediction(participant, key, "Alphapose", cadence, 100.0, sigma=sigma)
        )

    report = calibration_report(predictions, small_config())

    assert report.n_predictions == 4
    assert report.n_participants == 4
    assert report.overall_spearman == pytest.approx(1.0)
    assert report.subject_clustered_overall.n_valid > 0
    assert len(report.bins) == 2
    assert sum(row.n for row in report.bins) == 4


def test_evaluate_internal_removes_excluded_subjects_from_primary_metrics() -> None:
    clips, predictions = simple_fixture(p2_offset=0.25)
    plan = CoveragePlan(
        n_clips=3,
        target_retained=3,
        actual_coverage=1.0,
        primary_coverage=2.0 / 3.0,
        coverage_shortfall=False,
        unstable=True,
        primary_presentation="coverage_error_curve",
        retained_clip_keys=("OAW01|top|front|1", "OAW02|top|front|1"),
        primary_clip_keys=("OAW01|top|front|1", "OAW02|top|front|1"),
        excluded_subjects=("OAW03",),
        subject_exclusion_fraction=1.0 / 3.0,
    )

    report = evaluate_internal(clips, plan, predictions, "run", small_config())

    p2 = next(row for row in report.coverage_80 if row.method == "P2")
    assert p2.n_subjects == 2
    assert {row.participant_id for row in p2.subject_errors} == {"OAW01", "OAW02"}
    primary_subjects = {row.participant_id for row in p2.subject_errors}
    for row in report.coverage_80:
        assert row.n_clips == 2
        assert row.n_subjects == 2
        assert {error.participant_id for error in row.subject_errors} == primary_subjects
    assert "Oracle" not in {row.method for row in report.coverage_80}
    assert report.coverage_80_unstable is True
    assert report.primary_presentation == "coverage_error_curve"
    assert report.coverage_plan.excluded_subjects == ("OAW03",)


def test_coverage_shortfall_marks_selective_gates_not_estimable() -> None:
    clips, predictions = simple_fixture(p2_offset=0.25)
    plan = CoveragePlan(
        n_clips=3,
        target_retained=2,
        actual_coverage=2.0 / 3.0,
        primary_coverage=2.0 / 3.0,
        coverage_shortfall=True,
        unstable=True,
        primary_presentation="coverage_error_curve",
        retained_clip_keys=("OAW01|top|front|1", "OAW02|top|front|1"),
        primary_clip_keys=("OAW01|top|front|1", "OAW02|top|front|1"),
        excluded_subjects=(),
        subject_exclusion_fraction=0.0,
    )

    report = evaluate_internal(clips, plan, predictions, "run", small_config())

    gates = {row.gate: row for row in report.gates}
    assert set(gates) == {"G1", "G2", "G3", "G4", "S1", "S2"}
    for gate in ("G2", "S1", "S2"):
        assert gates[gate].status == "not_estimable"
        assert gates[gate].value is None
        assert gates[gate].reason is not None
    assert gates["G1"].value is not None
    assert report.coverage_80_available is False
    assert report.coverage_80_reason is not None
    assert report.coverage_80_unstable is True
    assert report.decision.code == "fusion_effective_selective_not_estimable"
    assert "not supported" not in report.decision.conclusion


def test_a_failed_gate_is_kept_in_the_result() -> None:
    clips, predictions = simple_fixture(p2_offset=4.0)
    report = evaluate_internal(clips, full_plan(), predictions, "run", small_config())

    gates = {row.gate: row for row in report.gates}
    assert gates["G1"].status == "fail"
    assert gates["G1"].value == pytest.approx(4.0)
    assert gates["G1"].threshold == pytest.approx(1.20)
    assert gates["G3"].status == "not_estimable"
    assert len(report.gates) == 6
    assert all(row.reject_after_holm is False for row in report.comparisons_100)
    assert all(row.p_value_holm is not None for row in report.comparisons_100)


def test_g3_keeps_a_one_clip_denominator_and_marks_fail() -> None:
    wrong_key = "OAW01|top|front|1"
    right_key = "OAW02|top|front|1"
    clips = (
        make_clip("OAW01", wrong_key, (106.0, 106.0, 106.0), 106.0),
        make_clip("OAW02", right_key, (101.0, 101.0, 101.0), 101.0),
    )
    predictions = tuple(
        make_prediction(participant, key, model, cadence, reference)
        for participant, key, cadence, reference in (
            ("OAW01", wrong_key, 106.0, 100.0),
            ("OAW02", right_key, 101.0, 100.0),
        )
        for model in MODELS
    )
    plan = CoveragePlan(
        n_clips=2,
        target_retained=2,
        actual_coverage=1.0,
        primary_coverage=1.0,
        coverage_shortfall=False,
        unstable=False,
        primary_presentation="subject_mae",
        retained_clip_keys=(wrong_key, right_key),
        primary_clip_keys=(wrong_key, right_key),
        excluded_subjects=(),
        subject_exclusion_fraction=0.0,
    )
    config = small_config(expected_participants=2, expected_complete_case_clips=2)

    report = evaluate_internal(clips, plan, predictions, "run", config)

    gate = next(row for row in report.gates if row.gate == "G3")
    assert report.false_confidence.denominator_clips == 1
    assert report.false_confidence.numerator_clips == 1
    assert gate.status == "fail"
    assert gate.value == pytest.approx(1.0)
    assert gate.n == 1


def test_head_to_head_records_the_d17_positioning() -> None:
    clips, predictions = positioning_fixture()
    report = evaluate_internal(clips, full_plan(), predictions, "run", small_config())

    rows = {row.reference_method: row for row in report.head_to_head}
    assert rows["B5"].verdict == "better"
    assert rows["B5"].wins == 3
    assert rows["B5"].mae_difference_steps_min == pytest.approx(-0.5)
    assert rows["B3"].verdict == "worse"
    assert rows["B3"].losses == 3
    assert report.decision.positioning_code == "p2_beats_median3_loses_detectron"
    assert "Detectron" in report.decision.positioning_note


def test_load_fusion_and_coverage_payload_round_trip() -> None:
    clip = make_clip("OAW01", "OAW01|top|front|1", (100.0, 101.0, 102.0), 101.0)
    payload = {
        "clips": [
            {
                "clip_key": clip.clip_key,
                "participant_id": clip.participant_id,
                "models": list(clip.models),
                "cadence_steps_min": list(clip.cadence_steps_min),
                "fused_cadence_steps_min": clip.fused_cadence_steps_min,
                "predicted_error_steps_min": clip.predicted_error_steps_min,
                "ess": clip.ess,
                "flags": list(clip.flags),
            }
        ],
        "coverage_80": {
            "n_clips": 3,
            "target_retained": 2,
            "actual_coverage": 2.0 / 3.0,
            "primary_coverage": 2.0 / 3.0,
            "coverage_shortfall": True,
            "unstable": True,
            "primary_presentation": "coverage_error_curve",
            "retained_clip_keys": ["OAW01|top|front|1", "OAW02|top|front|1"],
            "primary_clip_keys": ["OAW01|top|front|1"],
            "excluded_subjects": [],
            "subject_exclusion_fraction": 0.0,
        },
    }

    loaded_clips = load_fusion_clips(payload)
    loaded_plan = load_coverage_plan(payload)

    assert loaded_clips[0].clip_key == clip.clip_key
    assert loaded_plan.target_retained == 2
    assert loaded_plan.coverage_shortfall is True
    assert loaded_plan.primary_presentation == "coverage_error_curve"
