from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from gait_fixtures import make_clip as clip

from gait_analysis.errors import StageError
from gait_analysis.reliability import (
    FEATURE_FLAGS,
    ReliabilityConfig,
    ReliabilityFeatures,
    build_features,
    clustered_spearman_interval,
    evaluate,
    fit_predict,
    fit_ridge,
    loso_folds,
    loso_predict,
    spearman,
    within_subject_spearman,
)


def with_diagnostics(
    base,
    *,
    left_conf: float | None = 0.9,
    right_conf: float | None = 0.9,
    left_invalid: float = 0.0,
    right_invalid: float = 0.0,
):
    return replace(
        base,
        features=replace(
            base.features,
            left_conf_mean=left_conf,
            right_conf_mean=right_conf,
            left_invalid_source_frac=left_invalid,
            right_invalid_source_frac=right_invalid,
        ),
    )


def row(
    participant_id: str,
    model: str,
    cadence: float,
    *,
    clip_id: str | None = None,
    cross_model: float | None = 1.0,
    confidence: float | None = 0.9,
    missing_rate: float = 0.0,
    acf_peak: float | None = 0.5,
    flags: tuple[str, ...] = (),
) -> ReliabilityFeatures:
    return ReliabilityFeatures(
        clip_id=clip_id or f"{participant_id}-{model}.csv",
        clip_key=f"{participant_id}|top|front|1",
        participant_id=participant_id,
        model=model,
        cadence_steps_min=cadence,
        cross_model_deviation_steps_min=cross_model,
        ankle_confidence_mean=confidence,
        missing_rate=missing_rate,
        acf_peak=acf_peak,
        flags=flags,
    )


def test_cross_model_deviation_uses_the_other_models_median() -> None:
    clips = [
        clip(model="Alphapose", trial=1, cadence=100.0),
        clip(model="Detectron", trial=1, cadence=110.0),
        clip(model="OpenPose", trial=1, cadence=130.0),
    ]

    rows = {item.model: item for item in build_features(clips)}

    assert rows["Alphapose"].cross_model_deviation_steps_min == pytest.approx(20.0)
    assert rows["Detectron"].cross_model_deviation_steps_min == pytest.approx(5.0)
    assert rows["OpenPose"].cross_model_deviation_steps_min == pytest.approx(25.0)


def test_single_model_and_missing_confidence_are_flagged() -> None:
    single = with_diagnostics(
        clip(model="Alphapose", trial=1),
        left_conf=None,
        right_conf=None,
    )
    complete = clip(model="Alphapose", trial=2)

    rows = {item.clip_id: item for item in build_features([single, complete])}

    assert rows[single.clip_id].cross_model_deviation_steps_min is None
    assert rows[single.clip_id].ankle_confidence_mean is None
    assert rows[single.clip_id].flags == ("single_model", "confidence_unavailable")
    assert rows[complete.clip_id].cross_model_deviation_steps_min is None
    assert rows[complete.clip_id].ankle_confidence_mean == pytest.approx(0.9)


def test_missing_rate_is_the_mean_of_both_sides() -> None:
    row_with_gaps = with_diagnostics(clip(), left_invalid=0.1, right_invalid=0.3)

    features = build_features([row_with_gaps])[0]

    assert features.missing_rate == pytest.approx(0.2)


def test_one_sided_confidence_is_flagged_instead_of_averaged() -> None:
    base = clip()
    partial = replace(
        base,
        features=replace(
            base.features,
            right_confidence_available=False,
            right_conf_mean=None,
        ),
    )

    features = build_features([partial])[0]

    assert features.ankle_confidence_mean is None
    assert "confidence_unavailable" in features.flags


def test_ridge_rejects_non_finite_training_values() -> None:
    features = np.array([[0.0, 1.0], [np.nan, 2.0]])
    targets = np.array([1.0, 2.0])

    with pytest.raises(StageError) as excinfo:
        fit_ridge(features, targets, alpha=1.0)

    assert excinfo.value.stage == "reliability"


def test_rejected_clips_do_not_enter_the_feature_table() -> None:
    rejected = clip(status="no_periodicity", cadence=None)

    assert build_features([rejected]) == []


def test_ridge_closed_form_matches_normal_equations() -> None:
    rng = np.random.default_rng(20261117)
    features = rng.normal(size=(40, 4))
    targets = features @ np.array([0.5, -1.0, 2.0, 0.1]) + 3.0

    model = fit_ridge(features, targets, alpha=1.0)

    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    standardised = (features - mean) / scale
    expected = np.linalg.solve(
        standardised.T @ standardised + np.eye(4),
        standardised.T @ (targets - targets.mean()),
    )
    np.testing.assert_allclose(model.coefficients, expected, atol=1e-6)
    np.testing.assert_allclose(
        model.predict(features),
        standardised @ expected + targets.mean(),
        atol=1e-6,
    )


def test_standardised_coefficient_direction_follows_the_target() -> None:
    features = np.array([[0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [3.0, 1.0], [4.0, 1.0]], dtype=float)
    targets = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

    model = fit_ridge(features, targets, alpha=1.0)

    assert model.coefficients[0] > 0.0
    assert model.coefficients[1] == pytest.approx(0.0)
    assert model.feature_scale[1] == pytest.approx(1.0)


def test_fit_predict_matches_a_manual_train_only_ridge_fit() -> None:
    train = [
        row("OAW01", "Alphapose", 100.0, cross_model=0.2, confidence=0.9, acf_peak=0.6),
        row("OAW02", "Alphapose", 110.0, cross_model=1.0, confidence=0.6, acf_peak=0.4),
        row("OAW04", "Alphapose", 130.0, cross_model=3.0, confidence=0.3, acf_peak=0.2),
    ]
    test = [
        row("OAW03", "Alphapose", 120.0, cross_model=2.0, confidence=0.7, acf_peak=0.5),
        row("OAW05", "Alphapose", 90.0, cross_model=0.5, confidence=0.8, acf_peak=0.7),
    ]
    reference = {
        "OAW01": 99.0,
        "OAW02": 108.0,
        "OAW03": 121.0,
        "OAW04": 129.0,
        "OAW05": 91.0,
    }
    config = ReliabilityConfig()

    predictions = fit_predict(train, test, reference, config)

    x_train = np.asarray([item.as_feature_vector() for item in train], dtype=float)
    y_train = np.asarray(
        [
            math.log(abs(item.cadence_steps_min - reference[item.participant_id]) + 1.0)
            for item in train
        ],
        dtype=float,
    )
    x_test = np.asarray([item.as_feature_vector() for item in test], dtype=float)
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale = np.where(scale > 0.0, scale, 1.0)
    standardised = (x_train - mean) / scale
    coefficients = np.linalg.solve(
        standardised.T @ standardised + config.ridge_alpha * np.eye(standardised.shape[1]),
        standardised.T @ (y_train - y_train.mean()),
    )
    expected_sigma = np.maximum(
        np.exp(((x_test - mean) / scale) @ coefficients + y_train.mean()) - 1.0,
        0.0,
    )

    assert [item.participant_id for item in predictions] == ["OAW03", "OAW05"]
    np.testing.assert_allclose(
        [item.sigma_hat_steps_min for item in predictions],
        expected_sigma,
        atol=1e-9,
    )
    for item in predictions:
        assert item.abs_error_steps_min == pytest.approx(
            abs(item.cadence_steps_min - reference[item.participant_id])
        )


def test_reference_lookup_prefers_clip_key_over_participant() -> None:
    train = [
        row("OAW01", "Alphapose", 100.0),
        row("OAW02", "Alphapose", 110.0),
    ]
    test_row = row("OAW03", "Alphapose", 120.0)
    reference = {
        "OAW01": 100.0,
        "OAW02": 110.0,
        "OAW03": 999.0,
        test_row.clip_key: 120.0,
    }

    predictions = fit_predict(train, [test_row], reference, ReliabilityConfig())

    assert predictions[0].reference_cadence_steps_min == 120.0


def test_fit_predict_rejects_training_rows_from_the_test_participant() -> None:
    train = [row("OAW01", "Alphapose", 100.0)]
    test = [row("OAW01", "Detectron", 101.0)]

    with pytest.raises(StageError) as excinfo:
        fit_predict(train, test, {"OAW01": 100.0}, ReliabilityConfig())

    assert excinfo.value.stage == "reliability"


def test_loso_folds_never_share_a_participant() -> None:
    rows = [
        row("OAW01", "Alphapose", 100.0),
        row("OAW01", "Detectron", 101.0),
        row("OAW02", "Alphapose", 110.0),
        row("OAW03", "Alphapose", 120.0),
    ]

    folds = loso_folds(rows)

    assert [fold.test_participant_id for fold in folds] == ["OAW01", "OAW02", "OAW03"]
    for fold in folds:
        train_participants = {rows[index].participant_id for index in fold.train_indices}
        assert fold.test_participant_id not in train_participants
        assert {rows[index].participant_id for index in fold.test_indices} == {
            fold.test_participant_id
        }
        assert set(fold.train_indices) | set(fold.test_indices) == set(range(len(rows)))


def test_loso_predictions_are_non_negative_and_keep_the_test_rows() -> None:
    rows = [
        row("OAW01", "Alphapose", 100.0, cross_model=0.1, confidence=0.9, acf_peak=0.6),
        row("OAW01", "Detectron", 102.0, cross_model=0.2, confidence=0.8, acf_peak=0.5),
        row("OAW02", "Alphapose", 110.0, cross_model=5.0, confidence=0.2, acf_peak=0.2),
        row("OAW02", "Detectron", 112.0, cross_model=5.0, confidence=0.2, acf_peak=0.2),
        row("OAW03", "Alphapose", 120.0, cross_model=0.0, confidence=0.95, acf_peak=0.7),
    ]
    reference = {"OAW01": 101.0, "OAW02": 104.0, "OAW03": 120.0}

    predictions = loso_predict(rows, reference, ReliabilityConfig())

    assert len(predictions) == len(rows)
    assert {item.clip_id for item in predictions} == {item.clip_id for item in rows}
    assert all(item.sigma_hat_steps_min >= 0.0 for item in predictions)
    for item in predictions:
        assert item.abs_error_steps_min == pytest.approx(
            abs(item.cadence_steps_min - reference[item.participant_id])
        )
        assert item.features.clip_id == item.clip_id
        assert item.imputed_features == ()


def test_missing_test_features_use_the_training_median() -> None:
    train = [
        row("OAW01", "Alphapose", 100.0, confidence=0.2),
        row("OAW02", "Alphapose", 110.0, confidence=0.4),
        row("OAW04", "Alphapose", 130.0, confidence=0.9),
    ]
    missing = row("OAW03", "Alphapose", 120.0, confidence=None, flags=("confidence_unavailable",))
    median_observed = replace(missing, ankle_confidence_mean=0.4, flags=())
    mean_observed = replace(missing, ankle_confidence_mean=0.5, flags=())
    reference = {"OAW01": 91.0, "OAW02": 106.0, "OAW03": 121.0, "OAW04": 129.9}

    imputed = loso_predict([*train, missing], reference, ReliabilityConfig())
    median_run = loso_predict([*train, median_observed], reference, ReliabilityConfig())
    mean_run = loso_predict([*train, mean_observed], reference, ReliabilityConfig())

    def test_row(predictions):
        return next(item for item in predictions if item.participant_id == "OAW03")

    imputed_row = test_row(imputed)
    assert imputed_row.imputed_features == ("ankle_confidence_mean",)
    assert imputed_row.features.ankle_confidence_mean is None
    assert imputed_row.sigma_hat_steps_min == pytest.approx(
        test_row(median_run).sigma_hat_steps_min
    )
    assert imputed_row.sigma_hat_steps_min != pytest.approx(test_row(mean_run).sigma_hat_steps_min)


def test_spearman_reports_none_for_constant_or_short_input() -> None:
    assert spearman(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)
    assert spearman(np.array([1.0, 2.0, 3.0]), np.array([3.0, 2.0, 1.0])) == pytest.approx(-1.0)
    assert spearman(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])) is None
    assert spearman(np.array([1.0]), np.array([1.0])) is None


def test_within_subject_spearman_removes_between_subject_offsets() -> None:
    sigma = np.array([1.0, 2.0, 3.0, 10.0, 11.0, 12.0])
    errors = np.array([3.0, 4.0, 5.0, 0.0, 1.0, 2.0])
    participants = np.array(["A", "A", "A", "B", "B", "B"])

    assert spearman(sigma, errors) < 0.5
    assert within_subject_spearman(sigma, errors, participants) == pytest.approx(1.0)


def test_clustered_spearman_needs_two_valid_replicates_for_an_interval() -> None:
    class Config:
        bootstrap_replicates = 1
        bootstrap_seed = 1
        bootstrap_confidence = 0.95

    interval = clustered_spearman_interval(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array(["A", "A", "B", "B"]),
        Config(),
        within_subject=False,
    )

    assert interval.estimate == pytest.approx(1.0)
    assert interval.ci_low is None
    assert interval.ci_high is None
    assert interval.n_valid <= 1


def test_evaluate_records_flag_counts_and_g4_status() -> None:
    rows = [
        row("OAW01", "Alphapose", 100.0, confidence=0.9, acf_peak=0.6),
        row("OAW01", "Detectron", 102.0, confidence=0.8, acf_peak=0.5),
        row(
            "OAW02",
            "Alphapose",
            110.0,
            confidence=None,
            acf_peak=0.2,
            flags=("confidence_unavailable",),
        ),
        row("OAW02", "Detectron", 112.0, confidence=0.2, acf_peak=0.2),
        row("OAW03", "Alphapose", 120.0, confidence=0.95, acf_peak=0.7),
    ]
    reference = {"OAW01": 101.0, "OAW02": 104.0, "OAW03": 120.0}

    report = evaluate(rows, reference, run_id="run", config=ReliabilityConfig())

    assert report.run_id == "run"
    assert report.n_predictions == 5
    assert report.n_participants == 3
    assert report.n_clips == 3
    assert set(report.flag_counts) == set(FEATURE_FLAGS)
    assert report.flag_counts["confidence_unavailable"] == 1
    assert all(math.isfinite(item.reference_cadence_steps_min) for item in report.predictions)
