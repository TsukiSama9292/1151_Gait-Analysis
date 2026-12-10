from __future__ import annotations

import math

import pytest

from gait_analysis.errors import StageError
from gait_analysis.weights import (
    CrossPredictions,
    FoldResult,
    GeneticRun,
    MeanDifference,
    ModelWeights,
    SearchBudget,
    TripletClip,
    TripletSet,
    WeightExplorationConfig,
    advantage_decision,
    bootstrap_mean_difference,
    genetic_restarts,
    genetic_search,
    jackknife_plus_calibration,
    load_triplet_clips,
    mean_absolute_error_steps_min,
    nested_loo_ga,
    nested_loo_grid,
    out_of_fold_predictions,
    out_of_fold_subjects,
    protocol_is_complete,
    select_best_candidate,
    select_best_genetic_run,
    select_weight_method,
    simplex_grid,
    verify_fold_reproduction,
    weight_design_is_complete,
    weighted_subject_errors,
)

ALL_PARTICIPANTS = tuple(f"P{index:02d}" for index in range(1, 12))


def participant_clips(
    *,
    alphapose: list[float],
    detectron: list[float],
    openpose: list[float],
    reference: float = 100.0,
) -> tuple[TripletClip, ...]:
    return tuple(
        TripletClip(
            clip_key=f"P{index + 1:02d}|clip|1",
            participant_id=f"P{index + 1:02d}",
            cadences_steps_min=(a, d, o),
            reference_cadence_steps_min=reference,
        )
        for index, (a, d, o) in enumerate(zip(alphapose, detectron, openpose, strict=True))
    )


def varying_clips() -> tuple[TripletClip, ...]:
    values = [100.0, 101.0, 99.0, 102.0, 98.0, 101.5, 98.5, 100.5, 99.5, 102.0, 100.0]
    return participant_clips(
        alphapose=values,
        detectron=[value + 1.0 for value in values],
        openpose=[value - 1.0 for value in values],
    )


def constant_cross_predictions(n_participants: int = 11) -> CrossPredictions:
    """A synthetic matrix with a hand-checkable jackknife+ answer.

    Each participant's prediction is the same under every fold model, and the
    held-out residuals are 0, 1, ..., 10. With 11 participants the 80% interval
    keeps ranks 2 and 10 and the 90% interval keeps ranks 1 and 11.
    """

    participants = tuple(f"P{index:02d}" for index in range(1, n_participants + 1))
    residuals = tuple(float(index) for index in range(n_participants))
    predictions = tuple(
        tuple(100.0 + participant_index for _ in range(n_participants))
        for participant_index in range(n_participants)
    )
    references = tuple(
        predictions[index][index] - residuals[index] for index in range(n_participants)
    )
    return CrossPredictions(
        participants=participants,
        fold_participants=participants,
        predictions=predictions,
        residuals=residuals,
        references=references,
        n_clips=tuple(1 for _ in range(n_participants)),
    )


def test_simplex_grid_has_the_frozen_point_counts() -> None:
    coarse = simplex_grid(5)
    fine = simplex_grid(1)

    assert len(coarse) == 231
    assert len(fine) == 5_151
    assert ModelWeights(0.0, 1.0, 0.0) in coarse
    assert ModelWeights(1.0, 0.0, 0.0) in coarse
    assert ModelWeights(0.0, 0.0, 1.0) in coarse
    for weights in coarse:
        assert weights.alphapose >= 0.0
        assert weights.detectron >= 0.0
        assert weights.openpose >= 0.0
        assert math.isclose(sum(weights.as_tuple()), 1.0, abs_tol=1e-12)


def test_model_weights_reject_invalid_vectors() -> None:
    with pytest.raises(ValueError):
        ModelWeights(-0.1, 0.6, 0.5)
    with pytest.raises(ValueError):
        ModelWeights(0.2, 0.2, 0.2)


def test_tie_break_prefers_detectron_then_alphapose() -> None:
    candidates = (
        ModelWeights(1.0, 0.0, 0.0),
        ModelWeights(0.0, 1.0, 0.0),
        ModelWeights(0.0, 0.0, 1.0),
    )
    selected = select_best_candidate([1.0, 1.0, 1.0], candidates)
    assert selected.weights == ModelWeights(0.0, 1.0, 0.0)

    alphapose_tie = (
        ModelWeights(0.4, 0.5, 0.1),
        ModelWeights(0.5, 0.5, 0.0),
    )
    selected = select_best_candidate([1.0, 1.0], alphapose_tie)
    assert selected.weights == ModelWeights(0.5, 0.5, 0.0)


def test_tie_break_does_not_override_a_real_difference() -> None:
    candidates = (
        ModelWeights(0.5, 0.5, 0.0),
        ModelWeights(0.0, 1.0, 0.0),
    )
    selected = select_best_candidate([0.5, 0.6], candidates)
    assert selected.weights == ModelWeights(0.5, 0.5, 0.0)


def test_weighted_subject_errors_match_a_hand_calculation() -> None:
    clips = (
        TripletClip("P1|a", "P1", (100.0, 110.0, 120.0), 100.0),
        TripletClip("P1|b", "P1", (102.0, 112.0, 122.0), 100.0),
        TripletClip("P2|a", "P2", (90.0, 90.0, 90.0), 95.0),
    )
    subjects = weighted_subject_errors(clips, ModelWeights(0.2, 0.5, 0.3))

    assert [row.participant_id for row in subjects] == ["P1", "P2"]
    assert subjects[0].n_clips == 2
    assert subjects[0].estimated_cadence_steps_min == pytest.approx(112.0)
    assert subjects[0].abs_error_steps_min == pytest.approx(12.0)
    assert subjects[1].estimated_cadence_steps_min == pytest.approx(90.0)
    assert subjects[1].abs_error_steps_min == pytest.approx(5.0)
    assert mean_absolute_error_steps_min(subjects) == pytest.approx(8.5)


def test_weighted_subject_errors_reject_an_unknown_participant() -> None:
    clips = (TripletClip("P1|a", "P1", (100.0, 100.0, 100.0), 100.0),)
    with pytest.raises(StageError, match="unknown participants"):
        weighted_subject_errors(
            clips,
            ModelWeights(0.0, 1.0, 0.0),
            participants=["P99"],
        )


def test_select_best_candidate_matches_the_typed_aggregation() -> None:
    clips = participant_clips(
        alphapose=[100.0, 104.0, 96.0, 110.0, 90.0, 101.0, 99.0, 103.0, 97.0, 102.0, 98.0],
        detectron=[101.0, 102.0, 99.0, 105.0, 95.0, 100.0, 100.0, 101.0, 99.0, 101.0, 99.0],
        openpose=[98.0, 108.0, 94.0, 115.0, 85.0, 103.0, 97.0, 105.0, 95.0, 104.0, 96.0],
    )
    candidates = simplex_grid(5)
    selected = select_best_candidate(
        [
            mean_absolute_error_steps_min(weighted_subject_errors(clips, weights))
            for weights in candidates
        ],
        candidates,
    )

    expected = min(
        (
            mean_absolute_error_steps_min(weighted_subject_errors(clips, weights)),
            weights,
        )
        for weights in candidates
    )
    assert selected.weights == expected[1]
    assert selected.train_mean_abs_error_steps_min == pytest.approx(expected[0])


def test_nested_loo_holds_each_participant_out_exactly_once() -> None:
    clips = varying_clips()
    result = nested_loo_grid(clips, simplex_grid(5))

    assert result.method == "grid"
    assert len(result.folds) == 11
    assert {fold.held_out_participant for fold in result.folds} == set(ALL_PARTICIPANTS)
    for fold in result.folds:
        assert fold.held_out_participant not in fold.train_participants
        assert len(fold.train_participants) == 10
        assert fold.seed is None


def test_nested_loo_has_no_test_information_in_the_selected_weights() -> None:
    values = [100.0] * 10 + [130.0]
    clips = participant_clips(
        alphapose=[100.0] * 11,
        detectron=values,
        openpose=values,
    )
    result = nested_loo_grid(
        clips,
        simplex_grid(5),
        participants=ALL_PARTICIPANTS,
    )
    held_out_last = next(fold for fold in result.folds if fold.held_out_participant == "P11")

    assert held_out_last.weights == ModelWeights(0.0, 1.0, 0.0)
    assert held_out_last.test_abs_error_steps_min == pytest.approx(30.0)


def test_duplicate_clip_keys_are_rejected() -> None:
    duplicate = TripletClip("P1|same", "P1", (100.0, 100.0, 100.0), 100.0)
    clips = (duplicate, duplicate)
    with pytest.raises(StageError, match="duplicate clip key"):
        nested_loo_grid(clips, simplex_grid(5))


def test_genetic_search_is_reproducible_and_counts_its_budget() -> None:
    clips = varying_clips()
    config = WeightExplorationConfig(
        ga_population=8,
        ga_generations=4,
        ga_seeds=(7,),
        budget_population=4,
        budget_generations=2,
        budget_seeds=(7,),
        bootstrap_replicates=200,
    )
    first = genetic_search(clips, config, seed=7, population=8, generations=4)
    second = genetic_search(clips, config, seed=7, population=8, generations=4)

    assert first == second
    assert first.evaluations == 8 + 4 * (8 - 2)
    assert math.isclose(sum(first.weights.as_tuple()), 1.0, abs_tol=1e-12)


def test_genetic_restarts_choose_the_best_training_candidate() -> None:
    clips = varying_clips()
    config = WeightExplorationConfig(
        ga_population=8,
        ga_generations=3,
        ga_seeds=(7, 11),
        budget_population=4,
        budget_generations=2,
        budget_seeds=(7,),
        bootstrap_replicates=200,
    )
    result = genetic_restarts(clips, config, seeds=(7, 11), population=8, generations=3)

    assert len(result.runs) == 2
    assert result.selected.train_mean_abs_error_steps_min == min(
        run.train_mean_abs_error_steps_min for run in result.runs
    )
    assert result.selected in result.runs


def test_genetic_restart_tie_break_prefers_detectron_then_alphapose() -> None:
    runs = (
        GeneticRun(
            weights=ModelWeights(1.0, 0.0, 0.0),
            train_mean_abs_error_steps_min=1.0,
            seed=7,
            evaluations=10,
            population=4,
            generations=2,
        ),
        GeneticRun(
            weights=ModelWeights(0.0, 1.0, 0.0),
            train_mean_abs_error_steps_min=1.0,
            seed=11,
            evaluations=10,
            population=4,
            generations=2,
        ),
        GeneticRun(
            weights=ModelWeights(0.4, 0.5, 0.1),
            train_mean_abs_error_steps_min=1.0,
            seed=13,
            evaluations=10,
            population=4,
            generations=2,
        ),
        GeneticRun(
            weights=ModelWeights(0.5, 0.5, 0.0),
            train_mean_abs_error_steps_min=1.0,
            seed=17,
            evaluations=10,
            population=4,
            generations=2,
        ),
    )

    selected = select_best_genetic_run(runs)

    # Detectron maximum comes first; (0, 1, 0) wins despite the AlphaPose-only
    # and mixed vectors having the same training error.
    assert selected.weights == ModelWeights(0.0, 1.0, 0.0)

    alphapose_tie = (
        runs[2],
        runs[3],
    )
    selected = select_best_genetic_run(alphapose_tie)
    # Within equal Detectron weight, AlphaPose maximum wins, so
    # (0.5, 0.5, 0.0) beats (0.4, 0.5, 0.1).
    assert selected.weights == ModelWeights(0.5, 0.5, 0.0)


def test_nested_loo_ga_uses_the_same_folds_as_the_grid() -> None:
    clips = varying_clips()
    config = WeightExplorationConfig(
        ga_population=8,
        ga_generations=3,
        ga_seeds=(7,),
        budget_population=4,
        budget_generations=2,
        budget_seeds=(7,),
        bootstrap_replicates=200,
    )
    result = nested_loo_ga(clips, config, population=8, generations=3, seeds=(7,))
    grid = nested_loo_grid(clips, simplex_grid(20))

    assert len(result.folds) == 11
    assert result.method == "ga"
    assert result.budget is not None
    assert result.budget.evaluations_per_restart == 8 + 3 * (8 - 2)
    assert result.budget.evaluations_per_fold == 8 + 3 * (8 - 2)
    assert [fold.held_out_participant for fold in result.folds] == [
        fold.held_out_participant for fold in grid.folds
    ]
    for fold in result.folds:
        assert fold.held_out_participant not in fold.train_participants

    budget = nested_loo_ga(
        clips,
        config,
        population=config.budget_population,
        generations=config.budget_generations,
        seeds=config.budget_seeds,
    )
    assert [fold.held_out_participant for fold in budget.folds] == [
        fold.held_out_participant for fold in grid.folds
    ]
    assert [fold.train_participants for fold in budget.folds] == [
        fold.train_participants for fold in grid.folds
    ]
    assert budget.budget is not None
    assert budget.budget.evaluations_per_fold == 4 + 2 * (4 - 2)


def test_comparison_uses_the_pre_registered_threshold() -> None:
    config = WeightExplorationConfig(bootstrap_replicates=200)
    strong = bootstrap_mean_difference([2.0] * 11, [1.0] * 11, config)
    tiny = bootstrap_mean_difference([1.01] * 11, [1.0] * 11, config)

    assert strong.mean_difference_steps_min == pytest.approx(1.0)
    assert strong.ci_low_steps_min == pytest.approx(1.0)
    assert strong.ci_high_steps_min == pytest.approx(1.0)
    assert advantage_decision(strong, 0.10) == "exploratory_advantage"
    assert tiny.mean_difference_steps_min == pytest.approx(0.01)
    assert advantage_decision(tiny, 0.10) == "no_clear_difference"


def test_advantage_requires_both_the_threshold_and_a_positive_lower_bound() -> None:
    config = WeightExplorationConfig(bootstrap_replicates=200)
    above_threshold_with_straddling_interval = MeanDifference(
        mean_difference_steps_min=0.20,
        ci_low_steps_min=-0.01,
        ci_high_steps_min=0.40,
        n=11,
        replicates=config.bootstrap_replicates,
        confidence=config.confidence,
    )
    below_threshold_with_positive_interval = MeanDifference(
        mean_difference_steps_min=0.09,
        ci_low_steps_min=0.01,
        ci_high_steps_min=0.18,
        n=11,
        replicates=config.bootstrap_replicates,
        confidence=config.confidence,
    )

    assert (
        advantage_decision(above_threshold_with_straddling_interval, 0.10) == "no_clear_difference"
    )
    assert advantage_decision(below_threshold_with_positive_interval, 0.10) == "no_clear_difference"


def test_jackknife_plus_uses_every_fold_model_and_the_finite_sample_ranks() -> None:
    config = WeightExplorationConfig(bootstrap_replicates=200)
    calibration = jackknife_plus_calibration(constant_cross_predictions(), config)

    eighty, ninety = calibration.targets
    first_eighty = eighty.intervals[0]
    first_ninety = ninety.intervals[0]
    last_eighty = eighty.intervals[-1]

    # Participant P01 sees fold residuals 0..10 under every fold model. At 80%
    # the second-smallest low is 100 - 9 and the tenth-smallest high is 100 + 9.
    assert first_eighty.low_steps_min == pytest.approx(91.0)
    assert first_eighty.high_steps_min == pytest.approx(109.0)
    assert first_eighty.width_steps_min == pytest.approx(18.0)
    assert first_eighty.estimated_cadence_steps_min == pytest.approx(100.0)
    assert first_eighty.abs_error_steps_min == pytest.approx(0.0)
    # At 90% the first and eleventh ranks keep the full residual range.
    assert first_ninety.low_steps_min == pytest.approx(90.0)
    assert first_ninety.high_steps_min == pytest.approx(110.0)
    assert first_ninety.width_steps_min == pytest.approx(20.0)
    # P11's own held-out residual is the largest, but its interval is built from
    # all fold models, not only from its diagonal prediction.
    assert last_eighty.low_steps_min == pytest.approx(101.0)
    assert last_eighty.high_steps_min == pytest.approx(119.0)
    assert eighty.hits == 10
    assert ninety.hits == 11
    assert eighty.mean_width_steps_min == pytest.approx(18.0)
    assert ninety.mean_width_steps_min == pytest.approx(20.0)
    assert "1 − 2α" in eighty.guarantee
    assert eighty.width_bootstrap_degenerate is True
    assert "退化" in eighty.width_bootstrap_note


def test_jackknife_plus_reports_95_percent_as_not_estimable() -> None:
    config = WeightExplorationConfig(
        bootstrap_replicates=200,
        coverage_targets=(0.95,),
    )
    target = jackknife_plus_calibration(constant_cross_predictions(), config).targets[0]

    assert target.estimable is False
    assert target.n_participants == 11
    assert target.intervals == ()
    assert target.hits is None
    assert target.mean_width_steps_min is None
    assert target.width_bootstrap_interval is None
    assert "not estimable" in target.note


def test_jackknife_plus_marks_90_percent_not_estimable_with_eight_participants() -> None:
    config = WeightExplorationConfig(bootstrap_replicates=200)
    calibration = jackknife_plus_calibration(constant_cross_predictions(8), config)
    eighty, ninety = calibration.targets

    assert eighty.estimable is True
    assert ninety.estimable is False
    assert ninety.n_participants == 8
    assert ninety.intervals == ()


def test_out_of_fold_predictions_record_every_fold_model() -> None:
    clips = varying_clips()
    result = nested_loo_grid(clips, simplex_grid(20))
    predictions = out_of_fold_predictions(clips, result.folds)

    assert predictions.participants == ALL_PARTICIPANTS
    assert len(predictions.predictions) == 11
    assert all(len(row) == 11 for row in predictions.predictions)
    ordered_folds = sorted(result.folds, key=lambda fold: fold.held_out_participant)
    for index, fold in enumerate(ordered_folds):
        weighted = sum(
            weight * cadence
            for weight, cadence in zip(
                fold.weights.as_tuple(),
                clips[index].cadences_steps_min,
                strict=True,
            )
        )
        assert predictions.predictions[index][index] == pytest.approx(weighted)
        assert predictions.residuals[index] == pytest.approx(fold.test_abs_error_steps_min)


def test_load_triplet_clips_requires_all_three_models_and_matching_references() -> None:
    fusion = {
        "clips": [
            {
                "clip_key": "P1|a",
                "participant_id": "P1",
                "models": ["Alphapose", "Detectron", "OpenPose"],
                "cadence_steps_min": [100.0, 101.0, 102.0],
            },
            {
                "clip_key": "P1|b",
                "participant_id": "P1",
                "models": ["Alphapose", "Detectron"],
                "cadence_steps_min": [100.0, 101.0],
            },
        ]
    }
    predictions = {
        "predictions": [
            {
                "clip_key": "P1|a",
                "participant_id": "P1",
                "model": model,
                "cadence_steps_min": cadence,
                "reference_cadence_steps_min": 99.5,
            }
            for model, cadence in (
                ("Alphapose", 100.0),
                ("Detectron", 101.0),
                ("OpenPose", 102.0),
            )
        ]
    }
    triplets = load_triplet_clips(fusion, predictions)

    assert triplets.n_clips == 1
    assert triplets.n_unique_clips == 2
    assert triplets.participants == ("P1",)
    assert triplets.excluded_clip_keys == ("P1|b",)
    assert triplets.clips[0].cadences_steps_min == (100.0, 101.0, 102.0)


def test_load_triplet_clips_rejects_a_reference_conflict() -> None:
    fusion = {
        "clips": [
            {
                "clip_key": "P1|a",
                "participant_id": "P1",
                "models": ["Alphapose", "Detectron", "OpenPose"],
                "cadence_steps_min": [100.0, 101.0, 102.0],
            }
        ]
    }
    predictions = {
        "predictions": [
            {
                "clip_key": "P1|a",
                "participant_id": "P1",
                "model": "Alphapose",
                "cadence_steps_min": 100.0,
                "reference_cadence_steps_min": 99.5,
            },
            {
                "clip_key": "P1|a",
                "participant_id": "P1",
                "model": "Detectron",
                "cadence_steps_min": 101.0,
                "reference_cadence_steps_min": 99.5,
            },
            {
                "clip_key": "P1|a",
                "participant_id": "P1",
                "model": "OpenPose",
                "cadence_steps_min": 102.0,
                "reference_cadence_steps_min": 98.5,
            },
        ]
    }
    with pytest.raises(StageError, match="conflicting reference"):
        load_triplet_clips(fusion, predictions)


def test_load_triplet_clips_rejects_a_duplicate_fusion_clip() -> None:
    row = {
        "clip_key": "P1|a",
        "participant_id": "P1",
        "models": ["Alphapose", "Detectron", "OpenPose"],
        "cadence_steps_min": [100.0, 101.0, 102.0],
    }
    predictions = {
        "predictions": [
            {
                "clip_key": "P1|a",
                "participant_id": "P1",
                "model": model,
                "cadence_steps_min": cadence,
                "reference_cadence_steps_min": 99.5,
            }
            for model, cadence in (
                ("Alphapose", 100.0),
                ("Detectron", 101.0),
                ("OpenPose", 102.0),
            )
        ]
    }
    with pytest.raises(StageError, match="duplicate fusion clip key"):
        load_triplet_clips({"clips": [row, dict(row)]}, predictions)


def test_out_of_fold_subjects_cover_each_participant_once() -> None:
    clips = varying_clips()
    result = nested_loo_grid(clips, simplex_grid(5))
    subjects = out_of_fold_subjects(clips, result.folds)

    assert len(subjects) == 11
    expected_order = [
        fold.held_out_participant
        for fold in sorted(result.folds, key=lambda fold: fold.held_out_participant)
    ]
    assert [row.participant_id for row in subjects] == expected_order
    assert all(row.n_clips == 1 for row in subjects)


def test_verify_fold_reproduction_detects_a_tampered_error() -> None:
    clips = participant_clips(
        alphapose=[100.0] * 11,
        detectron=[101.0] * 11,
        openpose=[99.0] * 11,
    )
    result = nested_loo_grid(clips, simplex_grid(5))
    assert verify_fold_reproduction(clips, result.folds).match is True

    tampered = (
        FoldResult(
            held_out_participant=result.folds[0].held_out_participant,
            train_participants=result.folds[0].train_participants,
            weights=result.folds[0].weights,
            train_mean_abs_error_steps_min=(result.folds[0].train_mean_abs_error_steps_min),
            test_abs_error_steps_min=result.folds[0].test_abs_error_steps_min + 1.0,
            seed=result.folds[0].seed,
        ),
        *result.folds[1:],
    )
    check = verify_fold_reproduction(clips, tampered)
    assert check.match is False
    assert check.mismatches


def test_verify_fold_reproduction_detects_a_wrong_training_complement() -> None:
    clips = participant_clips(
        alphapose=[100.0] * 11,
        detectron=[101.0] * 11,
        openpose=[99.0] * 11,
    )
    result = nested_loo_grid(clips, simplex_grid(5))
    first = result.folds[0]
    wrong_train = (first.train_participants[0], *first.train_participants[2:])
    tampered = (
        FoldResult(
            held_out_participant=first.held_out_participant,
            train_participants=wrong_train,
            weights=first.weights,
            train_mean_abs_error_steps_min=first.train_mean_abs_error_steps_min,
            test_abs_error_steps_min=first.test_abs_error_steps_min,
            seed=first.seed,
        ),
        *result.folds[1:],
    )

    check = verify_fold_reproduction(clips, tampered, participants=ALL_PARTICIPANTS)
    assert check.match is False
    assert any("training participants" in row for row in check.mismatches)


def test_triplet_set_requires_every_source_clip_to_be_accounted_for() -> None:
    clips = participant_clips(
        alphapose=[100.0] * 11,
        detectron=[101.0] * 11,
        openpose=[99.0] * 11,
    )
    complete = TripletSet(clips, ALL_PARTICIPANTS, 11)
    assert complete == TripletSet(clips, ALL_PARTICIPANTS, 11)

    with pytest.raises(ValueError, match="either included or excluded"):
        TripletSet(clips[:10], ALL_PARTICIPANTS[:10], 11)
    with pytest.raises(ValueError, match="both included and excluded"):
        TripletSet(
            clips,
            ALL_PARTICIPANTS,
            12,
            excluded_clip_keys=(clips[0].clip_key,),
        )


def test_weight_design_is_complete_requires_the_frozen_counts() -> None:
    clips = participant_clips(
        alphapose=[100.0] * 11,
        detectron=[101.0] * 11,
        openpose=[99.0] * 11,
    )
    config = WeightExplorationConfig(expected_clips=11, expected_unique_clips=11)

    assert weight_design_is_complete(
        TripletSet(clips, ALL_PARTICIPANTS, 11),
        config,
    )
    assert not weight_design_is_complete(
        TripletSet(clips[:10], ALL_PARTICIPANTS[:10], 11, excluded_clip_keys=(clips[10].clip_key,)),
        config,
    )


def test_protocol_is_complete_only_accepts_the_frozen_configuration() -> None:
    frozen = WeightExplorationConfig()
    assert protocol_is_complete(frozen) is True
    assert protocol_is_complete(WeightExplorationConfig(bootstrap_replicates=200)) is False


def test_frozen_protocol_records_the_specified_parameters() -> None:
    config = WeightExplorationConfig()

    assert config.grid_step_percent == 5
    assert config.reference_grid_step_percent == 1
    assert config.ga_population == 40
    assert config.ga_generations == 50
    assert config.ga_tournament_size == 3
    assert config.ga_crossover_rate == 0.9
    assert config.ga_mutation_rate == 0.1
    assert config.ga_mutation_scale == 0.1
    assert config.ga_elitism == 2
    assert config.ga_seeds == (20261205, 20261206, 20261207, 20261208, 20261209)
    assert config.budget_population == 21
    assert config.budget_generations == 11
    assert config.budget_seeds == (20261205,)


def test_select_weight_method_follows_the_primary_comparison_then_the_budget_check() -> None:
    config = WeightExplorationConfig(bootstrap_replicates=200)
    advantage = MeanDifference(0.20, 0.05, 0.40, 11, 200, 0.95)
    no_advantage = MeanDifference(0.05, -0.10, 0.20, 11, 200, 0.95)

    primary_win = select_weight_method(advantage, no_advantage, config)
    assert primary_win.selected_method == "ga"
    assert primary_win.algorithm_claim == "budget_confounded"

    both_win = select_weight_method(advantage, advantage, config)
    assert both_win.selected_method == "ga"
    assert both_win.algorithm_claim == "exploratory_advantage"

    primary_loss = select_weight_method(no_advantage, advantage, config)
    assert primary_loss.selected_method == "grid"
    assert primary_loss.algorithm_claim == "no_clear_difference"
    assert "格子搜尋" in primary_loss.note


def test_search_budget_counts_restarts_and_folds() -> None:
    main = SearchBudget(
        population=40,
        generations=50,
        seeds=(20261205, 20261206, 20261207, 20261208, 20261209),
        elitism=2,
    )
    budget = SearchBudget(
        population=21,
        generations=11,
        seeds=(20261205,),
        elitism=2,
    )

    assert main.evaluations_per_restart == 40 + 50 * (40 - 2)
    assert main.evaluations_per_fold == 5 * (40 + 50 * (40 - 2))
    assert budget.evaluations_per_restart == 21 + 11 * (21 - 2)
    assert budget.evaluations_per_fold == 230
