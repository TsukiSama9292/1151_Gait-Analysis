from __future__ import annotations

from dataclasses import asdict, replace

import pytest

from gait_analysis.errors import StageError
from gait_analysis.evaluation import METHOD_CODES, EvaluationConfig, EvaluationUnit
from gait_analysis.stratified import (
    CAMERA_POSITIONS,
    WALKING_DIRECTIONS,
    StratifiedReport,
    compare_overall_to_internal,
    stratify_units,
)


def make_unit(
    participant: str,
    camera: str,
    direction: str,
    trial: int,
    reference: float,
    *,
    b1_error: float = 0.0,
    b3_error: float = 0.0,
) -> EvaluationUnit:
    errors = {code: 0.0 for code in METHOD_CODES}
    errors["B1"] = b1_error
    errors["B3"] = b3_error
    errors["Oracle"] = min(errors.values())
    values = tuple((code, reference + errors[code]) for code in METHOD_CODES)
    return EvaluationUnit(
        clip_key=f"{participant}|{camera}|{direction}|{trial}",
        participant_id=participant,
        reference_cadence_steps_min=reference,
        values=values,
        predicted_error_steps_min=1.0,
        ess=3.0,
        flags=(),
    )


def small_config(**overrides: object) -> EvaluationConfig:
    values = {
        "bootstrap_replicates": 200,
        "calibration_bins": 2,
        "coverage_curve_targets": (0.5,),
    }
    values.update(overrides)
    return EvaluationConfig(**values)


def four_cell_units() -> tuple[EvaluationUnit, ...]:
    units: list[EvaluationUnit] = []
    for participant_index, participant in enumerate(("OAW01", "OAW02")):
        for camera_index, camera in enumerate(CAMERA_POSITIONS):
            for direction_index, direction in enumerate(WALKING_DIRECTIONS):
                error = 1.0 + participant_index + camera_index + direction_index
                units.append(
                    make_unit(
                        participant,
                        camera,
                        direction,
                        1,
                        100.0 + participant_index,
                        b1_error=error,
                    )
                )
    return tuple(units)


def test_stratification_reports_every_cell_and_marginal() -> None:
    report = stratify_units(four_cell_units(), small_config())

    assert len(report.cells) == 4
    assert len(report.camera_marginals) == 2
    assert len(report.direction_marginals) == 2
    assert report.overall.n_clips == 8
    assert report.overall.n_participants == 2
    assert report.missing_cells == ()
    top = next(row for row in report.camera_marginals if row.cell_id == "camera=top")
    assert top.n_clips == 4
    assert top.n_participants == 2
    front = next(row for row in report.direction_marginals if row.cell_id == "direction=front")
    assert front.n_clips == 4


def test_cell_mae_is_computed_inside_the_cell() -> None:
    report = stratify_units(four_cell_units(), small_config())

    top_front = next(row for row in report.cells if row.cell_id == "topxfront")
    b1 = top_front.method("B1")
    assert b1.n_clips == 2
    assert b1.n_participants == 2
    assert b1.mae_steps_min == pytest.approx(1.5)
    assert b1.mae_ci_low_steps_min is not None
    assert b1.mae_ci_low_steps_min <= b1.mae_steps_min <= b1.mae_ci_high_steps_min  # type: ignore[operator]
    bottom_back = next(row for row in report.cells if row.cell_id == "bottomxback")
    assert bottom_back.method("B1").mae_steps_min == pytest.approx(3.5)


def test_marginals_recompute_the_participant_median_inside_the_marginal() -> None:
    report = stratify_units(four_cell_units(), small_config())

    top = next(row for row in report.camera_marginals if row.cell_id == "camera=top")
    front = next(row for row in report.direction_marginals if row.cell_id == "direction=front")
    assert top.method("B1").mae_steps_min == pytest.approx(2.0)
    assert top.method("B1").worst_subject_mae_steps_min == pytest.approx(2.5)
    assert front.method("B1").mae_steps_min == pytest.approx(2.0)
    assert front.method("B1").worst_subject_mae_steps_min == pytest.approx(2.5)


def test_empty_cell_is_none_with_a_reason_not_zero() -> None:
    units = tuple(unit for unit in four_cell_units() if "|bottom|back|" not in unit.clip_key)

    report = stratify_units(units, small_config())

    empty = next(row for row in report.cells if row.cell_id == "bottomxback")
    assert empty.n_clips == 0
    assert empty.n_participants == 0
    assert report.missing_cells == ("bottomxback",)
    for row in empty.methods:
        assert row.status == "not_estimable"
        assert row.reason == "no_clips"
        assert row.mae_steps_min is None
        assert row.mae_ci_low_steps_min is None
        assert row.mae_ci_high_steps_min is None
        assert row.worst_subject_mae_steps_min is None


def test_participant_median_does_not_inflate_the_clip_count() -> None:
    units = (
        make_unit("OAW01", "top", "front", 1, 100.0, b1_error=0.0),
        make_unit("OAW01", "top", "front", 2, 100.0, b1_error=20.0),
        make_unit("OAW02", "top", "front", 1, 100.0, b1_error=2.0),
        make_unit("OAW02", "bottom", "back", 1, 100.0, b1_error=0.0),
    )

    report = stratify_units(units, small_config())

    top_front = next(row for row in report.cells if row.cell_id == "topxfront")
    b1 = top_front.method("B1")
    assert b1.n_clips == 3
    assert b1.n_participants == 2
    # Participant medians are 110 and 102, so the errors are 10 and 2.
    assert b1.mae_steps_min == pytest.approx(6.0)


def test_single_participant_cell_is_descriptive_without_an_interval() -> None:
    units = (
        make_unit("OAW01", "top", "front", 1, 100.0, b1_error=2.0),
        make_unit("OAW02", "top", "front", 1, 100.0, b1_error=0.0),
        make_unit("OAW01", "bottom", "back", 1, 100.0, b1_error=4.0),
    )

    report = stratify_units(units, small_config())

    bottom_back = next(row for row in report.cells if row.cell_id == "bottomxback")
    b1 = bottom_back.method("B1")
    assert b1.status == "descriptive"
    assert b1.reason == "fewer_than_two_participants"
    assert b1.mae_steps_min == pytest.approx(4.0)
    assert b1.mae_ci_low_steps_min is None
    assert b1.mae_ci_high_steps_min is None
    assert report.estimable is False


def test_bootstrap_clusters_by_participant_not_by_clip() -> None:
    one_clip_per_participant = (
        make_unit("OAW01", "top", "front", 1, 100.0, b1_error=1.0),
        make_unit("OAW02", "top", "front", 1, 100.0, b1_error=2.0),
        make_unit("OAW03", "top", "front", 1, 100.0, b1_error=4.0),
    )
    repeated_clips = one_clip_per_participant + tuple(
        make_unit("OAW01", "top", "front", trial, 100.0, b1_error=1.0) for trial in range(2, 7)
    )

    single = stratify_units(one_clip_per_participant, small_config())
    repeated = stratify_units(repeated_clips, small_config())
    single_b1 = single.cells[0].method("B1")
    repeated_b1 = repeated.cells[0].method("B1")

    assert repeated_b1.n_clips == 8
    assert repeated_b1.n_participants == 3
    assert repeated_b1.mae_steps_min == pytest.approx(single_b1.mae_steps_min)
    assert repeated_b1.mae_ci_low_steps_min == pytest.approx(single_b1.mae_ci_low_steps_min)
    assert repeated_b1.mae_ci_high_steps_min == pytest.approx(single_b1.mae_ci_high_steps_min)


def test_fixed_seed_makes_cell_intervals_reproducible() -> None:
    first = stratify_units(four_cell_units(), small_config())
    second = stratify_units(four_cell_units(), small_config())

    for first_cell, second_cell in zip(first.cells, second.cells, strict=True):
        for first_row, second_row in zip(first_cell.methods, second_cell.methods, strict=True):
            assert first_row.mae_ci_low_steps_min == second_row.mae_ci_low_steps_min
            assert first_row.mae_ci_high_steps_min == second_row.mae_ci_high_steps_min


def test_conflicting_reference_cadence_fails_closed() -> None:
    units = (
        make_unit("OAW01", "top", "front", 1, 100.0, b1_error=1.0),
        make_unit("OAW01", "top", "front", 2, 101.0, b1_error=1.0),
    )

    with pytest.raises(StageError, match="conflicting reference cadences"):
        stratify_units(units, small_config())


def test_duplicate_missing_cell_names_fail_closed() -> None:
    units = tuple(unit for unit in four_cell_units() if "|bottom|back|" not in unit.clip_key)
    report = stratify_units(units, small_config())

    with pytest.raises(ValueError, match="missing_cells must be unique"):
        replace(report, missing_cells=("bottomxback", "bottomxback"))


def _internal_payload(report: StratifiedReport) -> dict:
    rows = []
    for row in report.overall.methods:
        data = asdict(row)
        data["n_subjects"] = data.pop("n_participants")
        rows.append(data)
    return {"coverage_100": rows}


def test_internal_parity_accepts_the_matching_overall_cell() -> None:
    report = stratify_units(four_cell_units(), small_config())

    parity = compare_overall_to_internal(report.overall, _internal_payload(report))

    assert parity.match is True
    assert parity.errors == ()
    assert parity.max_abs_mae_delta_steps_min == pytest.approx(0.0)
    assert all(row.match for row in parity.methods)


def test_internal_parity_detects_a_metric_change() -> None:
    report = stratify_units(four_cell_units(), small_config())
    payload = _internal_payload(report)
    payload["coverage_100"][0]["mae_steps_min"] += 0.5

    parity = compare_overall_to_internal(report.overall, payload)

    assert parity.match is False
    assert parity.max_abs_mae_delta_steps_min == pytest.approx(0.5)
    assert any("mae_steps_min differs" in error for error in parity.errors)


def test_internal_parity_detects_a_missing_method_and_wrong_label() -> None:
    report = stratify_units(four_cell_units(), small_config())
    payload = _internal_payload(report)
    payload["coverage_100"] = [row for row in payload["coverage_100"] if row["method"] != "B2"]
    payload["coverage_100"][0]["label"] = "not the frozen label"

    parity = compare_overall_to_internal(report.overall, payload)

    assert parity.match is False
    assert any("missing B2" in error for error in parity.errors)
    assert any("label differs" in error for error in parity.errors)


def test_internal_parity_detects_a_subject_identity_change() -> None:
    report = stratify_units(four_cell_units(), small_config())
    payload = _internal_payload(report)
    payload["coverage_100"][0]["subject_errors"][0]["participant_id"] = "OAW99"

    parity = compare_overall_to_internal(report.overall, payload)

    assert parity.match is False
    assert any("subject identity differs" in error for error in parity.errors)


def test_internal_parity_rejects_an_empty_internal_run() -> None:
    report = stratify_units(four_cell_units(), small_config())

    parity = compare_overall_to_internal(report.overall, {})

    assert parity.match is False
    assert parity.errors == ("internal artefact has no coverage_100 rows",)


def test_invalid_clip_key_fails_closed() -> None:
    unit = EvaluationUnit(
        clip_key="OAW01|top|1",
        participant_id="OAW01",
        reference_cadence_steps_min=100.0,
        values=tuple((code, 100.0) for code in METHOD_CODES),
        predicted_error_steps_min=1.0,
        ess=3.0,
        flags=(),
    )

    with pytest.raises(StageError, match="cannot parse clip key"):
        stratify_units((unit,), small_config())


def test_duplicate_clip_key_fails_closed() -> None:
    unit = make_unit("OAW01", "top", "front", 1, 100.0)

    with pytest.raises(StageError, match="duplicate clip key"):
        stratify_units((unit, unit), small_config())


def test_empty_evaluation_set_fails_closed() -> None:
    with pytest.raises(StageError, match="empty evaluation set"):
        stratify_units((), small_config())
