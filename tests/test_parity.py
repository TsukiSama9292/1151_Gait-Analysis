from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from gait_fixtures import make_clip as clip

from gait_analysis.errors import StageError
from gait_analysis.events import ClipCadence, SubjectCadence, aggregate_subject_cadence
from gait_analysis.parity import (
    ParityTolerances,
    PilotReference,
    StageFailure,
    build_report,
    clip_counts,
    compare_clip_counts,
    compare_subject_cadence,
    load_parity_clips,
    load_pilot_reference,
    mae_by_model,
    status_counts,
)

RUN_ID = "20261117T000000000000Z-test-run"


def subject(
    participant_id: str,
    model: str,
    cadence: float | None,
    *,
    n_clips: int = 10,
    n_accepted: int = 8,
) -> SubjectCadence:
    return SubjectCadence(
        participant_id=participant_id,
        model=model,
        n_clips=n_clips,
        n_accepted=n_accepted,
        cadence_steps_min=cadence,
    )


DEFAULT_CLIP_ID = "OAW03-Alphapose-top-front-1.csv"


def pilot_reference(
    *,
    accepted: list[tuple[str, str, str, float, int, float]] | None = None,
    excluded: dict[str, str] | None = None,
    subject_cadence: dict[tuple[str, str], float] | None = None,
    xsens: dict[str, float] | None = None,
) -> PilotReference:
    """Frozen pilot expectation built from literal rows.

    The rows are ``(clip_id, model, participant_id, cadence, n_events,
    acf_peak)`` and are independent of the pipeline output, so a pass test
    compares two sources instead of deriving the reference from the thing it
    checks.
    """

    rows = (
        accepted
        if accepted is not None
        else [(DEFAULT_CLIP_ID, "Alphapose", "OAW03", 110.0, 16, 0.5)]
    )
    values: dict[tuple[str, str], list[float]] = {}
    counts: dict[tuple[str, str], int] = {}
    for _, model, participant_id, cadence, _, _ in rows:
        key = (participant_id, model)
        values.setdefault(key, []).append(cadence)
        counts[key] = counts.get(key, 0) + 1
    if subject_cadence is None:
        subject_cadence = {key: float(np.median(group)) for key, group in sorted(values.items())}
    if xsens is None:
        # A participant has one Xsens value in the pilot. Deriving it from a
        # multi-model subject table silently keeps the last model's cadence and
        # makes the MAE gate look better than it is, so ambiguity is an error.
        xsens = {}
        for (participant_id, _), cadence in subject_cadence.items():
            previous = xsens.setdefault(participant_id, cadence)
            if previous != cadence:
                raise ValueError(
                    f"ambiguous xsens cadence for {participant_id}; pass xsens explicitly"
                )
    return PilotReference(
        clip_counts={
            model: sum(1 for row in rows if row[1] == model) for model in {row[1] for row in rows}
        },
        excluded_reasons=dict(excluded or {}),
        subject_cadence=subject_cadence,
        subject_clip_counts=counts,
        xsens_cadence=xsens,
        clip_cadence={row[0]: row[3] for row in rows},
        clip_n_events={row[0]: row[4] for row in rows},
        clip_acf={row[0]: row[5] for row in rows},
    )


def empty_pilot() -> PilotReference:
    return PilotReference(
        clip_counts={},
        excluded_reasons={},
        subject_cadence={},
        subject_clip_counts={},
        xsens_cadence={},
        clip_cadence={},
        clip_n_events={},
        clip_acf={},
    )


def small_tolerances(**overrides: float) -> ParityTolerances:
    values: dict[str, float] = {"expected_comparable_subjects": 1}
    values.update(overrides)
    return ParityTolerances(**values)  # type: ignore[arg-type]


def make_report(
    clips: list[ClipCadence],
    *,
    pilot: PilotReference | None = None,
    subjects: list[SubjectCadence] | None = None,
    failures: list[StageFailure] | None = None,
    pose_file_names: list[str] | None = None,
    git_dirty: bool = False,
    tolerances: ParityTolerances | None = None,
):
    resolved_subjects = subjects if subjects is not None else aggregate_subject_cadence(clips)
    return build_report(
        run_id=RUN_ID,
        clips=clips,
        subjects=resolved_subjects,
        pilot=pilot if pilot is not None else pilot_reference(),
        failures=failures or [],
        pose_file_names=(
            pose_file_names if pose_file_names is not None else [row.clip_id for row in clips]
        ),
        git_dirty=git_dirty,
        tolerances=tolerances or small_tolerances(),
    )


def test_clip_counts_only_count_accepted_clips() -> None:
    clips = [
        clip("Alphapose"),
        clip("Alphapose", trial=2),
        clip("Alphapose", trial=3, status="no_periodicity", cadence=None),
        clip("Detectron"),
    ]

    assert clip_counts(clips) == {"Alphapose": 2, "Detectron": 1}
    counts = {row.model: row for row in status_counts(clips)}
    assert counts["Alphapose"].ok == 2
    assert counts["Alphapose"].no_periodicity == 1
    assert counts["Alphapose"].invalid_events == 0


def test_compare_clip_counts_reports_union_and_mismatch() -> None:
    comparisons = compare_clip_counts(
        {"Alphapose": 129, "OpenPose": 124},
        {"Alphapose": 129, "Detectron": 129, "OpenPose": 125},
    )

    by_model = {item.model: item for item in comparisons}
    assert by_model["Alphapose"].matches is True
    assert by_model["OpenPose"].matches is False
    assert by_model["OpenPose"].pipeline == 124
    assert by_model["OpenPose"].pilot == 125
    assert by_model["Detectron"].pipeline == 0


def test_compare_subject_cadence_keeps_missing_values_and_clip_counts() -> None:
    pipeline = [
        subject("OAW01", "Alphapose", 108.0, n_clips=9, n_accepted=7),
        subject("OAW02", "Alphapose", None, n_clips=5, n_accepted=0),
    ]
    pilot = {("OAW01", "Alphapose"): 109.0, ("OAW02", "Alphapose"): 107.0}

    rows = {item.participant_id: item for item in compare_subject_cadence(pipeline, pilot)}

    assert rows["OAW01"].difference_steps_min == pytest.approx(-1.0)
    assert rows["OAW01"].n_clips == 9
    assert rows["OAW01"].n_accepted == 7
    assert rows["OAW02"].pipeline_cadence_steps_min is None
    assert rows["OAW02"].difference_steps_min is None
    assert rows["OAW02"].n_accepted == 0


def test_compare_subject_cadence_marks_missing_pilot_entry() -> None:
    rows = compare_subject_cadence([subject("OAW09", "OpenPose", 100.0)], {})

    assert rows[0].pilot_cadence_steps_min is None
    assert rows[0].difference_steps_min is None


def test_mae_by_model_skips_none_and_unreferenced_participants() -> None:
    subjects = [
        subject("OAW01", "Alphapose", 100.0),
        subject("OAW02", "Alphapose", 104.0),
        subject("OAW03", "Alphapose", None),
        subject("OAW14", "Alphapose", 90.0),
        subject("OAW01", "Detectron", 102.0),
    ]
    reference = {"OAW01": 108.0, "OAW02": 108.0, "OAW03": 108.0}

    rows = {item.model: item for item in mae_by_model(subjects, reference)}

    assert rows["Alphapose"].n_subjects == 2
    assert rows["Alphapose"].mae_steps_min == pytest.approx(6.0)
    assert rows["Detectron"].n_subjects == 1
    assert rows["Detectron"].mae_steps_min == pytest.approx(6.0)


def test_report_passes_when_pipeline_matches_pilot() -> None:
    clips = [clip()]
    report = make_report(clips)

    assert report.passed is True
    assert report.run_id == RUN_ID
    assert report.checks.git_tree_clean is True
    assert report.checks.accepted_clips_match_pilot is True
    assert report.checks.mae_subjects_match_pilot is True
    assert report.clips[0].run_id == RUN_ID
    assert report.clips[0].difference_steps_min == pytest.approx(0.0)
    assert report.clips[0].clip == clips[0]
    assert report.clips[0].pilot_n_events == clips[0].n_events
    assert report.clips[0].clip.features == clips[0].features
    assert report.warnings.n_clips_over_cadence_warning == 0


def test_serialised_rows_keep_pooled_event_and_acf_totals() -> None:
    accepted = clip()
    rejected = clip(participant_id="OAW04", status="no_periodicity", cadence=None)
    report = make_report(
        [accepted, rejected],
        pilot=pilot_reference(excluded={rejected.clip_id: "no_periodicity"}),
        pose_file_names=[accepted.clip_id, rejected.clip_id],
    )

    payload = asdict(report)
    accepted_row = payload["clips"][0]["clip"]
    excluded_row = payload["excluded"][0]["clip"]

    assert accepted_row["n_events"] == 16
    assert accepted_row["acf_peak"] == pytest.approx(0.5)
    assert excluded_row["n_events"] == 16
    assert excluded_row["acf_peak"] == pytest.approx(0.5)
    assert payload["excluded"][0]["pilot_n_events"] is None


def test_serialised_clip_rows_round_trip_through_the_loader() -> None:
    original = clip()
    payload = asdict(make_report([original]))

    restored = load_parity_clips(payload)

    assert len(restored) == 1
    assert asdict(restored[0]) == asdict(original)


def test_report_fails_on_dirty_tree() -> None:
    report = make_report([clip()], git_dirty=True)

    assert report.checks.git_tree_clean is False
    assert report.passed is False


def test_report_fails_when_a_pose_file_is_unclassified() -> None:
    clips = [clip()]
    report = make_report(
        clips,
        pose_file_names=[clips[0].clip_id, "OAW09-OpenPose-top-front-1.csv"],
    )

    assert report.checks.inputs_classified is False
    assert report.passed is False


def test_report_fails_when_input_names_differ_at_equal_count() -> None:
    report = make_report([clip()], pose_file_names=["different-file.csv"])

    assert report.checks.inputs_classified is False
    assert report.passed is False


def test_report_fails_on_duplicate_clip_identity() -> None:
    duplicate = clip()
    report = make_report([duplicate, duplicate], pose_file_names=[duplicate.clip_id])

    assert report.checks.inputs_classified is False
    assert report.passed is False


def test_report_records_stage_failures() -> None:
    clips = [clip()]
    failure = StageFailure("OAW09-Alphapose-top-front-1.csv", "ingest", "bad time")
    report = make_report(
        clips,
        failures=[failure],
        pose_file_names=[clips[0].clip_id, failure.clip_id],
    )

    assert report.checks.no_stage_failures is False
    assert report.checks.inputs_classified is True
    assert report.failures == (failure,)
    assert report.warnings.n_stage_failures == 1


def test_report_flags_exclusion_mismatch() -> None:
    accepted = clip()
    rejected = clip("Alphapose", trial=2, status="no_periodicity", cadence=None)
    report = make_report([accepted, rejected], pilot=pilot_reference())

    assert report.checks.excluded_clips_match_pilot is False
    assert report.exclusion_mismatches[0].clip_id == rejected.clip_id
    assert report.exclusion_mismatches[0].pipeline_reason == "no_periodicity"
    assert report.passed is False


def test_exclusion_reason_uses_pilot_vocabulary() -> None:
    rejected = clip(
        "Alphapose",
        trial=2,
        status="invalid_events",
        cadence=None,
        detail="too_few_events:left",
    )
    pilot = pilot_reference(excluded={rejected.clip_id: "too_few_events"})

    report = make_report([clip(), rejected], pilot=pilot)

    assert report.checks.excluded_clips_match_pilot is True
    assert report.excluded[0].pilot_exclusion_reason == "too_few_events"
    assert report.exclusion_mismatches == ()


def test_report_records_per_clip_difference_and_warning() -> None:
    pipeline_clip = clip(cadence=110.0)
    pilot = pilot_reference(
        accepted=[(DEFAULT_CLIP_ID, "Alphapose", "OAW03", 109.0, 16, 0.5)],
        xsens={"OAW03": 109.0},
    )
    report = make_report([pipeline_clip], pilot=pilot)

    assert report.clips[0].pilot_cadence_steps_min == pytest.approx(109.0)
    assert report.clips[0].difference_steps_min == pytest.approx(1.0)
    assert report.warnings.n_clips_over_cadence_warning == 1
    assert report.warnings.max_abs_clip_difference_steps_min == pytest.approx(1.0)


def test_report_requires_expected_number_of_comparable_subjects() -> None:
    clips = [clip(participant_id="OAW03"), clip(participant_id="OAW05", trial=2)]
    subjects = [
        subject("OAW03", "Alphapose", 110.0),
        subject("OAW05", "Alphapose", 100.0),
    ]
    pilot = pilot_reference(
        accepted=[
            (DEFAULT_CLIP_ID, "Alphapose", "OAW03", 110.0, 16, 0.5),
            ("OAW05-Alphapose-top-front-2.csv", "Alphapose", "OAW05", 100.0, 16, 0.5),
        ]
    )

    report = make_report(
        clips,
        pilot=pilot,
        subjects=subjects,
        tolerances=small_tolerances(expected_comparable_subjects=1),
    )

    assert report.comparable_subjects == 2
    assert report.checks.comparable_subjects_complete is False
    assert report.passed is False


def test_report_fails_when_subject_difference_exceeds_tolerance() -> None:
    pipeline_clip = clip(cadence=112.0)
    pilot = pilot_reference(
        accepted=[(DEFAULT_CLIP_ID, "Alphapose", "OAW03", 110.0, 16, 0.5)],
        xsens={"OAW03": 110.0},
    )
    report = make_report([pipeline_clip], pilot=pilot)

    assert report.max_abs_subject_difference_steps_min == pytest.approx(2.0)
    assert report.checks.subject_difference_within_tolerance is False
    assert report.passed is False


def test_report_fails_when_subject_mae_difference_exceeds_tolerance() -> None:
    pipeline_clip = clip(cadence=110.5)
    pilot = pilot_reference(
        accepted=[(DEFAULT_CLIP_ID, "Alphapose", "OAW03", 110.0, 16, 0.5)],
        xsens={"OAW03": 100.0},
    )
    report = make_report([pipeline_clip], pilot=pilot)

    assert report.max_subject_mae_difference_steps_min == pytest.approx(0.5)
    assert report.checks.subject_difference_within_tolerance is True
    assert report.checks.subject_mae_difference_within_tolerance is False
    assert report.passed is False


def test_report_fails_when_a_mae_subject_is_missing() -> None:
    clips = [clip(participant_id="OAW03")]
    pilot = pilot_reference(
        accepted=[
            (DEFAULT_CLIP_ID, "Alphapose", "OAW03", 110.0, 16, 0.5),
            ("OAW05-Alphapose-top-front-2.csv", "Alphapose", "OAW05", 100.0, 16, 0.5),
        ]
    )
    report = make_report(clips, pilot=pilot)

    assert report.checks.mae_subjects_match_pilot is False
    assert report.passed is False


def test_report_ignores_pipeline_subjects_without_a_reference() -> None:
    clips = [clip(participant_id="OAW03")]
    subjects = [
        subject("OAW03", "Alphapose", 110.0),
        subject("OAW14", "Alphapose", 95.0),
    ]
    report = make_report(clips, pilot=pilot_reference(), subjects=subjects)

    assert report.checks.subject_keys_match_pilot is True
    assert report.comparable_subjects == 1
    assert report.passed is True


def test_report_does_not_pass_with_no_clips() -> None:
    report = make_report([], pilot=empty_pilot(), tolerances=small_tolerances())

    assert report.checks.clips_present is False
    assert report.passed is False


def write_pilot_tables(
    directory: Path,
    *,
    clip_rows: list[dict[str, object]] | None = None,
    subject_rows: list[dict[str, object]] | None = None,
    excluded_rows: list[dict[str, object]] | None = None,
) -> None:
    clips = (
        clip_rows
        if clip_rows is not None
        else [
            {
                "file": "OAW03-Alphapose-top-front-1.csv",
                "model": "Alphapose",
                "subject": 3,
                "cadence": 110.0,
                "n_events": 16,
                "acf_peak": 0.5,
            }
        ]
    )
    subjects = (
        subject_rows
        if subject_rows is not None
        else [{"subject": 3, "model": "Alphapose", "cadence": 110.0, "xs_cadence": 109.0}]
    )
    excluded = (
        excluded_rows
        if excluded_rows is not None
        else [{"file": "OAW09-Alphapose-top-back-1.csv", "reason": "no_periodicity"}]
    )
    pd.DataFrame(clips).to_csv(directory / "sequence_features.csv", index=False)
    pd.DataFrame(subjects).to_csv(directory / "subject_xsens.csv", index=False)
    pd.DataFrame(excluded).to_csv(directory / "excluded.csv", index=False)


def test_load_pilot_reference_validates_and_types_tables(tmp_path: Path) -> None:
    write_pilot_tables(tmp_path)

    pilot = load_pilot_reference(tmp_path)

    assert pilot.clip_counts == {"Alphapose": 1}
    assert pilot.subject_cadence == {("OAW03", "Alphapose"): 110.0}
    assert pilot.subject_clip_counts == {("OAW03", "Alphapose"): 1}
    assert pilot.xsens_cadence == {"OAW03": 109.0}
    assert pilot.excluded_reasons == {"OAW09-Alphapose-top-back-1.csv": "no_periodicity"}


def test_load_pilot_reference_rejects_non_finite_cadence(tmp_path: Path) -> None:
    write_pilot_tables(
        tmp_path,
        clip_rows=[
            {
                "file": "OAW03-Alphapose-top-front-1.csv",
                "model": "Alphapose",
                "subject": 3,
                "cadence": float("inf"),
                "n_events": 16,
                "acf_peak": 0.5,
            }
        ],
    )

    with pytest.raises(StageError) as excinfo:
        load_pilot_reference(tmp_path)

    assert excinfo.value.stage == "parity"
    assert "non-finite" in excinfo.value.reason


def test_load_pilot_reference_rejects_non_numeric_subject_label(tmp_path: Path) -> None:
    write_pilot_tables(
        tmp_path,
        clip_rows=[
            {
                "file": "OAW03-Alphapose-top-front-1.csv",
                "model": "Alphapose",
                "subject": "OAW03",
                "cadence": 110.0,
                "n_events": 16,
                "acf_peak": 0.5,
            }
        ],
    )

    with pytest.raises(StageError) as excinfo:
        load_pilot_reference(tmp_path)

    assert excinfo.value.stage == "parity"
    assert "subject label" in excinfo.value.reason


def test_load_pilot_reference_rejects_fractional_event_count(tmp_path: Path) -> None:
    write_pilot_tables(
        tmp_path,
        clip_rows=[
            {
                "file": "OAW03-Alphapose-top-front-1.csv",
                "model": "Alphapose",
                "subject": 3,
                "cadence": 110.0,
                "n_events": 16.5,
                "acf_peak": 0.5,
            }
        ],
    )

    with pytest.raises(StageError) as excinfo:
        load_pilot_reference(tmp_path)

    assert "non-negative integer" in excinfo.value.reason


def test_load_pilot_reference_rejects_duplicate_excluded_rows(tmp_path: Path) -> None:
    write_pilot_tables(
        tmp_path,
        excluded_rows=[
            {"file": "OAW09-Alphapose-top-back-1.csv", "reason": "no_periodicity"},
            {"file": "OAW09-Alphapose-top-back-1.csv", "reason": "no_periodicity"},
        ],
    )

    with pytest.raises(StageError) as excinfo:
        load_pilot_reference(tmp_path)

    assert "duplicate" in excinfo.value.reason
