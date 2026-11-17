from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .errors import StageError
from .events import EVENT_STATUSES, ClipCadence, EventStatus, SubjectCadence
from .preprocessing import SignalFeatures

PILOT_CLIP_COLUMNS = ("file", "model", "subject", "cadence", "n_events", "acf_peak")
PILOT_SUBJECT_COLUMNS = ("subject", "model", "cadence", "xs_cadence")
PILOT_EXCLUDED_COLUMNS = ("file", "reason")

# The pilot names a rejection at the screen that failed; the pipeline keeps the
# failed side in ``detail``. Normalise before comparing so a future
# ``invalid_events`` row does not look like a mismatch.
PILOT_REASON_BY_DETAIL = {
    "too_few_events:left": "too_few_events",
    "too_few_events:right": "too_few_events",
    "too_few_strides": "too_few_strides",
}


@dataclass(frozen=True)
class ParityTolerances:
    """Agreement required between this pipeline and the frozen pilot.

    ``clip_cadence_warning_steps_min`` is a review warning, not a pass rule:
    the pilot and the library differ on a handful of clips because the pilot
    compares absolute timestamps at the 0.5 s stride boundary. Subject-level
    cadence is the decision unit, so those clips are listed rather than
    silently treated as agreement.

    ``expected_comparable_subjects`` is the frozen pilot's comparable
    subject×model count (11 Xsens participants × 3 models). It has no default:
    each dataset states its own expected count instead of inheriting TOAGA's
    number and silently failing or passing against the wrong design.
    """

    expected_comparable_subjects: int
    max_subject_difference_steps_min: float = 1.0
    max_subject_mae_difference_steps_min: float = 0.3
    clip_cadence_warning_steps_min: float = 0.5


@dataclass(frozen=True)
class PilotReference:
    """Frozen pilot tables, parsed and validated by the runner.

    The mapping keys are typed and model-free where the quantity allows it:
    subject cadence is ``(participant_id, model)``; Xsens reference and clip
    rows are model-free. ``excluded_reasons`` and the clip maps are keyed by
    the released file name because that is how the pilot files identify rows.
    """

    clip_counts: Mapping[str, int]
    excluded_reasons: Mapping[str, str]
    subject_cadence: Mapping[tuple[str, str], float]
    subject_clip_counts: Mapping[tuple[str, str], int]
    xsens_cadence: Mapping[str, float]
    clip_cadence: Mapping[str, float]
    clip_n_events: Mapping[str, int]
    clip_acf: Mapping[str, float]


@dataclass(frozen=True)
class StageFailure:
    clip_id: str
    stage: str
    reason: str


@dataclass(frozen=True)
class CountComparison:
    model: str
    pipeline: int
    pilot: int
    matches: bool


@dataclass(frozen=True)
class CadenceComparison:
    participant_id: str
    model: str
    n_clips: int
    n_accepted: int
    camera_positions: tuple[str, ...]
    pipeline_cadence_steps_min: float | None
    pilot_cadence_steps_min: float | None
    difference_steps_min: float | None


@dataclass(frozen=True)
class ModelMae:
    model: str
    n_subjects: int
    mae_steps_min: float | None


@dataclass(frozen=True)
class ModelMaeDifference:
    model: str
    difference_steps_min: float | None


@dataclass(frozen=True)
class ClipStatusCount:
    model: str
    ok: int
    no_periodicity: int
    invalid_events: int


@dataclass(frozen=True)
class ClipWarning:
    clip_id: str
    model: str
    difference_steps_min: float


@dataclass(frozen=True)
class ParityWarnings:
    """Non-blocking observations carried beside the pass checks."""

    n_clips_over_cadence_warning: int
    clips_over_cadence_warning: tuple[ClipWarning, ...]
    max_abs_clip_difference_steps_min: float | None
    n_stage_failures: int
    pilot_clip_rows: int
    pilot_excluded_rows: int


@dataclass(frozen=True)
class ParityChecks:
    """Every pass rule, named and typed for the runner and the artefact."""

    git_tree_clean: bool
    clips_present: bool
    inputs_classified: bool
    no_stage_failures: bool
    clip_counts_match_pilot: bool
    accepted_clips_match_pilot: bool
    excluded_clips_match_pilot: bool
    subject_keys_match_pilot: bool
    comparable_subjects_complete: bool
    subject_difference_within_tolerance: bool
    mae_models_complete: bool
    mae_subjects_match_pilot: bool
    subject_mae_difference_within_tolerance: bool

    def every(self) -> bool:
        return all(asdict(self).values())

    def as_dict(self) -> dict[str, bool]:
        return asdict(self)


@dataclass(frozen=True)
class ClipComparison:
    """One pipeline clip, its preprocessing diagnostics, and the pilot value.

    ``difference_steps_min`` is ``None`` for rejected clips, for clips the
    pilot excluded, and for clips the pilot never evaluated. ``clip`` carries
    the complete ``ClipCadence``, including every ``SignalFeatures`` field, so a
    new diagnostic does not have to be copied into this comparison by hand.
    """

    run_id: str
    clip: ClipCadence
    pilot_cadence_steps_min: float | None
    difference_steps_min: float | None
    pilot_n_events: int | None
    n_events_difference: int | None
    pilot_acf_peak: float | None
    acf_difference: float | None
    pilot_exclusion_reason: str | None


@dataclass(frozen=True)
class ExclusionMismatch:
    clip_id: str
    pipeline_status: str | None
    pipeline_reason: str | None
    pilot_reason: str | None


@dataclass(frozen=True)
class ParityReport:
    run_id: str
    clip_status_counts: tuple[ClipStatusCount, ...]
    count_comparisons: tuple[CountComparison, ...]
    clips: tuple[ClipComparison, ...]
    excluded: tuple[ClipComparison, ...]
    exclusion_mismatches: tuple[ExclusionMismatch, ...]
    subjects: tuple[CadenceComparison, ...]
    subject_mae: tuple[ModelMae, ...]
    pilot_subject_mae: tuple[ModelMae, ...]
    mae_differences: tuple[ModelMaeDifference, ...]
    failures: tuple[StageFailure, ...]
    tolerances: ParityTolerances
    checks: ParityChecks
    warnings: ParityWarnings
    comparable_subjects: int
    max_abs_subject_difference_steps_min: float | None
    max_subject_mae_difference_steps_min: float | None

    @property
    def passed(self) -> bool:
        return self.checks.every()


def load_pilot_reference(pilot_dir: str | Path) -> PilotReference:
    """Parse and validate the frozen pilot tables.

    Missing columns, duplicate clip or excluded rows, non-integer subject
    labels, non-finite numbers, and conflicting Xsens values fail closed
    instead of silently dropping rows and inflating agreement.
    """

    directory = Path(pilot_dir)
    clip_path = directory / "sequence_features.csv"
    subject_path = directory / "subject_xsens.csv"
    excluded_path = directory / "excluded.csv"
    for path in (clip_path, subject_path, excluded_path):
        if not path.is_file():
            raise StageError("parity", f"pilot reference not found: {path.name}")

    clips = pd.read_csv(clip_path)
    subjects = pd.read_csv(subject_path)
    excluded = pd.read_csv(excluded_path)
    _require_columns("sequence_features.csv", clips, PILOT_CLIP_COLUMNS)
    _require_columns("subject_xsens.csv", subjects, PILOT_SUBJECT_COLUMNS)
    _require_columns("excluded.csv", excluded, PILOT_EXCLUDED_COLUMNS)
    _require_finite("sequence_features.csv", clips, PILOT_CLIP_COLUMNS)
    _require_finite("subject_xsens.csv", subjects, PILOT_SUBJECT_COLUMNS)
    _require_finite("excluded.csv", excluded, PILOT_EXCLUDED_COLUMNS)

    clip_rows = {str(row.file): row for row in clips.itertuples(index=False)}
    if len(clip_rows) != len(clips):
        raise StageError("parity", "pilot clip table has duplicate file rows")
    if excluded["file"].duplicated().any():
        raise StageError("parity", "pilot excluded table has duplicate file rows")

    subject_cadence: dict[tuple[str, str], float] = {}
    subject_clip_counts: dict[tuple[str, str], int] = {}
    for row in clips.itertuples(index=False):
        key = (_participant(row.subject), str(row.model))
        subject_clip_counts[key] = subject_clip_counts.get(key, 0) + 1

    for row in subjects.itertuples(index=False):
        key = (_participant(row.subject), str(row.model))
        if key in subject_cadence:
            raise StageError("parity", f"duplicate pilot subject row: {key}")
        subject_cadence[key] = _finite_number("subject_xsens.csv cadence", row.cadence)

    reference = subjects.drop_duplicates("subject").set_index("subject")["xs_cadence"]
    conflicts = subjects.groupby("subject")["xs_cadence"].nunique()
    if bool((conflicts > 1).any()):
        raise StageError("parity", "Xsens cadence differs within a subject")
    xsens_cadence = {
        _participant(subject): _finite_number("subject_xsens.csv xs_cadence", value)
        for subject, value in reference.items()
    }

    return PilotReference(
        clip_counts={
            str(model): int(count) for model, count in clips.groupby("model").size().items()
        },
        excluded_reasons={
            str(row.file): str(row.reason) for row in excluded.itertuples(index=False)
        },
        subject_cadence=subject_cadence,
        subject_clip_counts=subject_clip_counts,
        xsens_cadence=xsens_cadence,
        clip_cadence={
            str(row.file): _finite_number("sequence_features.csv cadence", row.cadence)
            for row in clips.itertuples(index=False)
        },
        clip_n_events={
            str(row.file): _event_count("sequence_features.csv n_events", row.n_events)
            for row in clips.itertuples(index=False)
        },
        clip_acf={
            str(row.file): _finite_number("sequence_features.csv acf_peak", row.acf_peak)
            for row in clips.itertuples(index=False)
        },
    )


def _finite_number(name: str, value: object) -> float:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise StageError("parity", f"{name} is not numeric: {value}") from exc
    if not math.isfinite(number):
        raise StageError("parity", f"{name} is not finite: {value}")
    return number


def _event_count(name: str, value: object) -> int:
    number = _finite_number(name, value)
    if not number.is_integer() or number < 0:
        raise StageError("parity", f"{name} is not a non-negative integer: {value}")
    return int(number)


def _participant(value: object) -> str:
    number = _finite_number("subject label", value)
    if not number.is_integer() or number < 0:
        raise StageError("parity", f"participant label is not a non-negative integer: {value}")
    return f"OAW{int(number):02d}"


def _require_columns(name: str, frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise StageError("parity", f"{name} is missing columns: {', '.join(missing)}")


def _require_finite(name: str, frame: pd.DataFrame, columns: tuple[str, ...]) -> None:
    subset = frame.loc[:, list(columns)]
    if subset.isna().any().any():
        raise StageError("parity", f"{name} has missing values in required columns")
    numeric = subset.select_dtypes(include="number")
    if numeric.size and not np.isfinite(numeric.to_numpy()).all():
        raise StageError("parity", f"{name} has non-finite values in numeric columns")


def clip_counts(clips: Sequence[ClipCadence]) -> dict[str, int]:
    """Accepted clips per model, matching the pilot's counting rule."""

    counts: dict[str, int] = {}
    for clip in clips:
        if clip.status != "ok":
            continue
        counts[clip.model] = counts.get(clip.model, 0) + 1
    return counts


def status_counts(clips: Sequence[ClipCadence]) -> tuple[ClipStatusCount, ...]:
    """Accepted and rejected clip counts per model, by status."""

    counts: dict[str, dict[EventStatus, int]] = {}
    for clip in clips:
        bucket = counts.setdefault(clip.model, {status: 0 for status in EVENT_STATUSES})
        bucket[clip.status] += 1
    return tuple(
        ClipStatusCount(
            model=model,
            ok=bucket["ok"],
            no_periodicity=bucket["no_periodicity"],
            invalid_events=bucket["invalid_events"],
        )
        for model, bucket in sorted(counts.items())
    )


def compare_clip_counts(
    pipeline: Mapping[str, int],
    pilot: Mapping[str, int],
) -> list[CountComparison]:
    models = sorted(set(pipeline) | set(pilot))
    return [
        CountComparison(
            model=model,
            pipeline=int(pipeline.get(model, 0)),
            pilot=int(pilot.get(model, 0)),
            matches=int(pipeline.get(model, 0)) == int(pilot.get(model, 0)),
        )
        for model in models
    ]


def compare_subject_cadence(
    pipeline: Sequence[SubjectCadence],
    pilot: Mapping[tuple[str, str], float],
) -> list[CadenceComparison]:
    comparisons: list[CadenceComparison] = []
    for subject in sorted(pipeline, key=lambda item: (item.participant_id, item.model)):
        reference = pilot.get((subject.participant_id, subject.model))
        difference = (
            None
            if subject.cadence_steps_min is None or reference is None
            else float(subject.cadence_steps_min - reference)
        )
        comparisons.append(
            CadenceComparison(
                participant_id=subject.participant_id,
                model=subject.model,
                n_clips=subject.n_clips,
                n_accepted=subject.n_accepted,
                camera_positions=subject.camera_positions,
                pipeline_cadence_steps_min=subject.cadence_steps_min,
                pilot_cadence_steps_min=reference,
                difference_steps_min=difference,
            )
        )
    return comparisons


def mae_by_model(
    subjects: Sequence[SubjectCadence],
    reference: Mapping[str, float],
) -> list[ModelMae]:
    """Mean absolute error against a per-participant reference cadence."""

    errors: dict[str, list[float]] = {}
    for subject in subjects:
        if subject.cadence_steps_min is None:
            continue
        target = reference.get(subject.participant_id)
        if target is None:
            continue
        errors.setdefault(subject.model, []).append(
            abs(float(subject.cadence_steps_min) - float(target))
        )
    return [
        ModelMae(
            model=model,
            n_subjects=len(values),
            mae_steps_min=float(np.mean(values)),
        )
        for model, values in sorted(errors.items())
    ]


def build_report(
    *,
    run_id: str,
    clips: Sequence[ClipCadence],
    subjects: Sequence[SubjectCadence],
    pilot: PilotReference,
    failures: Sequence[StageFailure],
    pose_file_names: Sequence[str],
    git_dirty: bool,
    tolerances: ParityTolerances,
) -> ParityReport:
    """Reconcile the pipeline with the frozen pilot and decide the verdict.

    All pass rules are here, not in the runner, so the verdict can be tested
    without reading a dataset. ``git_dirty`` is part of the verdict: a result
    produced from a modified tree is not reproducible from the recorded commit.
    ``pose_file_names`` gives the input universe, so classification compares
    identities rather than counts and duplicate or silently dropped files fail.
    """

    pipeline_counts = clip_counts(clips)
    count_comparisons = tuple(compare_clip_counts(pipeline_counts, pilot.clip_counts))
    clip_rows = tuple(_clip_comparison(clip, pilot, run_id) for clip in clips)
    excluded = tuple(row for row in clip_rows if row.clip.status != "ok")
    exclusion_mismatches = tuple(_exclusion_mismatches(clips, pilot))

    subject_rows = tuple(compare_subject_cadence(subjects, pilot.subject_cadence))
    pipeline_mae = tuple(mae_by_model(subjects, pilot.xsens_cadence))
    pilot_subjects = [
        SubjectCadence(
            participant_id=participant_id,
            model=model,
            n_clips=pilot.subject_clip_counts.get((participant_id, model), 0),
            n_accepted=pilot.subject_clip_counts.get((participant_id, model), 0),
            cadence_steps_min=cadence,
        )
        for (participant_id, model), cadence in sorted(pilot.subject_cadence.items())
    ]
    pilot_mae = tuple(mae_by_model(pilot_subjects, pilot.xsens_cadence))
    mae_differences = tuple(
        ModelMaeDifference(
            model=row.model,
            difference_steps_min=_difference(row.mae_steps_min, _mae_for(pilot_mae, row.model)),
        )
        for row in pipeline_mae
    )

    comparable_subjects = sum(
        1
        for row in subject_rows
        if row.pipeline_cadence_steps_min is not None and row.pilot_cadence_steps_min is not None
    )
    max_subject_difference = _max_abs(
        row.difference_steps_min for row in subject_rows if row.difference_steps_min is not None
    )
    max_mae_difference = _max_abs(
        row.difference_steps_min for row in mae_differences if row.difference_steps_min is not None
    )
    over_warning = tuple(
        row
        for row in clip_rows
        if row.difference_steps_min is not None
        and abs(row.difference_steps_min) > tolerances.clip_cadence_warning_steps_min
    )
    max_clip_difference = _max_abs(
        row.difference_steps_min for row in clip_rows if row.difference_steps_min is not None
    )

    pipeline_count_models = set(pipeline_counts)
    pilot_count_models = set(pilot.clip_counts)
    pipeline_accepted = {clip.clip_id for clip in clips if clip.status == "ok"}
    pipeline_excluded = {clip.clip_id for clip in clips if clip.status != "ok"}
    pilot_excluded = set(pilot.excluded_reasons)
    pipeline_subject_keys = {
        (subject.participant_id, subject.model)
        for subject in subjects
        if subject.participant_id in pilot.xsens_cadence
    }
    pilot_subject_keys = set(pilot.subject_cadence)
    pipeline_mae_keys = {
        (subject.participant_id, subject.model)
        for subject in subjects
        if subject.cadence_steps_min is not None and subject.participant_id in pilot.xsens_cadence
    }
    pilot_mae_keys = {
        (participant_id, model)
        for (participant_id, model) in pilot.subject_cadence
        if participant_id in pilot.xsens_cadence
    }
    pipeline_mae_counts = {row.model: row.n_subjects for row in pipeline_mae}
    pilot_mae_counts = {row.model: row.n_subjects for row in pilot_mae}
    input_ids = [clip.clip_id for clip in clips] + [failure.clip_id for failure in failures]

    checks = ParityChecks(
        git_tree_clean=not git_dirty,
        clips_present=bool(clips),
        inputs_classified=len(input_ids) == len(set(input_ids))
        and set(input_ids) == set(pose_file_names),
        no_stage_failures=not failures,
        clip_counts_match_pilot=pipeline_count_models == pilot_count_models
        and all(row.matches for row in count_comparisons),
        accepted_clips_match_pilot=pipeline_accepted == set(pilot.clip_cadence),
        excluded_clips_match_pilot=pipeline_excluded == pilot_excluded and not exclusion_mismatches,
        subject_keys_match_pilot=pipeline_subject_keys == pilot_subject_keys,
        comparable_subjects_complete=comparable_subjects == tolerances.expected_comparable_subjects,
        subject_difference_within_tolerance=max_subject_difference is not None
        and max_subject_difference <= tolerances.max_subject_difference_steps_min,
        mae_models_complete={row.model for row in pipeline_mae} == {row.model for row in pilot_mae},
        mae_subjects_match_pilot=pipeline_mae_keys == pilot_mae_keys
        and pipeline_mae_counts == pilot_mae_counts,
        subject_mae_difference_within_tolerance=max_mae_difference is not None
        and max_mae_difference <= tolerances.max_subject_mae_difference_steps_min,
    )

    warnings = ParityWarnings(
        n_clips_over_cadence_warning=len(over_warning),
        clips_over_cadence_warning=tuple(
            ClipWarning(
                clip_id=row.clip.clip_id,
                model=row.clip.model,
                difference_steps_min=float(row.difference_steps_min),
            )
            for row in over_warning
            if row.difference_steps_min is not None
        ),
        max_abs_clip_difference_steps_min=max_clip_difference,
        n_stage_failures=len(failures),
        pilot_clip_rows=len(pilot.clip_cadence),
        pilot_excluded_rows=len(pilot.excluded_reasons),
    )

    return ParityReport(
        run_id=run_id,
        clip_status_counts=status_counts(clips),
        count_comparisons=count_comparisons,
        clips=clip_rows,
        excluded=excluded,
        exclusion_mismatches=exclusion_mismatches,
        subjects=subject_rows,
        subject_mae=pipeline_mae,
        pilot_subject_mae=pilot_mae,
        mae_differences=mae_differences,
        failures=tuple(failures),
        tolerances=tolerances,
        checks=checks,
        warnings=warnings,
        comparable_subjects=comparable_subjects,
        max_abs_subject_difference_steps_min=max_subject_difference,
        max_subject_mae_difference_steps_min=max_mae_difference,
    )


def _clip_comparison(
    clip: ClipCadence,
    pilot: PilotReference,
    run_id: str,
) -> ClipComparison:
    reference = pilot.clip_cadence.get(clip.clip_id)
    difference = (
        None
        if clip.cadence_steps_min is None or reference is None
        else float(clip.cadence_steps_min - reference)
    )
    reference_events = pilot.clip_n_events.get(clip.clip_id)
    reference_acf = pilot.clip_acf.get(clip.clip_id)
    return ClipComparison(
        run_id=run_id,
        clip=clip,
        pilot_cadence_steps_min=reference,
        difference_steps_min=difference,
        pilot_n_events=reference_events,
        n_events_difference=(
            None if reference_events is None else clip.n_events - reference_events
        ),
        pilot_acf_peak=reference_acf,
        acf_difference=None if reference_acf is None else clip.acf_peak - reference_acf,
        pilot_exclusion_reason=pilot.excluded_reasons.get(clip.clip_id),
    )


def pipeline_rejection_reason(clip: ClipCadence) -> str | None:
    """Pilot-style reason for a rejected clip, or ``None`` when accepted."""

    if clip.status == "ok":
        return None
    if clip.status == "no_periodicity":
        return "no_periodicity"
    return PILOT_REASON_BY_DETAIL.get(clip.detail or "", clip.status)


def load_parity_clips(payload: Mapping[str, Any]) -> tuple[ClipCadence, ...]:
    """Rebuild accepted clip results from a parity artefact payload.

    The reliability stage consumes the frozen parity artefact instead of
    re-decoding every pose CSV. Reconstructing the typed ``ClipCadence`` (and
    its nested ``SignalFeatures``) keeps the boundary typed and turns schema
    drift into a ``StageError`` rather than a ``KeyError`` in the runner.
    """

    rows = payload.get("clips")
    if not isinstance(rows, (list, tuple)):
        raise StageError("parity", "parity artefact has no clips list")
    clips: list[ClipCadence] = []
    for row in rows:
        try:
            data = dict(row["clip"])
            data["features"] = SignalFeatures(**data["features"])
            # Legacy parity artefacts predate the native-timestamp sensitivity
            # path; their grid was the configured target grid, so the analysis
            # rate equals the recorded target rate.
            data.setdefault("analysis_rate_hz", data.get("target_hz", 30.0))
            clips.append(ClipCadence(**data))
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError("parity", f"malformed parity clip row: {exc}") from exc
    return tuple(clips)


def _exclusion_mismatches(
    clips: Sequence[ClipCadence],
    pilot: PilotReference,
) -> list[ExclusionMismatch]:
    rejected = {clip.clip_id: clip for clip in clips if clip.status != "ok"}
    mismatches: list[ExclusionMismatch] = []
    for clip_id in sorted(set(rejected) | set(pilot.excluded_reasons)):
        clip = rejected.get(clip_id)
        pipeline_status = None if clip is None else clip.status
        pipeline_reason = None if clip is None else pipeline_rejection_reason(clip)
        pilot_reason = pilot.excluded_reasons.get(clip_id)
        if pipeline_reason != pilot_reason:
            mismatches.append(
                ExclusionMismatch(
                    clip_id=clip_id,
                    pipeline_status=pipeline_status,
                    pipeline_reason=pipeline_reason,
                    pilot_reason=pilot_reason,
                )
            )
    return mismatches


def _mae_for(rows: Sequence[ModelMae], model: str) -> float | None:
    for row in rows:
        if row.model == model:
            return row.mae_steps_min
    return None


def _difference(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return float(left - right)


def _max_abs(values: Iterable[float]) -> float | None:
    collected = [abs(float(value)) for value in values]
    return max(collected) if collected else None
