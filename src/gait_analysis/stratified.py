"""Camera- and direction-stratified accuracy for complete-case clips.

The stratified analysis answers a secondary question: does the same model behave
differently under the two released camera positions and the two walking
directions? It reuses the frozen evaluation methods and subject-level
aggregation, then repeats the subject-clustered bootstrap inside each cell.
Cells with no clips are explicit ``not_estimable`` rows, never zeros; a cell
with only one participant keeps a descriptive MAE but no interval.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .errors import StageError
from .evaluation import (
    METHOD_CODES,
    METHOD_DEFINITIONS,
    EvaluationConfig,
    EvaluationUnit,
    Interval,
    MethodMetrics,
    SubjectError,
    bootstrap_methods,
    compute_metrics,
)

CAMERA_POSITIONS = ("top", "bottom")
WALKING_DIRECTIONS = ("front", "back")
StratificationStatus = Literal["ok", "descriptive", "not_estimable"]


@dataclass(frozen=True)
class StratifiedMethodMetrics:
    """One method inside one stratum.

    ``status`` distinguishes a fully estimated cell from a descriptive cell
    (one participant, no interval) and from an empty cell (all estimates are
    ``None`` with a reason).
    """

    method: str
    label: str
    status: StratificationStatus
    reason: str | None
    n_clips: int
    n_participants: int
    mae_steps_min: float | None
    mae_ci_low_steps_min: float | None
    mae_ci_high_steps_min: float | None
    worst_subject_mae_steps_min: float | None
    subject_errors: tuple[SubjectError, ...]

    def __post_init__(self) -> None:
        if self.status not in ("ok", "descriptive", "not_estimable"):
            raise ValueError(f"unknown stratification status: {self.status}")
        if self.n_clips < 0 or self.n_participants < 0:
            raise ValueError("stratified counts must be non-negative")
        if self.n_participants > self.n_clips:
            raise ValueError("a cell cannot have more participants than clips")
        if len(self.subject_errors) != self.n_participants:
            raise ValueError("subject error rows must match the participant count")
        if (self.mae_ci_low_steps_min is None) != (self.mae_ci_high_steps_min is None):
            raise ValueError("bootstrap interval bounds must be present together")
        if (
            self.mae_ci_low_steps_min is not None
            and self.mae_ci_high_steps_min is not None
            and self.mae_ci_low_steps_min > self.mae_ci_high_steps_min
        ):
            raise ValueError("bootstrap interval low bound exceeds its high bound")
        if self.status == "not_estimable":
            values = (
                self.mae_steps_min,
                self.mae_ci_low_steps_min,
                self.mae_ci_high_steps_min,
                self.worst_subject_mae_steps_min,
            )
            if self.n_clips != 0 or self.n_participants != 0 or self.subject_errors:
                raise ValueError("not_estimable metrics must not carry observations")
            if any(value is not None for value in values):
                raise ValueError("not_estimable metrics must be None")
            if not self.reason:
                raise ValueError("not_estimable metrics need a reason")
        elif self.mae_steps_min is None or self.worst_subject_mae_steps_min is None:
            raise ValueError("estimated metrics need an MAE and worst-subject MAE")
        elif self.status == "descriptive":
            if self.reason is None:
                raise ValueError("descriptive metrics need a reason")
            if self.n_participants != 1:
                raise ValueError("descriptive metrics must have exactly one participant")
            if self.mae_ci_low_steps_min is not None:
                raise ValueError("descriptive metrics must not carry an interval")
        else:
            if self.reason is not None:
                raise ValueError("estimated metrics must not carry a reason")
            if self.n_participants < 2:
                raise ValueError("estimated metrics need at least two participants")
            if self.mae_ci_low_steps_min is None:
                raise ValueError("estimated metrics need a bootstrap interval")
        for value in (
            self.mae_steps_min,
            self.mae_ci_low_steps_min,
            self.mae_ci_high_steps_min,
            self.worst_subject_mae_steps_min,
        ):
            if value is not None and not math.isfinite(value):
                raise ValueError("stratified metrics must be finite")


@dataclass(frozen=True)
class StratifiedCell:
    """One camera x direction cell, a camera marginal, or a direction marginal."""

    cell_id: str
    camera_position: str | None
    walking_direction: str | None
    n_clips: int
    n_participants: int
    methods: tuple[StratifiedMethodMetrics, ...]

    def __post_init__(self) -> None:
        if not self.cell_id:
            raise ValueError("cell_id must not be empty")
        if self.camera_position is not None and self.camera_position not in CAMERA_POSITIONS:
            raise ValueError(f"unknown camera position: {self.camera_position}")
        if self.walking_direction is not None and self.walking_direction not in WALKING_DIRECTIONS:
            raise ValueError(f"unknown walking direction: {self.walking_direction}")
        if self.camera_position is not None and self.walking_direction is not None:
            expected_id = f"{self.camera_position}x{self.walking_direction}"
        elif self.camera_position is not None:
            expected_id = f"camera={self.camera_position}"
        elif self.walking_direction is not None:
            expected_id = f"direction={self.walking_direction}"
        else:
            expected_id = "overall"
        if self.cell_id != expected_id:
            raise ValueError(f"cell_id {self.cell_id} does not match its stratum {expected_id}")
        if [row.method for row in self.methods] != list(METHOD_CODES):
            raise ValueError(f"cell methods must follow {METHOD_CODES}")
        if len({row.method for row in self.methods}) != len(self.methods):
            raise ValueError("cell methods must be unique")
        if any(
            row.n_clips != self.n_clips or row.n_participants != self.n_participants
            for row in self.methods
        ):
            raise ValueError("cell method counts must match the cell counts")

    def method(self, code: str) -> StratifiedMethodMetrics:
        for row in self.methods:
            if row.method == code:
                return row
        raise StageError("stratified", f"unknown method {code}")


@dataclass(frozen=True)
class StratifiedReport:
    config: EvaluationConfig
    cells: tuple[StratifiedCell, ...]
    camera_marginals: tuple[StratifiedCell, ...]
    direction_marginals: tuple[StratifiedCell, ...]
    overall: StratifiedCell
    n_clips: int
    n_participants: int
    missing_cells: tuple[str, ...]

    def __post_init__(self) -> None:
        if len({row.cell_id for row in self.cells}) != len(self.cells):
            raise ValueError("stratified cells must be unique")
        expected_cells = {
            f"{camera}x{direction}"
            for camera in CAMERA_POSITIONS
            for direction in WALKING_DIRECTIONS
        }
        if {row.cell_id for row in self.cells} != expected_cells:
            raise ValueError("stratified report must contain all four camera x direction cells")
        expected_cameras = {f"camera={camera}" for camera in CAMERA_POSITIONS}
        if {row.cell_id for row in self.camera_marginals} != expected_cameras:
            raise ValueError("camera marginals must contain both camera positions")
        expected_directions = {f"direction={direction}" for direction in WALKING_DIRECTIONS}
        if {row.cell_id for row in self.direction_marginals} != expected_directions:
            raise ValueError("direction marginals must contain both walking directions")
        if (
            self.overall.n_clips != self.n_clips
            or self.overall.n_participants != self.n_participants
        ):
            raise ValueError("overall cell counts must match the report totals")
        if sum(row.n_clips for row in self.cells) != self.n_clips:
            raise ValueError("stratified cell clips must sum to the report total")
        if sum(row.n_clips for row in self.camera_marginals) != self.n_clips:
            raise ValueError("camera marginal clips must sum to the report total")
        if sum(row.n_clips for row in self.direction_marginals) != self.n_clips:
            raise ValueError("direction marginal clips must sum to the report total")
        if len(set(self.missing_cells)) != len(self.missing_cells):
            raise ValueError("missing_cells must be unique")
        empty_cells = {row.cell_id for row in self.cells if row.n_clips == 0}
        if set(self.missing_cells) != empty_cells:
            raise ValueError("missing_cells must name exactly the empty cells")
        if set(self.missing_cells) - expected_cells:
            raise ValueError("missing_cells names an unknown cell")

    @property
    def estimable(self) -> bool:
        """True when every cell and marginal has a participant-clustered interval."""

        cells = (*self.cells, *self.camera_marginals, *self.direction_marginals, self.overall)
        return all(row.status == "ok" for cell in cells for row in cell.methods)


@dataclass(frozen=True)
class StratifiedParityMethod:
    """One method's agreement with the canonical internal run."""

    method: str
    field_matches: tuple[tuple[str, bool], ...]
    subject_errors_match: bool
    match: bool

    def __post_init__(self) -> None:
        if not self.method:
            raise ValueError("parity method must not be empty")
        if {field for field, _ in self.field_matches} != {
            "mae_steps_min",
            "worst_subject_mae_steps_min",
            "n_subjects",
            "n_clips",
            "label",
        }:
            raise ValueError("parity method is missing a required field")
        if self.match != (
            all(value for _, value in self.field_matches) and self.subject_errors_match
        ):
            raise ValueError("parity method match flag is inconsistent")


@dataclass(frozen=True)
class StratifiedParity:
    """Agreement between the overall stratum and the canonical internal run.

    The camera-stratified report rebuilds every complete-case clip from the
    reliability and fusion artefacts. If the overall cell does not reproduce
    the internal coverage-100 metrics, the breakdown is built from a different
    clip set or a different aggregation and must not become canonical.
    """

    match: bool
    tolerance_steps_min: float
    max_abs_mae_delta_steps_min: float | None
    methods: tuple[StratifiedParityMethod, ...]
    errors: tuple[str, ...]

    def __post_init__(self) -> None:
        if not math.isfinite(self.tolerance_steps_min) or self.tolerance_steps_min < 0.0:
            raise ValueError("parity tolerance must be a finite non-negative number")
        if self.max_abs_mae_delta_steps_min is not None and (
            not math.isfinite(self.max_abs_mae_delta_steps_min)
            or self.max_abs_mae_delta_steps_min < 0.0
        ):
            raise ValueError("parity MAE delta must be a finite non-negative number")
        if self.match and (self.errors or not all(row.match for row in self.methods)):
            raise ValueError("a matching parity report cannot carry errors")
        if not self.match and not self.errors and all(row.match for row in self.methods):
            raise ValueError("a non-matching parity report needs an error or a failing method")


def compare_overall_to_internal(
    overall: StratifiedCell,
    internal_payload: Mapping[str, Any],
    *,
    tolerance: float = 1e-9,
) -> StratifiedParity:
    """Compare the overall stratum with the canonical internal coverage-100 rows."""

    rows = internal_payload.get("coverage_100")
    if not isinstance(rows, (list, tuple)) or not rows:
        return StratifiedParity(
            match=False,
            tolerance_steps_min=tolerance,
            max_abs_mae_delta_steps_min=None,
            methods=(),
            errors=("internal artefact has no coverage_100 rows",),
        )
    expected: dict[str, Mapping[str, Any]] = {}
    errors: list[str] = []
    for row in rows:
        if not isinstance(row, Mapping) or not row.get("method"):
            errors.append("internal coverage_100 row is malformed")
            continue
        expected[str(row["method"])] = row
    if set(expected) != set(METHOD_CODES):
        errors.append(
            f"internal coverage_100 methods are {sorted(expected)}, expected {list(METHOD_CODES)}"
        )

    methods: list[StratifiedParityMethod] = []
    mae_deltas: list[float] = []
    for code in METHOD_CODES:
        observed = overall.method(code)
        expected_row = expected.get(code)
        if expected_row is None:
            errors.append(f"internal coverage_100 is missing {code}")
            methods.append(
                StratifiedParityMethod(
                    method=code,
                    field_matches=(
                        ("mae_steps_min", False),
                        ("worst_subject_mae_steps_min", False),
                        ("n_subjects", False),
                        ("n_clips", False),
                        ("label", False),
                    ),
                    subject_errors_match=False,
                    match=False,
                )
            )
            continue

        field_matches: dict[str, bool] = {}
        for field in ("mae_steps_min", "worst_subject_mae_steps_min"):
            expected_value = expected_row.get(field)
            observed_value = getattr(observed, field)
            matches = (
                isinstance(expected_value, (int, float))
                and not isinstance(expected_value, bool)
                and math.isclose(
                    float(expected_value),
                    float(observed_value),
                    rel_tol=0.0,
                    abs_tol=tolerance,
                )
            )
            if field == "mae_steps_min" and isinstance(expected_value, (int, float)):
                mae_deltas.append(abs(float(observed_value) - float(expected_value)))
            field_matches[field] = matches
            if not matches:
                errors.append(
                    f"{code} {field} differs: "
                    f"internal={expected_value!r} observed={observed_value!r}"
                )
        for expected_field, observed_field in (
            ("n_subjects", "n_participants"),
            ("n_clips", "n_clips"),
        ):
            expected_value = expected_row.get(expected_field)
            observed_value = getattr(observed, observed_field)
            matches = (
                isinstance(expected_value, int)
                and not isinstance(expected_value, bool)
                and expected_value == observed_value
            )
            field_matches[expected_field] = matches
            if not matches:
                errors.append(
                    f"{code} {expected_field} differs: "
                    f"internal={expected_value!r} observed={observed_value!r}"
                )
        label_matches = expected_row.get("label") == observed.label
        field_matches["label"] = label_matches
        if not label_matches:
            errors.append(
                f"{code} label differs: internal={expected_row.get('label')!r} "
                f"observed={observed.label!r}"
            )

        subject_errors_match = _subject_errors_match(
            expected_row.get("subject_errors"),
            observed.subject_errors,
            tolerance,
            code,
            errors,
        )
        methods.append(
            StratifiedParityMethod(
                method=code,
                field_matches=tuple(field_matches.items()),
                subject_errors_match=subject_errors_match,
                match=all(field_matches.values()) and subject_errors_match,
            )
        )

    return StratifiedParity(
        match=not errors and all(row.match for row in methods),
        tolerance_steps_min=tolerance,
        max_abs_mae_delta_steps_min=max(mae_deltas) if mae_deltas else None,
        methods=tuple(methods),
        errors=tuple(errors),
    )


def _subject_errors_match(
    expected_subjects: object,
    observed_subjects: Sequence[SubjectError],
    tolerance: float,
    code: str,
    errors: list[str],
) -> bool:
    if not isinstance(expected_subjects, (list, tuple)):
        errors.append(f"{code} internal subject_errors is not a list")
        return False
    if len(expected_subjects) != len(observed_subjects):
        errors.append(
            f"{code} subject error count differs: "
            f"internal={len(expected_subjects)} observed={len(observed_subjects)}"
        )
        return False
    matched = True
    for expected, observed in zip(expected_subjects, observed_subjects, strict=True):
        if not isinstance(expected, Mapping):
            matched = False
            errors.append(f"{code} internal subject error row is malformed")
            continue
        if expected.get("participant_id") != observed.participant_id:
            matched = False
            errors.append(f"{code} subject identity differs")
            continue
        expected_clips = expected.get("n_clips")
        if (
            not isinstance(expected_clips, int)
            or isinstance(expected_clips, bool)
            or expected_clips != observed.n_clips
        ):
            matched = False
            errors.append(f"{code} {observed.participant_id} n_clips differs")
        for field in (
            "estimated_cadence_steps_min",
            "reference_cadence_steps_min",
            "abs_error_steps_min",
        ):
            expected_value = expected.get(field)
            observed_value = getattr(observed, field)
            if not (
                isinstance(expected_value, (int, float))
                and not isinstance(expected_value, bool)
                and math.isclose(
                    float(expected_value),
                    float(observed_value),
                    rel_tol=0.0,
                    abs_tol=tolerance,
                )
            ):
                matched = False
                errors.append(f"{code} {observed.participant_id} {field} differs")
    return matched


def _parse_unit_key(unit: EvaluationUnit) -> tuple[str, str]:
    parts = unit.clip_key.split("|")
    if len(parts) != 4:
        raise StageError("stratified", f"cannot parse clip key {unit.clip_key}")
    key_participant, camera_position, walking_direction, _trial = parts
    if key_participant != unit.participant_id:
        raise StageError(
            "stratified",
            f"clip key participant {key_participant} does not match {unit.participant_id}",
        )
    if camera_position not in CAMERA_POSITIONS:
        raise StageError("stratified", f"unknown camera position in {unit.clip_key}")
    if walking_direction not in WALKING_DIRECTIONS:
        raise StageError("stratified", f"unknown walking direction in {unit.clip_key}")
    return camera_position, walking_direction


def _positions(units: Sequence[EvaluationUnit]) -> tuple[tuple[str, str], ...]:
    return tuple(_parse_unit_key(unit) for unit in units)


def _count_participants(units: Sequence[EvaluationUnit]) -> int:
    return len({unit.participant_id for unit in units})


def _validate_references(units: Sequence[EvaluationUnit]) -> None:
    references: dict[str, float] = {}
    for unit in units:
        previous = references.setdefault(unit.participant_id, unit.reference_cadence_steps_min)
        if not math.isclose(
            previous,
            unit.reference_cadence_steps_min,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise StageError(
                "stratified",
                f"{unit.participant_id} has conflicting reference cadences",
            )


def _method_metrics(
    units: Sequence[EvaluationUnit],
    config: EvaluationConfig,
) -> tuple[StratifiedMethodMetrics, ...]:
    participants = _count_participants(units)
    if not units:
        return tuple(
            StratifiedMethodMetrics(
                method=code,
                label=METHOD_DEFINITIONS[code][0],
                status="not_estimable",
                reason="no_clips",
                n_clips=0,
                n_participants=0,
                mae_steps_min=None,
                mae_ci_low_steps_min=None,
                mae_ci_high_steps_min=None,
                worst_subject_mae_steps_min=None,
                subject_errors=(),
            )
            for code in METHOD_CODES
        )

    point: tuple[MethodMetrics, ...] = tuple(
        compute_metrics(units, code, config) for code in METHOD_CODES
    )
    intervals: dict[str, Interval] = {}
    if participants >= 2:
        intervals = {
            row.method: row.mae_steps_min for row in bootstrap_methods(units, METHOD_CODES, config)
        }

    rows: list[StratifiedMethodMetrics] = []
    for metrics in point:
        interval = intervals.get(metrics.method)
        if participants >= 2:
            status: StratificationStatus = "ok"
            reason = None
        else:
            status = "descriptive"
            reason = "fewer_than_two_participants"
        rows.append(
            StratifiedMethodMetrics(
                method=metrics.method,
                label=metrics.label,
                status=status,
                reason=reason,
                n_clips=metrics.n_clips,
                n_participants=metrics.n_subjects,
                mae_steps_min=metrics.mae_steps_min,
                mae_ci_low_steps_min=interval.ci_low if interval is not None else None,
                mae_ci_high_steps_min=interval.ci_high if interval is not None else None,
                worst_subject_mae_steps_min=metrics.worst_subject_mae_steps_min,
                subject_errors=metrics.subject_errors,
            )
        )
    return tuple(rows)


def _cell(
    cell_id: str,
    units: Sequence[EvaluationUnit],
    config: EvaluationConfig,
    *,
    camera_position: str | None,
    walking_direction: str | None,
) -> StratifiedCell:
    return StratifiedCell(
        cell_id=cell_id,
        camera_position=camera_position,
        walking_direction=walking_direction,
        n_clips=len(units),
        n_participants=_count_participants(units),
        methods=_method_metrics(units, config),
    )


def stratify_units(
    units: Sequence[EvaluationUnit],
    config: EvaluationConfig | None = None,
) -> StratifiedReport:
    """Split complete-case units by camera and direction and report every cell."""

    config = config or EvaluationConfig()
    rows = tuple(units)
    if not rows:
        raise StageError("stratified", "cannot stratify an empty evaluation set")
    keys = [row.clip_key for row in rows]
    if len(set(keys)) != len(keys):
        raise StageError("stratified", "duplicate clip key in evaluation units")
    _validate_references(rows)

    positions = _positions(rows)
    cells: list[StratifiedCell] = []
    missing: list[str] = []
    for camera in CAMERA_POSITIONS:
        for direction in WALKING_DIRECTIONS:
            selected = [
                unit
                for unit, position in zip(rows, positions, strict=True)
                if position == (camera, direction)
            ]
            cell_id = f"{camera}x{direction}"
            if not selected:
                missing.append(cell_id)
            cells.append(
                _cell(
                    cell_id,
                    selected,
                    config,
                    camera_position=camera,
                    walking_direction=direction,
                )
            )

    camera_marginals = tuple(
        _cell(
            f"camera={camera}",
            [unit for unit, position in zip(rows, positions, strict=True) if position[0] == camera],
            config,
            camera_position=camera,
            walking_direction=None,
        )
        for camera in CAMERA_POSITIONS
    )
    direction_marginals = tuple(
        _cell(
            f"direction={direction}",
            [
                unit
                for unit, position in zip(rows, positions, strict=True)
                if position[1] == direction
            ],
            config,
            camera_position=None,
            walking_direction=direction,
        )
        for direction in WALKING_DIRECTIONS
    )
    overall = _cell(
        "overall",
        rows,
        config,
        camera_position=None,
        walking_direction=None,
    )
    return StratifiedReport(
        config=config,
        cells=tuple(cells),
        camera_marginals=camera_marginals,
        direction_marginals=direction_marginals,
        overall=overall,
        n_clips=len(rows),
        n_participants=_count_participants(rows),
        missing_cells=tuple(missing),
    )
