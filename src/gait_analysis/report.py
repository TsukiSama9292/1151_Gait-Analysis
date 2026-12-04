"""Typed report data and the single source of deck numbers.

The report builder consumes canonical artefacts, refuses incomplete or dirty
runs, and emits :class:`ReportData` plus a flat ``deck_numbers`` registry. Every
number records the artefact, run id, field path, and artefact hash it came from.
The deck builder formats those values; it never reads a raw result file or
hard-codes a measurement.

Pure data assembly lives here. File loading, manifest checks, and JSON writing
live in the runner so the builder can be tested with fake artefacts.
"""

from __future__ import annotations

import hashlib
import math
import re
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass, replace
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from .errors import StageError

SECTION_ORDER = (
    "cover",
    "toc",
    "purpose",
    "motivation",
    "methods",
    "results",
    "limitations",
    "conclusion",
    "references",
    "closing",
)
CONTENT_SECTIONS = (
    "purpose",
    "motivation",
    "methods",
    "results",
    "limitations",
    "conclusion",
    "references",
)
SECTION_TITLES = {
    "cover": "首頁",
    "toc": "目錄",
    "purpose": "研究目的",
    "motivation": "研究動機",
    "methods": "研究方法",
    "results": "研究成果與貢獻",
    "limitations": "研究限制",
    "conclusion": "結論",
    "references": "參考文獻",
    "closing": "尾頁",
}
MIN_DECK_PAGES = 20
MAX_DECK_PAGES = 27
REQUIRED_ARTIFACTS = ("internal", "reliability", "fusion", "stress_pose", "transport")
SHOULD_ARTIFACTS = {
    "windows": "window_sweep",
    "camera_stratified": "camera_stratified",
    "agreement": "agreement",
}
GATE_CODES = ("G1", "G2", "G3", "G4", "S1", "S2")
GATE_STATUSES = {"pass", "fail", "not_estimable"}
PLACEHOLDER_PATTERN = re.compile(r"\{([a-z0-9_]+)\}")
PanelName = Literal["windows", "camera_stratified", "agreement"]


@dataclass(frozen=True)
class Artifact:
    """A canonical artefact loaded from disk, with its manifest and hashes."""

    name: str
    payload: Mapping[str, Any]
    manifest: Mapping[str, Any]
    path: str
    sha256: str
    manifest_sha256: str


@dataclass(frozen=True)
class ReadinessSource:
    """The dataset-readiness matrix document and its verified text."""

    path: str
    sha256: str
    text: str


@dataclass(frozen=True)
class SourceRef:
    artifact: str
    run_id: str
    field_path: str
    sha256: str | None = None
    git_commit: str | None = None
    config_sha256: str | None = None
    derivation: str | None = None


@dataclass(frozen=True)
class NumberRecord:
    key: str
    value: float | int
    unit: str | None
    source: SourceRef
    format: str | None = None


@dataclass(frozen=True)
class PanelStatus:
    panel: str
    enabled: bool
    reason: str | None
    run_id: str | None


@dataclass(frozen=True)
class TocEntry:
    section: str
    title: str
    start_page: int


@dataclass(frozen=True)
class DeckPagePlan:
    """The final number of slides owned by every deck section.

    The report builder and the deck builder both take this object. Counts are
    structural choices, not measurements; the canonical counts are derived from
    :data:`CANONICAL_DECK_LAYOUT` so the two builders cannot drift apart.
    """

    cover: int
    toc: int
    purpose: int
    motivation: int
    methods: int
    results: int
    limitations: int
    conclusion: int
    references: int
    closing: int

    def __post_init__(self) -> None:
        for name in SECTION_ORDER:
            count = getattr(self, name)
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise StageError("report", f"section {name} page count must be a positive integer")
        counts = self.counts()
        for name in ("cover", "toc", "closing"):
            if counts[name] != 1:
                raise StageError("report", f"section {name} must own exactly one slide")
        if not MIN_DECK_PAGES <= self.total_pages <= MAX_DECK_PAGES:
            raise StageError(
                "report",
                f"deck has {self.total_pages} pages; expected {MIN_DECK_PAGES}-{MAX_DECK_PAGES}",
            )

    def counts(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in SECTION_ORDER}

    @property
    def total_pages(self) -> int:
        return sum(self.counts().values())

    @classmethod
    def from_counts(cls, counts: Mapping[str, int]) -> DeckPagePlan:
        extra = set(counts) - set(SECTION_ORDER)
        missing = set(SECTION_ORDER) - set(counts)
        if extra or missing:
            raise StageError(
                "report",
                f"page plan must contain exactly the ten sections; "
                f"missing={sorted(missing)} extra={sorted(extra)}",
            )
        return cls(**{name: counts[name] for name in SECTION_ORDER})


@dataclass(frozen=True)
class Section:
    name: str
    title: str
    content: tuple[str, ...]
    sources: tuple[SourceRef, ...]
    visual_ids: tuple[str, ...]
    number_keys: tuple[str, ...] = ()


# The single structural source for deck pagination: how each report section is
# split into slides and which registered visuals sit on each slide. Counts are
# derived from this layout by :data:`CANONICAL_PAGE_PLAN`, never repeated in a
# separate config file.
CANONICAL_DECK_LAYOUT: Mapping[str, Mapping[str, Any]] = {
    "purpose": {
        "content": ((0, 1, 2),),
        "visuals": (("four_layer_diagram", "dataset_readiness_matrix"),),
    },
    "motivation": {
        "content": ((0, 1, 2),),
        "visuals": (("model_disagreement", "synthetic_skeleton"),),
    },
    "methods": {
        "content": ((0, 1), (2, 3), (4, 5, 6, 7), (8, 9)),
        "visuals": (
            ("pipeline_diagram", "folder_tree"),
            ("csv_schema", "manifest_schema"),
            ("camera_stratified", "synthetic_skeleton"),
            ("transport_harness",),
        ),
    },
    "results": {
        "content": (
            (0, 1),
            (10,),
            (2,),
            (3, 4),
            (5, 6),
            (7,),
            (8,),
            (9,),
            (11,),
        ),
        "visuals": (
            ("mae_dot_plot", "per_subject_errors"),
            ("camera_stratified",),
            ("reliability_ranking", "calibration_bins"),
            ("coverage_curve", "bland_altman"),
            ("trust_checklist", "coverage_curve"),
            ("stress_family_plot",),
            ("window_curve", "stress_family_plot"),
            ("agreement_scatter",),
            ("transport_dumbbell", "agreement_scatter"),
        ),
    },
    "limitations": {
        "content": ((0, 1, 2), (3, 4, 5, 6), (7, 8, 9)),
        "visuals": (
            ("dataset_readiness_matrix",),
            ("coverage_curve",),
            ("transport_dumbbell",),
        ),
    },
    "conclusion": {
        "content": ((0, 1, 2),),
        "visuals": (("trust_checklist",),),
    },
    "references": {
        "content": "all",
        "visuals": (("provenance_manifest",),),
    },
}


def _layout_page_count(layout: Mapping[str, Any]) -> int:
    content = layout["content"]
    return 1 if content == "all" else len(content)


CANONICAL_PAGE_PLAN = DeckPagePlan.from_counts(
    {
        "cover": 1,
        "toc": 1,
        **{name: _layout_page_count(CANONICAL_DECK_LAYOUT[name]) for name in CONTENT_SECTIONS},
        "closing": 1,
    }
)


@dataclass(frozen=True)
class DatasetSummary:
    n_participants: int
    n_clips: int
    n_complete_case_clips: int
    n_complete_case_participants: int
    n_models: int
    source: SourceRef


@dataclass(frozen=True)
class SubjectError:
    participant_id: str
    n_clips: int
    estimated_cadence_steps_min: float
    reference_cadence_steps_min: float
    abs_error_steps_min: float
    source: SourceRef


@dataclass(frozen=True)
class MethodRow:
    method: str
    label: str
    mae_steps_min: float
    ci_low_steps_min: float | None
    ci_high_steps_min: float | None
    pearson_r: float
    bias_steps_min: float
    loa_low_steps_min: float
    loa_high_steps_min: float
    worst_participant_mae_steps_min: float
    n_participants: int
    n_clips: int
    is_oracle: bool
    subject_errors: tuple[SubjectError, ...]
    source: SourceRef


@dataclass(frozen=True)
class HeadToHeadRow:
    method: str
    reference_method: str
    n_participants: int
    mae_difference_steps_min: float
    wins: int
    ties: int
    losses: int
    verdict: str
    source: SourceRef


@dataclass(frozen=True)
class GateRow:
    gate: str
    description: str
    status: str
    value: float | None
    threshold: float
    comparator: str
    unit: str
    n: int | None
    reason: str | None
    source: SourceRef


@dataclass(frozen=True)
class CalibrationBin:
    bin_index: int
    n: int
    sigma_median_steps_min: float
    abs_error_median_steps_min: float
    abs_error_q1_steps_min: float
    abs_error_q3_steps_min: float
    source: SourceRef


@dataclass(frozen=True)
class ReliabilityPoint:
    """One out-of-fold prediction behind the reliability ranking."""

    clip_key: str
    participant_id: str
    model: str
    sigma_hat_steps_min: float
    abs_error_steps_min: float
    source: SourceRef


@dataclass(frozen=True)
class ReliabilitySummary:
    overall_spearman: float
    within_subject_spearman: float
    overall_ci_low: float
    overall_ci_high: float
    within_ci_low: float
    within_ci_high: float
    meets_g4: bool
    g4_threshold: float
    n_predictions: int
    n_participants: int
    bins: tuple[CalibrationBin, ...]
    source: SourceRef
    points: tuple[ReliabilityPoint, ...]

    def __post_init__(self) -> None:
        if len(self.points) != self.n_predictions:
            raise StageError(
                "report",
                f"reliability has {len(self.points)} prediction rows but reports "
                f"n={self.n_predictions}",
            )
        for point in self.points:
            if not point.clip_key or not point.participant_id or not point.model:
                raise StageError("report", "reliability prediction row has an empty identifier")
            if not math.isfinite(point.sigma_hat_steps_min) or not math.isfinite(
                point.abs_error_steps_min
            ):
                raise StageError("report", "reliability prediction row has a non-finite value")


@dataclass(frozen=True)
class CoveragePoint:
    kind: str
    coverage: float
    n_clips: int
    n_participants: int
    p2_mae_steps_min: float
    median3_mae_steps_min: float
    detectron_mae_steps_min: float
    p2_minus_median3_steps_min: float
    source: SourceRef


@dataclass(frozen=True)
class FalseConfidenceSummary:
    numerator_clips: int
    denominator_clips: int
    rate: float
    threshold_steps_min: float
    min_ess: float
    source: SourceRef


@dataclass(frozen=True)
class CoverageSummary:
    target: float
    actual_coverage: float
    primary_coverage: float
    retained_clips: int
    primary_clips: int
    eligible_clips: int
    excluded_participants: int
    participant_exclusion_fraction: float
    shortfall: bool
    curve_universe_clips: int
    curve_universe_participants: int
    points: tuple[CoveragePoint, ...]
    false_confidence: FalseConfidenceSummary
    source: SourceRef


@dataclass(frozen=True)
class StressCondition:
    condition_id: str
    family: str
    description: str
    best_method: str
    best_label: str
    best_mae_steps_min: float
    p2_mae_steps_min: float
    p2_rank: float
    top_method_changed: bool
    n_clips_accepted: int
    n_clips_total: int
    source: SourceRef


@dataclass(frozen=True)
class StressSummary:
    n_conditions: int
    best_method: str
    best_label: str
    best_mae_steps_min: float
    clean_parity_match: bool
    n_ranking_changes: int
    p2_mae_min_steps_min: float
    p2_mae_max_steps_min: float
    worst_condition_id: str
    detectron_top_count: int
    p2_top_count: int
    p2_mean_rank: float
    p2_worst_rank: float
    conditions: tuple[StressCondition, ...]
    source: SourceRef


@dataclass(frozen=True)
class WindowCheck:
    condition_id: str
    duration_s: float
    position: str
    failure_rate_all: float
    failure_rate_evaluable: float | None
    n_attempted: int | None
    n_ok: int | None
    n_evaluable: int | None
    n_too_short: int | None
    observed_stride_cycles_median: float | None
    worst_model: str
    worst_model_mae_steps_min: float
    worst_paired_model: str
    worst_paired_mae_steps_min: float
    coverage_complete: bool
    paired_coverage_complete: bool
    satisfies: bool
    source: SourceRef


@dataclass(frozen=True)
class WindowCondition:
    position: str
    tolerance_failure_rate_max: float
    tolerance_mae_max_steps_min: float
    tolerance_paired_mae_max_steps_min: float
    checks: tuple[WindowCheck, ...]
    selected_duration_s: float | None
    selected_condition_ids: tuple[str, ...]
    equivalent_stride_cycles_median: float | None
    conclusion: str
    source: SourceRef


@dataclass(frozen=True)
class WindowSummary:
    n_conditions: int
    durations_s: tuple[float, ...]
    selected_duration_s: float | None
    selected_condition_ids: tuple[str, ...]
    first_complete_coverage_duration_s: float | None
    first_complete_coverage_worst_model_mae_steps_min: float | None
    first_complete_coverage_worst_paired_mae_steps_min: float | None
    first_satisfying_duration_s: float | None
    analysis_role: str
    event_min_stride_intervals: int
    event_min_events_per_side: int
    conditions: tuple[WindowCondition, ...]
    source: SourceRef


@dataclass(frozen=True)
class CameraMethod:
    method: str
    label: str
    status: str
    reason: str | None
    mae_steps_min: float | None
    ci_low_steps_min: float | None
    ci_high_steps_min: float | None
    worst_participant_mae_steps_min: float | None
    n_participants: int
    n_clips: int
    source: SourceRef


@dataclass(frozen=True)
class CameraRow:
    camera: str
    n_clips: int
    n_participants: int
    methods: tuple[CameraMethod, ...]
    source: SourceRef


@dataclass(frozen=True)
class CameraDirectionRow:
    direction: str
    n_clips: int
    n_participants: int
    methods: tuple[CameraMethod, ...]
    source: SourceRef


@dataclass(frozen=True)
class CameraCell:
    cell_id: str
    camera: str
    direction: str
    n_clips: int
    n_participants: int
    methods: tuple[CameraMethod, ...]
    source: SourceRef


@dataclass(frozen=True)
class CameraSummary:
    n_clips: int
    n_participants: int
    analysis_role: str
    camera_view: str
    calibration_status: str
    rows: tuple[CameraRow, ...]
    directions: tuple[CameraDirectionRow, ...]
    cells: tuple[CameraCell, ...]
    source: SourceRef


@dataclass(frozen=True)
class AgreementPoint:
    clip_key: str
    participant_id: str
    cadence_range_steps_min: float
    max_abs_error_steps_min: float
    common_mode_failure: bool
    common_mode_risk: bool
    source: SourceRef


@dataclass(frozen=True)
class AgreementSummary:
    n_clips: int
    n_participants: int
    overall_spearman: float
    overall_ci_low: float
    overall_ci_high: float
    within_subject_spearman: float
    within_ci_low: float
    within_ci_high: float
    median_cadence_range_steps_min: float
    median_max_abs_error_steps_min: float
    n_common_mode_cases: int
    common_mode_failure_rate: float | None
    common_mode_threshold_steps_min: float
    common_mode_min_ess: float
    n_heuristic_flags_total: int
    n_heuristic_flags_complete_case: int
    detection_status: str
    analysis_role: str
    points: tuple[AgreementPoint, ...]
    source: SourceRef


@dataclass(frozen=True)
class RepresentativeClip:
    clip_key: str
    models: tuple[str, ...]
    reference_cadence_steps_min: float
    cadence_steps_min: tuple[float, ...]
    cadence_range_steps_min: float
    max_abs_error_steps_min: float
    selection_rule: str
    source: SourceRef


@dataclass(frozen=True)
class TransportParticipant:
    participant_id: str
    n_target_clips: int
    n_directions: int
    cross_camera_mae_steps_min: float
    same_camera_mae_steps_min: float
    delta_mae_steps_min: float
    source: SourceRef


@dataclass(frozen=True)
class MissingDataSummary:
    n_fusion_clips: int
    n_complete_case_clips: int
    n_incomplete_clips: int
    complete_fraction: float
    source: SourceRef


@dataclass(frozen=True)
class MeasurementScope:
    camera_view: str
    frame_rate_hz: float | None
    calibration_status: str
    coordinate_frame: str
    missing_data: MissingDataSummary
    source: SourceRef


@dataclass(frozen=True)
class TransportSummary:
    overall_status: str
    t1_status: str
    t1_spearman: float | None
    t1_ci_low: float | None
    t1_ci_high: float | None
    t1_within_spearman: float | None
    t1_threshold: float
    t1_n_clips: int
    t1_n_participants: int
    t2_status: str
    t2_target_coverage: float
    t2_target_retained: int
    t2_retained_clips: int
    t2_coverage: float
    t2_n_clips: int
    t2_retained_participants: int
    t2_primary_participants: int
    t2_n_participants: int
    t2_ess_excluded: int
    t2_common_mode_excluded: int
    t2_both_excluded: int
    t2_rank_excluded: int
    t3_status: str
    t3_median_delta_mae: float | None
    t3_ci_low: float | None
    t3_ci_high: float | None
    t3_n_participants: int
    t3_n_positive: int
    t3_n_negative: int
    t3_n_zero: int
    participants: tuple[TransportParticipant, ...]
    source: SourceRef


@dataclass(frozen=True)
class ReadinessRow:
    dataset: str
    models: str
    source_rgb: str
    reference: str
    full_scheme_testable: str
    answers: str
    source: str
    source_sha256: str
    source_anchor: str


@dataclass(frozen=True)
class ChecklistRow:
    item: str
    action: str
    grade: str
    evidence: str
    source: SourceRef


@dataclass(frozen=True)
class Provenance:
    run_id: str
    artifact_role: str
    git_dirty: bool
    code_commit: str
    generated_at_utc: str
    artifacts: tuple[SourceRef, ...]
    config_sha256: str
    uv_lock_sha256: str


@dataclass(frozen=True)
class ReportData:
    title: str
    subtitle: str
    thesis: str
    sections: tuple[Section, ...]
    toc: tuple[TocEntry, ...]
    dataset: DatasetSummary
    scope: MeasurementScope
    methods: tuple[MethodRow, ...]
    head_to_head: tuple[HeadToHeadRow, ...]
    gates: tuple[GateRow, ...]
    reliability: ReliabilitySummary
    coverage: CoverageSummary
    stress: StressSummary
    window: WindowSummary | None
    camera: CameraSummary | None
    agreement: AgreementSummary | None
    representative_clip: RepresentativeClip | None
    transport: TransportSummary
    readiness: tuple[ReadinessRow, ...]
    checklist: tuple[ChecklistRow, ...]
    limitations: tuple[str, ...]
    references: tuple[str, ...]
    provenance: Provenance
    numbers: Mapping[str, NumberRecord] = field(default_factory=dict)
    panels: tuple[PanelStatus, ...] = ()

    def number_text(self, key: str) -> str:
        try:
            record = self.numbers[key]
        except KeyError as exc:
            raise StageError("report", f"report has no deck number {key}") from exc
        return format_number(record)

    def section(self, name: str) -> Section:
        for section in self.sections:
            if section.name == name:
                return section
        raise StageError("report", f"report has no section {name}")

    def with_toc(self, section_page_counts: Mapping[str, int]) -> ReportData:
        """Return a copy with TOC start pages from final per-section page counts."""

        return replace(self, toc=assign_toc_pages(section_page_counts))


def format_number(record: NumberRecord) -> str:
    value = record.value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StageError("report", f"deck number {record.key} is not numeric")
    if not math.isfinite(float(value)):
        raise StageError("report", f"deck number {record.key} is not finite")
    if record.format == "percent":
        text = f"{float(value) * 100:.1f}".rstrip("0").rstrip(".")
        return f"{text}%" if record.unit is None else f"{text}% {record.unit}"
    if record.format is not None:
        raise StageError("report", f"deck number {record.key} has unknown format {record.format!r}")
    text = str(value) if isinstance(value, int) else f"{value:.2f}"
    if record.unit:
        return f"{text} {record.unit}"
    return text


def _placeholder(key: str) -> str:
    return "{" + key + "}"


def _render_content(text: str, numbers: Mapping[str, NumberRecord]) -> str:
    def replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in numbers:
            raise StageError("report", f"section references unknown number {key}")
        return format_number(numbers[key])

    return PLACEHOLDER_PATTERN.sub(replace, text)


def _guard(label: str, func: Callable[..., Any], *args: Any) -> Any:
    """Turn missing or malformed artefact fields into a typed report failure."""

    try:
        return func(*args)
    except StageError:
        raise
    except (KeyError, IndexError, StopIteration, TypeError, ValueError, ZeroDivisionError) as exc:
        raise StageError("report", f"cannot build {label}: {exc}") from exc


def build_report_data(
    artifacts: Mapping[str, Artifact],
    *,
    run_id: str,
    generated_at_utc: str,
    code_commit: str,
    config_sha256: str,
    panel_config: Mapping[str, bool],
    uv_lock_sha256: str,
    readiness_source: ReadinessSource,
    page_plan: DeckPagePlan,
    git_dirty: bool,
    title: str = "從姿勢估計到步態測量",
    subtitle: str = "TOAGA 高齡者步頻分析的可重現性、不確定性與邊界",
    thesis: str = (
        "視覺步態分析可以提供可重現的測量與不確定性，"
        "但在這個資料集與樣本規模下，不能支持診斷或臨床決策。"
    ),
) -> ReportData:
    """Validate canonical inputs and assemble the typed report payload."""

    if not generated_at_utc:
        raise StageError("report", "generated_at_utc is required")
    if not code_commit:
        raise StageError("report", "code_commit is required")
    if not config_sha256:
        raise StageError("report", "config_sha256 is required")
    if not run_id:
        raise StageError("report", "run_id is required")
    if not uv_lock_sha256:
        raise StageError("report", "uv_lock_sha256 is required")
    if not readiness_source.path or not readiness_source.sha256 or not readiness_source.text:
        raise StageError("report", "readiness_source path, sha256, and text are required")
    if not title.strip() or not subtitle.strip() or not thesis.strip():
        raise StageError("report", "title, subtitle, and thesis are required")
    if git_dirty:
        raise StageError("report", "a dirty report run cannot be canonical")

    _require_artifacts(artifacts)
    panels = _resolve_panels(artifacts, panel_config)
    if page_plan == CANONICAL_PAGE_PLAN:
        disabled = [name for name, status in panels.items() if not status.enabled]
        if disabled:
            raise StageError(
                "report",
                "canonical deck layout requires every Should panel; disabled: "
                f"{', '.join(disabled)}; use a non-canonical page plan",
            )
    internal = artifacts["internal"]
    reliability = artifacts["reliability"]
    fusion = artifacts["fusion"]
    stress = artifacts["stress_pose"]
    transport = artifacts["transport"]

    _validate_internal(internal)
    _validate_reliability(reliability)
    _validate_fusion(fusion)
    _validate_stress(stress)
    _validate_transport(transport)
    _validate_sources(
        artifacts,
        panels,
        reliability=reliability,
        internal=internal,
        fusion=fusion,
        stress=stress,
        transport=transport,
    )
    if panels["agreement"].enabled:
        _validate_agreement(artifacts["agreement"])
    if panels["windows"].enabled:
        _validate_window(artifacts["window_sweep"])
    if panels["camera_stratified"].enabled:
        _validate_camera_stratified(artifacts["camera_stratified"])

    numbers: dict[str, NumberRecord] = {}
    dataset = _guard("dataset summary", _dataset_summary, internal, numbers)
    scope = _guard("measurement scope", _measurement_scope, transport, numbers)
    methods = _guard("method accuracy rows", _method_rows, internal, numbers)
    head_to_head = _guard("head-to-head rows", _head_to_head_rows, internal, numbers)
    gates = _guard("gate rows", _gate_rows, internal, numbers)
    reliability_summary = _guard(
        "reliability summary", _reliability_summary, internal, reliability, numbers
    )
    coverage = _guard("coverage summary", _coverage_summary, internal, numbers)
    stress_summary = _guard("stress summary", _stress_summary, stress, numbers)
    window_summary = (
        _guard("window summary", _window_summary, artifacts["window_sweep"], numbers)
        if panels["windows"].enabled
        else None
    )
    camera_summary = (
        _guard("camera summary", _camera_summary, artifacts["camera_stratified"], numbers)
        if panels["camera_stratified"].enabled
        else None
    )
    agreement_summary = (
        _guard("agreement summary", _agreement_summary, artifacts["agreement"], numbers)
        if panels["agreement"].enabled
        else None
    )
    representative_clip = (
        _guard("representative clip", _representative_clip, artifacts["agreement"], numbers)
        if panels["agreement"].enabled
        else None
    )
    transport_summary = _guard("transport summary", _transport_summary, transport, numbers)
    readiness = _guard("readiness matrix", _readiness_rows, readiness_source)
    checklist = _guard(
        "trust checklist",
        _checklist_rows,
        panels,
        numbers,
        dataset,
        methods,
        head_to_head,
        window_summary,
        agreement_summary,
        transport_summary,
        stress_summary,
    )
    limitations = _guard(
        "limitations",
        _limitations,
        numbers,
        dataset,
        coverage,
        agreement_summary,
        window_summary,
        camera_summary,
        panels,
        transport_summary,
    )
    references = _references()
    provenance = _provenance(
        run_id,
        "canonical",
        git_dirty,
        generated_at_utc,
        code_commit,
        config_sha256,
        uv_lock_sha256,
        _enabled_artifacts(artifacts, panels),
    )
    sections = _guard(
        "report sections",
        _sections,
        numbers,
        dataset,
        scope,
        methods,
        head_to_head,
        gates,
        reliability_summary,
        coverage,
        stress_summary,
        window_summary,
        camera_summary,
        agreement_summary,
        representative_clip,
        transport_summary,
        limitations,
        references,
        title,
        subtitle,
        thesis,
    )
    toc = assign_toc_pages(page_plan.counts())
    _validate_sections(sections, numbers)
    _validate_toc(toc)
    _validate_numbers(numbers, artifacts)
    report = ReportData(
        title=title,
        subtitle=subtitle,
        thesis=thesis,
        sections=sections,
        toc=toc,
        dataset=dataset,
        scope=scope,
        methods=methods,
        head_to_head=head_to_head,
        gates=gates,
        reliability=reliability_summary,
        coverage=coverage,
        stress=stress_summary,
        window=window_summary,
        camera=camera_summary,
        agreement=agreement_summary,
        representative_clip=representative_clip,
        transport=transport_summary,
        readiness=readiness,
        checklist=checklist,
        limitations=limitations,
        references=references,
        provenance=provenance,
        numbers=numbers,
        panels=tuple(panels.values()),
    )
    _validate_source_refs(report)
    return report


def assign_toc_pages(section_page_counts: Mapping[str, int]) -> tuple[TocEntry, ...]:
    """Assign start pages from per-section slide counts.

    The caller passes how many slides each section owns, in final deck order.
    The function fails if a section is missing, has no slides, or the plan has
    keys that are not report sections.
    """

    extra = set(section_page_counts) - set(SECTION_ORDER)
    if extra:
        raise StageError("report", f"toc plan has unknown sections: {sorted(extra)}")
    page = 1
    entries: list[TocEntry] = []
    for name in SECTION_ORDER:
        if name not in section_page_counts:
            raise StageError("report", f"toc is missing section {name}")
        count = section_page_counts[name]
        if not isinstance(count, int) or isinstance(count, bool):
            raise StageError("report", f"section {name} page count is not an integer")
        if count < 1:
            raise StageError("report", f"section {name} has no slides")
        if name in CONTENT_SECTIONS:
            entries.append(TocEntry(section=name, title=SECTION_TITLES[name], start_page=page))
        page += count
    return tuple(entries)


ENVELOPE_KEYS = frozenset(
    {
        "run_id",
        "created_at_utc",
        "git_commit",
        "git_dirty",
        "uv_lock_sha256",
        "config",
        "config_sha256",
        "artifact_role",
    }
)


def report_to_payload(report: ReportData) -> dict[str, Any]:
    """Serialize a report for ``deck_numbers.json``."""

    return asdict(report)


def report_from_payload(payload: Mapping[str, Any]) -> ReportData:
    """Rehydrate the typed report from ``deck_numbers.json``.

    The builder writes report fields plus a run envelope (run_id, commit, hashes,
    artifact role). The reader accepts either form and rejects an envelope that
    disagrees with the report provenance.
    """

    body = dict(payload)
    envelope = {key: body.pop(key) for key in ENVELOPE_KEYS if key in body}
    report = _decode_dataclass(ReportData, body)
    _validate_envelope(report.provenance, envelope)
    _validate_source_refs(report)
    for key, record in report.numbers.items():
        if record.key != key:
            raise StageError("report", f"deck number {key} carries a different record key")
        if not record.source.artifact or not record.source.run_id or not record.source.field_path:
            raise StageError("report", f"deck number {key} has an incomplete source")
        if not record.source.sha256:
            raise StageError("report", f"deck number {key} has no artefact hash")
        if isinstance(record.value, bool) or not math.isfinite(float(record.value)):
            raise StageError("report", f"deck number {key} is not finite")
    _validate_sections(report.sections, report.numbers)
    if not report.toc:
        raise StageError("report", "serialized report has no table of contents")
    _validate_toc(report.toc)
    return report


def _validate_envelope(provenance: Provenance, envelope: Mapping[str, Any]) -> None:
    checks = (
        ("run_id", provenance.run_id),
        ("git_commit", provenance.code_commit),
        ("git_dirty", provenance.git_dirty),
        ("config_sha256", provenance.config_sha256),
        ("uv_lock_sha256", provenance.uv_lock_sha256),
        ("artifact_role", provenance.artifact_role),
    )
    for key, expected in checks:
        if key in envelope and envelope[key] != expected:
            raise StageError(
                "report",
                f"deck envelope {key}={envelope[key]!r} disagrees with provenance {expected!r}",
            )


def _decode_dataclass(cls: type, payload: Any) -> Any:
    """Rebuild a nested dataclass from its JSON representation."""

    if not isinstance(payload, Mapping):
        raise StageError("report", f"serialized {cls.__name__} is not an object")
    expected = set(cls.__dataclass_fields__)
    unknown = set(payload) - expected
    if unknown:
        raise StageError("report", f"serialized {cls.__name__} has unknown fields: {unknown}")
    missing = expected - set(payload)
    if missing:
        raise StageError(
            "report",
            f"serialized {cls.__name__} is missing fields: {sorted(missing)}",
        )
    hints = get_type_hints(cls)
    return cls(
        **{name: _decode_value(hints[name], payload[name]) for name in expected if name in payload}
    )


def _decode_value(annotation: Any, value: Any) -> Any:
    if value is None:
        return None
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is types.UnionType or origin is Union:
        candidates = [arg for arg in args if arg is not type(None)]
        if len(candidates) == 1:
            return _decode_value(candidates[0], value)
        if all(candidate in (int, float) for candidate in candidates):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise StageError("report", f"cannot decode numeric value {value!r}")
            return value
        raise StageError("report", f"cannot decode union annotation {annotation!r}")
    if origin is tuple:
        item_type = args[0] if len(args) == 2 and args[1] is Ellipsis else args[0]
        return tuple(_decode_value(item_type, item) for item in value)
    if origin in (dict, Mapping):
        _, value_type = args
        return {str(key): _decode_value(value_type, item) for key, item in value.items()}
    if is_dataclass(annotation):
        return _decode_dataclass(annotation, value)
    return value


def resolve_field_path(payload: Any, field_path: str) -> Any:
    """Resolve a dotted field path with list selectors.

    Supported selectors are ``[index]``, ``[key=value]``, and ``[]`` (wildcard).
    Wildcard resolution returns one value per item and maps missing branches to
    ``None`` so callers can aggregate optional fields such as ``vs_control``.
    """

    if not field_path:
        raise StageError("report", "field path is empty")
    try:
        segments = _split_field_path(field_path)
        return _resolve_segments(payload, segments, field_path)
    except StageError:
        raise
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise StageError("report", f"cannot resolve field path {field_path!r}: {exc}") from exc


def _split_field_path(field_path: str) -> tuple[str, ...]:
    segments: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(field_path):
        if char == "[":
            depth += 1
        elif char == "]":
            depth -= 1
            if depth < 0:
                raise StageError("report", f"unbalanced field path {field_path!r}")
        elif char == "." and depth == 0:
            segments.append(field_path[start:index])
            start = index + 1
    if depth != 0:
        raise StageError("report", f"unbalanced field path {field_path!r}")
    segments.append(field_path[start:])
    if any(not segment for segment in segments):
        raise StageError("report", f"empty segment in field path {field_path!r}")
    return tuple(segments)


def _resolve_segments(value: Any, segments: Sequence[str], field_path: str) -> Any:
    if not segments:
        return value
    key, selectors = _parse_segment(segments[0], field_path)
    if key is not None:
        if isinstance(value, list):
            return [_resolve_segments(item, segments, field_path) for item in value]
        if not isinstance(value, Mapping) or key not in value:
            raise StageError("report", f"field path {field_path!r} has no key {key!r}")
        value = value[key]
    for selector in selectors:
        if selector == "":
            if not isinstance(value, list):
                raise StageError("report", f"wildcard in {field_path!r} is not a list")
            return [_resolve_segments_optional(item, segments[1:], field_path) for item in value]
        value = _apply_selector(value, selector, field_path)
    return _resolve_segments(value, segments[1:], field_path)


def _resolve_segments_optional(value: Any, segments: Sequence[str], field_path: str) -> Any:
    try:
        return _resolve_segments(value, segments, field_path)
    except StageError:
        return None


def _parse_segment(segment: str, field_path: str) -> tuple[str | None, tuple[str, ...]]:
    bracket = segment.find("[")
    if bracket == -1:
        return segment, ()
    key = segment[:bracket] or None
    selectors: list[str] = []
    index = bracket
    while index < len(segment):
        if segment[index] != "[":
            raise StageError("report", f"malformed selector in {field_path!r}")
        end = segment.find("]", index + 1)
        if end == -1:
            raise StageError("report", f"unclosed selector in {field_path!r}")
        selectors.append(segment[index + 1 : end])
        index = end + 1
    return key, tuple(selectors)


def _apply_selector(value: Any, selector: str, field_path: str) -> Any:
    if not isinstance(value, list):
        raise StageError("report", f"selector in {field_path!r} is not applied to a list")
    if selector.isdigit():
        index = int(selector)
        if index >= len(value):
            raise StageError("report", f"index {index} is out of range in {field_path!r}")
        return value[index]
    if "=" not in selector:
        raise StageError("report", f"unknown selector {selector!r} in {field_path!r}")
    key, expected = selector.split("=", 1)
    if not key:
        raise StageError("report", f"empty selector key in {field_path!r}")
    for row in value:
        if isinstance(row, Mapping) and str(row.get(key)) == expected:
            return row
    raise StageError("report", f"selector {selector!r} matched nothing in {field_path!r}")


def _resolve_panels(
    artifacts: Mapping[str, Artifact],
    configured: Mapping[str, bool],
) -> dict[str, PanelStatus]:
    missing_config = [panel for panel in SHOULD_ARTIFACTS if panel not in configured]
    if missing_config:
        raise StageError(
            "report",
            f"panel config must explicitly set: {', '.join(missing_config)}",
        )
    statuses: dict[str, PanelStatus] = {}
    for panel, artifact_name in SHOULD_ARTIFACTS.items():
        enabled = configured[panel]
        if not isinstance(enabled, bool):
            raise StageError("report", f"panel config for {panel} must be boolean")
        artifact = artifacts.get(artifact_name)
        if enabled and artifact is None:
            raise StageError(
                "report",
                f"panel {panel} is enabled but canonical artefact {artifact_name} is missing",
            )
        if enabled:
            statuses[panel] = PanelStatus(
                panel=panel,
                enabled=True,
                reason=None,
                run_id=str(artifact.payload.get("run_id")) if artifact else None,
            )
        else:
            statuses[panel] = PanelStatus(
                panel=panel,
                enabled=False,
                reason="disabled by report config",
                run_id=None,
            )
    return statuses


def _require_artifacts(artifacts: Mapping[str, Artifact]) -> None:
    missing = [name for name in REQUIRED_ARTIFACTS if name not in artifacts]
    if missing:
        raise StageError("report", f"missing required artefacts: {', '.join(missing)}")


def _enabled_artifacts(
    artifacts: Mapping[str, Artifact],
    panels: Mapping[str, PanelStatus],
) -> tuple[Artifact, ...]:
    result = [artifacts[name] for name in REQUIRED_ARTIFACTS]
    for panel, artifact_name in SHOULD_ARTIFACTS.items():
        if panels[panel].enabled:
            result.append(artifacts[artifact_name])
    return tuple(result)


def _validate_common(artifact: Artifact) -> None:
    if artifact.payload.get("artifact_role") != "canonical":
        raise StageError("report", f"{artifact.name} artefact is not canonical")
    if artifact.payload.get("git_dirty") is not False:
        raise StageError("report", f"{artifact.name} artefact was produced from a dirty tree")
    if not artifact.payload.get("run_id"):
        raise StageError("report", f"{artifact.name} artefact has no run_id")
    if not artifact.payload.get("git_commit"):
        raise StageError("report", f"{artifact.name} artefact has no git commit")
    if not artifact.payload.get("config_sha256"):
        raise StageError("report", f"{artifact.name} artefact has no config hash")


def _validate_manifest(artifact: Artifact) -> None:
    manifest = artifact.manifest
    for key in ("run_id", "git_commit", "config_sha256", "uv_lock_sha256"):
        if manifest.get(key) != artifact.payload.get(key):
            raise StageError(
                "report",
                f"{artifact.name} manifest {key} does not match its payload",
            )
    if not manifest.get("finished_at_utc"):
        raise StageError("report", f"{artifact.name} manifest has no finished_at_utc")
    outputs = manifest.get("outputs")
    if not isinstance(outputs, list) or not outputs:
        raise StageError("report", f"{artifact.name} manifest has no outputs")
    if not any(
        isinstance(row, Mapping) and row.get("sha256") == artifact.sha256 for row in outputs
    ):
        raise StageError(
            "report",
            f"{artifact.name} artefact hash is not recorded in its manifest",
        )


def _design_complete(artifact: Artifact, path: tuple[str, ...]) -> bool:
    value: Any = artifact.payload
    for key in path:
        if not isinstance(value, Mapping) or key not in value:
            return False
        value = value[key]
    return value is True


def _validate_internal(artifact: Artifact) -> None:
    _validate_common(artifact)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "internal artefact is not design-complete")
    gates = {row.get("gate") for row in artifact.payload.get("gates", [])}
    missing = [code for code in GATE_CODES if code not in gates]
    if missing:
        raise StageError("report", f"internal artefact is missing gates: {', '.join(missing)}")
    for row in artifact.payload["gates"]:
        if row.get("status") not in GATE_STATUSES:
            raise StageError("report", f"gate {row.get('gate')} has no usable status")


def _validate_reliability(artifact: Artifact) -> None:
    _validate_common(artifact)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design_complete",)):
        raise StageError("report", "reliability artefact is not design-complete")
    if not isinstance(artifact.payload.get("overall_spearman"), (int, float)):
        raise StageError("report", "reliability artefact has no overall Spearman rho")
    if not isinstance(artifact.payload.get("within_subject_spearman"), (int, float)):
        raise StageError("report", "reliability artefact has no within-subject Spearman rho")


def _validate_fusion(artifact: Artifact) -> None:
    _validate_common(artifact)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "fusion artefact is not design-complete")


def _validate_stress(artifact: Artifact) -> None:
    _validate_common(artifact)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "stress artefact is not design-complete")
    if artifact.payload.get("clean_parity", {}).get("match") is not True:
        raise StageError("report", "stress artefact clean parity did not match")


def _validate_transport(artifact: Artifact) -> None:
    _validate_common(artifact)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "transport artefact is not design-complete")
    for key in ("t1", "t2", "t3"):
        if not isinstance(artifact.payload.get(key), Mapping):
            raise StageError("report", f"transport artefact has no {key} block")


def _validate_agreement(artifact: Artifact) -> None:
    _validate_common(artifact)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "agreement artefact is not design-complete")
    summary = artifact.payload.get("summary", {})
    for key in ("overall", "within_subject"):
        block = summary.get(key, {})
        if block.get("estimate") is None or block.get("ci_low") is None:
            raise StageError("report", f"agreement {key} interval is not estimable")
    if not isinstance(artifact.payload.get("rows"), list) or not artifact.payload["rows"]:
        raise StageError("report", "agreement artefact has no clip rows")


def _validate_window(artifact: Artifact) -> None:
    _validate_common(artifact)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "window artefact is not design-complete")
    if artifact.payload.get("full_clip_parity", {}).get("match") is not True:
        raise StageError("report", "window artefact full-clip parity did not match")


def _validate_camera_stratified(artifact: Artifact) -> None:
    _validate_common(artifact)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "camera-stratified artefact is not design-complete")
    if artifact.payload.get("internal_parity", {}).get("match") is not True:
        raise StageError("report", "camera-stratified artefact internal parity did not match")


def _validate_sources(
    artifacts: Mapping[str, Artifact],
    panels: Mapping[str, PanelStatus],
    *,
    reliability: Artifact,
    internal: Artifact,
    fusion: Artifact,
    stress: Artifact,
    transport: Artifact,
) -> None:
    pairs = [
        (internal, "source_reliability", reliability),
        (internal, "source_fusion", fusion),
        (stress, "source_reliability", reliability),
        (stress, "source_internal", internal),
        (transport, "source_reliability", reliability),
        (transport, "source_fusion", fusion),
    ]
    if panels["windows"].enabled:
        pairs.append((artifacts["window_sweep"], "source_reliability", reliability))
    if panels["camera_stratified"].enabled:
        camera = artifacts["camera_stratified"]
        pairs.extend(
            (
                (camera, "source_reliability", reliability),
                (camera, "source_fusion", fusion),
                (camera, "source_internal", internal),
            )
        )
    if panels["agreement"].enabled:
        agreement = artifacts["agreement"]
        pairs.extend(
            (
                (agreement, "source_reliability", reliability),
                (agreement, "source_fusion", fusion),
            )
        )
    for consumer, key, source in pairs:
        _check_source(consumer, key, source)


def _check_source(consumer: Artifact, key: str, source: Artifact) -> None:
    block = consumer.payload.get(key)
    if not isinstance(block, Mapping):
        raise StageError("report", f"{consumer.name} artefact has no {key} block")
    if block.get("run_id") != source.payload.get("run_id"):
        raise StageError(
            "report",
            f"{consumer.name}.{key} run_id does not match the supplied {source.name} artefact",
        )
    if block.get("sha256") is None:
        raise StageError("report", f"{consumer.name}.{key} has no sha256")
    if block.get("sha256") != source.sha256:
        raise StageError(
            "report",
            f"{consumer.name}.{key} sha256 does not match the supplied {source.name} artefact",
        )


def _source(artifact: Artifact, field_path: str, derivation: str | None = None) -> SourceRef:
    return SourceRef(
        artifact=artifact.name,
        run_id=str(artifact.payload["run_id"]),
        field_path=field_path,
        sha256=artifact.sha256,
        git_commit=str(artifact.payload.get("git_commit") or "") or None,
        config_sha256=str(artifact.payload.get("config_sha256") or "") or None,
        derivation=derivation,
    )


def _record(
    numbers: dict[str, NumberRecord],
    key: str,
    value: float | int,
    unit: str | None,
    source: SourceRef,
    *,
    format: str | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StageError("report", f"deck number {key} is not numeric")
    if not math.isfinite(float(value)):
        raise StageError("report", f"deck number {key} is not finite")
    if format not in (None, "percent"):
        raise StageError("report", f"deck number {key} has unknown format {format!r}")
    if key in numbers:
        raise StageError("report", f"duplicate deck number key: {key}")
    numbers[key] = NumberRecord(key=key, value=value, unit=unit, source=source, format=format)


def _method_row(rows: Sequence[Mapping[str, Any]], method: str) -> Mapping[str, Any]:
    for row in rows:
        if row.get("method") == method:
            return row
    raise StageError("report", f"artefact has no method row {method}")


def _find_row(
    rows: Sequence[Mapping[str, Any]],
    key: str,
    value: str,
    label: str,
) -> Mapping[str, Any]:
    for row in rows:
        if str(row.get(key)) == value:
            return row
    raise StageError("report", f"artefact has no {label} {value}")


def _dataset_summary(internal: Artifact, numbers: dict[str, NumberRecord]) -> DatasetSummary:
    payload = internal.payload
    design = payload["design"]
    source = _source(internal, "design.observed_participants")
    dataset = DatasetSummary(
        n_participants=int(design["observed_participants"]),
        n_clips=int(payload["n_clips_all"]),
        n_complete_case_clips=int(payload["n_complete_case_clips"]),
        n_complete_case_participants=int(payload["n_complete_case_subjects"]),
        n_models=len(payload["config"]["models"]),
        source=source,
    )
    _record(numbers, "n_participants", dataset.n_participants, "位", source)
    _record(
        numbers,
        "n_clips",
        dataset.n_clips,
        "clips",
        _source(internal, "n_clips_all"),
    )
    _record(
        numbers,
        "n_complete_case_clips",
        dataset.n_complete_case_clips,
        "clips",
        _source(internal, "n_complete_case_clips"),
    )
    _record(
        numbers,
        "n_complete_case_participants",
        dataset.n_complete_case_participants,
        "位",
        _source(internal, "n_complete_case_subjects"),
    )
    _record(
        numbers,
        "n_models",
        dataset.n_models,
        "個",
        _source(internal, "config.models", derivation="length of the model list"),
    )
    return dataset


def _method_rows(internal: Artifact, numbers: dict[str, NumberRecord]) -> tuple[MethodRow, ...]:
    rows = internal.payload["coverage_100"]
    bootstrap = {
        row["method"]: row for row in internal.payload["bootstrap"]["coverage_100"]["methods"]
    }
    result: list[MethodRow] = []
    for row in rows:
        method = str(row["method"])
        prefix = method.lower()
        source = _source(internal, f"coverage_100[method={method}]")
        interval = bootstrap.get(method, {}).get("mae_steps_min", {})
        subject_errors = tuple(
            SubjectError(
                participant_id=str(item["participant_id"]),
                n_clips=int(item["n_clips"]),
                estimated_cadence_steps_min=float(item["estimated_cadence_steps_min"]),
                reference_cadence_steps_min=float(item["reference_cadence_steps_min"]),
                abs_error_steps_min=float(item["abs_error_steps_min"]),
                source=_source(
                    internal,
                    (
                        f"coverage_100[method={method}]"
                        f".subject_errors[participant_id={item['participant_id']}]"
                    ),
                ),
            )
            for item in row["subject_errors"]
        )
        record = MethodRow(
            method=method,
            label=str(row["label"]),
            mae_steps_min=float(row["mae_steps_min"]),
            ci_low_steps_min=interval.get("ci_low"),
            ci_high_steps_min=interval.get("ci_high"),
            pearson_r=float(row["pearson_r"]),
            bias_steps_min=float(row["bland_altman_bias_steps_min"]),
            loa_low_steps_min=float(row["bland_altman_loa_low_steps_min"]),
            loa_high_steps_min=float(row["bland_altman_loa_high_steps_min"]),
            worst_participant_mae_steps_min=float(row["worst_subject_mae_steps_min"]),
            n_participants=int(row["n_subjects"]),
            n_clips=int(row["n_clips"]),
            is_oracle=method == "Oracle",
            subject_errors=subject_errors,
            source=source,
        )
        _record(
            numbers,
            f"{prefix}_mae",
            record.mae_steps_min,
            "steps/min",
            _source(internal, f"coverage_100[method={method}].mae_steps_min"),
        )
        _record(
            numbers,
            f"{prefix}_pearson_r",
            record.pearson_r,
            None,
            _source(internal, f"coverage_100[method={method}].pearson_r"),
        )
        _record(
            numbers,
            f"{prefix}_bias",
            record.bias_steps_min,
            "steps/min",
            _source(internal, f"coverage_100[method={method}].bland_altman_bias_steps_min"),
        )
        _record(
            numbers,
            f"{prefix}_loa_low",
            record.loa_low_steps_min,
            "steps/min",
            _source(internal, f"coverage_100[method={method}].bland_altman_loa_low_steps_min"),
        )
        _record(
            numbers,
            f"{prefix}_loa_high",
            record.loa_high_steps_min,
            "steps/min",
            _source(internal, f"coverage_100[method={method}].bland_altman_loa_high_steps_min"),
        )
        _record(
            numbers,
            f"{prefix}_worst_participant_mae",
            record.worst_participant_mae_steps_min,
            "steps/min",
            _source(internal, f"coverage_100[method={method}].worst_subject_mae_steps_min"),
        )
        if record.ci_low_steps_min is not None:
            _record(
                numbers,
                f"{prefix}_mae_ci_low",
                record.ci_low_steps_min,
                "steps/min",
                _source(
                    internal,
                    f"bootstrap.coverage_100.methods[method={method}].mae_steps_min.ci_low",
                ),
            )
        if record.ci_high_steps_min is not None:
            _record(
                numbers,
                f"{prefix}_mae_ci_high",
                record.ci_high_steps_min,
                "steps/min",
                _source(
                    internal,
                    f"bootstrap.coverage_100.methods[method={method}].mae_steps_min.ci_high",
                ),
            )
        result.append(record)
    return tuple(result)


def _head_to_head_rows(
    internal: Artifact, numbers: dict[str, NumberRecord]
) -> tuple[HeadToHeadRow, ...]:
    rows: list[HeadToHeadRow] = []
    for index, row in enumerate(internal.payload["head_to_head"]):
        method = str(row["method"])
        reference = str(row["reference_method"])
        label = f"head_to_head[{index}]"
        record = HeadToHeadRow(
            method=method,
            reference_method=reference,
            n_participants=int(row["n_subjects"]),
            mae_difference_steps_min=float(row["mae_difference_steps_min"]),
            wins=int(row["wins"]),
            ties=int(row["ties"]),
            losses=int(row["losses"]),
            verdict=str(row["verdict"]),
            source=_source(internal, label),
        )
        prefix = f"head_to_head_{method.lower()}_vs_{reference.lower()}"
        source_fields = {
            "n_participants": "n_subjects",
            "mae_difference_steps_min": "mae_difference_steps_min",
            "wins": "wins",
            "ties": "ties",
            "losses": "losses",
        }
        for field_name, unit in (
            ("n_participants", "位"),
            ("mae_difference_steps_min", "steps/min"),
            ("wins", "wins"),
            ("ties", "ties"),
            ("losses", "losses"),
        ):
            _record(
                numbers,
                f"{prefix}_{field_name.removesuffix('_steps_min')}",
                getattr(record, field_name),
                unit,
                _source(internal, f"{label}.{source_fields[field_name]}"),
            )
        rows.append(record)
    return tuple(rows)


def _gate_rows(internal: Artifact, numbers: dict[str, NumberRecord]) -> tuple[GateRow, ...]:
    result: list[GateRow] = []
    for row in internal.payload["gates"]:
        gate = str(row["gate"])
        source = _source(internal, f"gates[gate={gate}]")
        record = GateRow(
            gate=gate,
            description=str(row["description"]),
            status=str(row["status"]),
            value=row.get("value"),
            threshold=float(row["threshold"]),
            comparator=str(row["comparator"]),
            unit=str(row["unit"]),
            n=row.get("n"),
            reason=row.get("reason"),
            source=source,
        )
        if record.value is not None:
            _record(
                numbers,
                f"{gate.lower()}_value",
                record.value,
                record.unit,
                _source(internal, f"gates[gate={gate}].value"),
            )
        _record(
            numbers,
            f"{gate.lower()}_threshold",
            record.threshold,
            record.unit,
            _source(internal, f"gates[gate={gate}].threshold"),
        )
        if record.n is not None:
            _record(
                numbers,
                f"{gate.lower()}_n",
                int(record.n),
                None,
                _source(internal, f"gates[gate={gate}].n"),
            )
        result.append(record)
    return tuple(result)


def _reliability_summary(
    internal: Artifact,
    reliability: Artifact,
    numbers: dict[str, NumberRecord],
) -> ReliabilitySummary:
    calibration = internal.payload["calibration"]
    overall = calibration.get("subject_clustered_overall") or {}
    within = calibration.get("subject_clustered_within") or {}
    if not overall or not within:
        raise StageError("report", "internal calibration has no clustered intervals")
    point_overall = float(reliability.payload["overall_spearman"])
    point_within = float(reliability.payload["within_subject_spearman"])
    if not math.isclose(
        point_overall,
        float(calibration["overall_spearman"]),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise StageError("report", "reliability overall rho disagrees with internal calibration")
    if not math.isclose(
        point_within,
        float(calibration["within_subject_spearman"]),
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise StageError("report", "reliability within rho disagrees with internal calibration")
    raw_bins = calibration["bins"]
    if len(raw_bins) != 5:
        raise StageError("report", f"calibration must have 5 bins, found {len(raw_bins)}")
    bins = tuple(
        CalibrationBin(
            bin_index=int(row["bin_index"]),
            n=int(row["n"]),
            sigma_median_steps_min=float(row["sigma_median_steps_min"]),
            abs_error_median_steps_min=float(row["abs_error_median_steps_min"]),
            abs_error_q1_steps_min=float(row["abs_error_q1_steps_min"]),
            abs_error_q3_steps_min=float(row["abs_error_q3_steps_min"]),
            source=_source(internal, f"calibration.bins[bin_index={row['bin_index']}]"),
        )
        for row in raw_bins
    )
    raw_predictions = reliability.payload.get("predictions", [])
    points = tuple(
        ReliabilityPoint(
            clip_key=str(row["clip_key"]),
            participant_id=str(row["participant_id"]),
            model=str(row["model"]),
            sigma_hat_steps_min=float(row["sigma_hat_steps_min"]),
            abs_error_steps_min=float(row["abs_error_steps_min"]),
            source=_source(reliability, f"predictions[{index}]"),
        )
        for index, row in enumerate(raw_predictions)
    )
    n_predictions = int(reliability.payload["n_predictions"])
    source = _source(internal, "calibration")
    summary = ReliabilitySummary(
        overall_spearman=point_overall,
        within_subject_spearman=point_within,
        overall_ci_low=float(overall["ci_low"]),
        overall_ci_high=float(overall["ci_high"]),
        within_ci_low=float(within["ci_low"]),
        within_ci_high=float(within["ci_high"]),
        meets_g4=bool(reliability.payload["meets_g4"]),
        g4_threshold=float(reliability.payload["g4_min_spearman"]),
        n_predictions=n_predictions,
        n_participants=int(reliability.payload["n_participants"]),
        bins=bins,
        source=source,
        points=points,
    )
    _record(
        numbers,
        "reliability_overall_rho",
        summary.overall_spearman,
        None,
        _source(reliability, "overall_spearman"),
    )
    _record(
        numbers,
        "reliability_within_rho",
        summary.within_subject_spearman,
        None,
        _source(reliability, "within_subject_spearman"),
    )
    _record(
        numbers,
        "reliability_overall_ci_low",
        summary.overall_ci_low,
        None,
        _source(internal, "calibration.subject_clustered_overall.ci_low"),
    )
    _record(
        numbers,
        "reliability_overall_ci_high",
        summary.overall_ci_high,
        None,
        _source(internal, "calibration.subject_clustered_overall.ci_high"),
    )
    _record(
        numbers,
        "reliability_within_ci_low",
        summary.within_ci_low,
        None,
        _source(internal, "calibration.subject_clustered_within.ci_low"),
    )
    _record(
        numbers,
        "reliability_within_ci_high",
        summary.within_ci_high,
        None,
        _source(internal, "calibration.subject_clustered_within.ci_high"),
    )
    _record(
        numbers,
        "reliability_g4_threshold",
        summary.g4_threshold,
        None,
        _source(reliability, "g4_min_spearman"),
    )
    _record(
        numbers,
        "reliability_n_predictions",
        summary.n_predictions,
        "predictions",
        _source(reliability, "n_predictions"),
    )
    _record(
        numbers,
        "reliability_n_participants",
        summary.n_participants,
        "位",
        _source(reliability, "n_participants"),
    )
    for bin_row in bins:
        prefix = f"calibration_bin_{bin_row.bin_index}"
        for field_name, unit in (
            ("n", "predictions"),
            ("sigma_median_steps_min", "steps/min"),
            ("abs_error_median_steps_min", "steps/min"),
            ("abs_error_q1_steps_min", "steps/min"),
            ("abs_error_q3_steps_min", "steps/min"),
        ):
            _record(
                numbers,
                f"{prefix}_{field_name.removesuffix('_steps_min')}",
                getattr(bin_row, field_name),
                unit,
                _source(
                    internal,
                    f"calibration.bins[bin_index={bin_row.bin_index}].{field_name}",
                ),
            )
    return summary


def _coverage_summary(internal: Artifact, numbers: dict[str, NumberRecord]) -> CoverageSummary:
    plan = internal.payload["coverage_plan"]
    curve = internal.payload["coverage_curve"]
    false_confidence = internal.payload["false_confidence"]
    source = _source(internal, "coverage_plan")
    retained = len(plan["retained_clip_keys"])
    primary = len(plan["primary_clip_keys"])
    eligible = int(plan["n_clips"])
    if retained != round(float(plan["actual_coverage"]) * eligible):
        raise StageError("report", "coverage retained count disagrees with actual coverage")
    if primary != round(float(plan["primary_coverage"]) * eligible):
        raise StageError("report", "coverage primary count disagrees with primary coverage")
    points = tuple(
        CoveragePoint(
            kind=str(row["kind"]),
            coverage=float(row["coverage"]),
            n_clips=int(row["n_clips"]),
            n_participants=int(row["n_subjects"]),
            p2_mae_steps_min=float(row["p2_mae_steps_min"]),
            median3_mae_steps_min=float(row["median3_mae_steps_min"]),
            detectron_mae_steps_min=float(row["detectron_mae_steps_min"]),
            p2_minus_median3_steps_min=float(row["p2_minus_median3_steps_min"]),
            source=_source(internal, f"coverage_curve.points[{index}]"),
        )
        for index, row in enumerate(curve["points"])
    )
    fc = FalseConfidenceSummary(
        numerator_clips=int(false_confidence["numerator_clips"]),
        denominator_clips=int(false_confidence["denominator_clips"]),
        rate=float(false_confidence["rate"]),
        threshold_steps_min=float(false_confidence["threshold_steps_min"]),
        min_ess=float(false_confidence["min_ess"]),
        source=_source(internal, "false_confidence"),
    )
    summary = CoverageSummary(
        target=float(plan["target_retained"]) / eligible,
        actual_coverage=float(plan["actual_coverage"]),
        primary_coverage=float(plan["primary_coverage"]),
        retained_clips=retained,
        primary_clips=primary,
        eligible_clips=eligible,
        excluded_participants=len(plan["excluded_subjects"]),
        participant_exclusion_fraction=float(plan["subject_exclusion_fraction"]),
        shortfall=bool(plan["coverage_shortfall"]),
        curve_universe_clips=int(curve["universe_n_clips"]),
        curve_universe_participants=int(curve["universe_n_subjects"]),
        points=points,
        false_confidence=fc,
        source=source,
    )
    _record(
        numbers,
        "coverage_target",
        summary.target,
        None,
        _source(
            internal,
            "coverage_plan.target_retained",
            derivation="target_retained / coverage_plan.n_clips",
        ),
        format="percent",
    )
    _record(
        numbers,
        "coverage_actual",
        summary.actual_coverage,
        None,
        _source(internal, "coverage_plan.actual_coverage"),
        format="percent",
    )
    _record(
        numbers,
        "coverage_primary",
        summary.primary_coverage,
        None,
        _source(internal, "coverage_plan.primary_coverage"),
        format="percent",
    )
    _record(
        numbers,
        "coverage_retained",
        summary.retained_clips,
        "clips",
        _source(
            internal,
            "coverage_plan.retained_clip_keys",
            derivation="length of retained_clip_keys",
        ),
    )
    _record(
        numbers,
        "coverage_primary_clips",
        summary.primary_clips,
        "clips",
        _source(
            internal,
            "coverage_plan.primary_clip_keys",
            derivation="length of primary_clip_keys",
        ),
    )
    _record(
        numbers,
        "coverage_eligible",
        summary.eligible_clips,
        "clips",
        _source(internal, "coverage_plan.n_clips"),
    )
    _record(
        numbers,
        "coverage_excluded_participants",
        summary.excluded_participants,
        "位",
        _source(
            internal,
            "coverage_plan.excluded_subjects",
            derivation="length of excluded_subjects",
        ),
    )
    _record(
        numbers,
        "coverage_participant_exclusion_fraction",
        summary.participant_exclusion_fraction,
        None,
        _source(internal, "coverage_plan.subject_exclusion_fraction"),
        format="percent",
    )
    _record(
        numbers,
        "coverage_curve_universe_clips",
        summary.curve_universe_clips,
        "clips",
        _source(internal, "coverage_curve.universe_n_clips"),
    )
    _record(
        numbers,
        "coverage_curve_universe_participants",
        summary.curve_universe_participants,
        "位",
        _source(internal, "coverage_curve.universe_n_subjects"),
    )
    _record(
        numbers,
        "coverage_curve_eligible_clips",
        int(curve["eligible_n_clips"]),
        "clips",
        _source(internal, "coverage_curve.eligible_n_clips"),
    )
    for index, point in enumerate(points):
        prefix = f"coverage_point_{index}"
        for field_name, source_name, unit in (
            ("coverage", "coverage", None),
            ("n_clips", "n_clips", "clips"),
            ("n_participants", "n_subjects", "位"),
            ("p2_mae_steps_min", "p2_mae_steps_min", "steps/min"),
            ("median3_mae_steps_min", "median3_mae_steps_min", "steps/min"),
            ("detectron_mae_steps_min", "detectron_mae_steps_min", "steps/min"),
            ("p2_minus_median3_steps_min", "p2_minus_median3_steps_min", "steps/min"),
        ):
            _record(
                numbers,
                f"{prefix}_{field_name.removesuffix('_steps_min')}",
                getattr(point, field_name),
                unit,
                _source(
                    internal,
                    f"coverage_curve.points[{index}].{source_name}",
                ),
            )
    for field_name, unit in (
        ("numerator_clips", None),
        ("denominator_clips", None),
        ("rate", None),
        ("threshold_steps_min", "steps/min"),
        ("min_ess", None),
    ):
        _record(
            numbers,
            f"false_confidence_{field_name.removesuffix('_steps_min')}",
            getattr(fc, field_name),
            unit,
            _source(internal, f"false_confidence.{field_name}"),
        )
    return summary


def _stress_summary(artifact: Artifact, numbers: dict[str, NumberRecord]) -> StressSummary:
    payload = artifact.payload
    raw_conditions = payload["conditions"]
    clean = _find_row(raw_conditions, "condition_id", "clean_full", "stress condition")
    ranking = clean.get("ranking") or []
    if not ranking:
        raise StageError("report", "stress clean_full condition has no ranking")
    best = str(ranking[0])
    best_row = _method_row(clean["methods"], best)
    conditions: list[StressCondition] = []
    for condition in raw_conditions:
        condition_id = str(condition["condition_id"])
        condition_ranking = tuple(str(value) for value in condition.get("ranking") or ())
        if not condition_ranking:
            raise StageError("report", f"stress condition {condition_id} has no ranking")
        condition_best = condition_ranking[0]
        condition_best_row = _method_row(condition["methods"], condition_best)
        p2_row = _method_row(condition["methods"], "P2")
        if p2_row.get("rank") is None:
            raise StageError("report", f"stress condition {condition_id} has no P2 rank")
        conditions.append(
            StressCondition(
                condition_id=condition_id,
                family=str(condition["family"]),
                description=str(condition["description"]),
                best_method=condition_best,
                best_label=str(condition_best_row["label"]),
                best_mae_steps_min=float(condition_best_row["mae_steps_min"]),
                p2_mae_steps_min=float(p2_row["mae_steps_min"]),
                p2_rank=float(p2_row["rank"]),
                top_method_changed=bool(
                    (condition.get("vs_control") or {}).get("top_method_changed", False)
                ),
                n_clips_accepted=int(condition["n_clips_accepted"]),
                n_clips_total=int(condition["n_clips_total"]),
                source=_source(artifact, f"conditions[condition_id={condition_id}]"),
            )
        )
    p2_rows = [(row.condition_id, row.p2_mae_steps_min) for row in conditions]
    worst_condition, worst_mae = max(p2_rows, key=lambda row: row[1])
    best_mae = min(row[1] for row in p2_rows)
    ranking_changes = sum(1 for row in conditions if row.top_method_changed)
    detectron_top_count = sum(1 for row in conditions if row.best_method == "B3")
    p2_top_count = sum(1 for row in conditions if row.best_method == "P2")
    p2_mean_rank = sum(row.p2_rank for row in conditions) / len(conditions)
    p2_worst_rank = max(row.p2_rank for row in conditions)
    source = _source(artifact, "conditions[condition_id=clean_full]")
    summary = StressSummary(
        n_conditions=int(payload["n_conditions"]),
        best_method=best,
        best_label=str(best_row["label"]),
        best_mae_steps_min=float(best_row["mae_steps_min"]),
        clean_parity_match=bool(payload["clean_parity"]["match"]),
        n_ranking_changes=ranking_changes,
        p2_mae_min_steps_min=best_mae,
        p2_mae_max_steps_min=worst_mae,
        worst_condition_id=worst_condition,
        detectron_top_count=detectron_top_count,
        p2_top_count=p2_top_count,
        p2_mean_rank=p2_mean_rank,
        p2_worst_rank=p2_worst_rank,
        conditions=tuple(conditions),
        source=source,
    )
    _record(
        numbers,
        "stress_n_conditions",
        summary.n_conditions,
        "conditions",
        _source(artifact, "n_conditions"),
    )
    _record(
        numbers,
        "stress_best_mae",
        summary.best_mae_steps_min,
        "steps/min",
        _source(
            artifact,
            f"conditions[condition_id=clean_full].methods[method={best}].mae_steps_min",
        ),
    )
    _record(
        numbers,
        "stress_p2_mae_min",
        summary.p2_mae_min_steps_min,
        "steps/min",
        _source(
            artifact,
            "conditions[].methods[method=P2].mae_steps_min",
            derivation="minimum P2 MAE across conditions",
        ),
    )
    _record(
        numbers,
        "stress_p2_mae_max",
        summary.p2_mae_max_steps_min,
        "steps/min",
        _source(
            artifact,
            "conditions[].methods[method=P2].mae_steps_min",
            derivation="maximum P2 MAE across conditions",
        ),
    )
    _record(
        numbers,
        "stress_n_ranking_changes",
        summary.n_ranking_changes,
        None,
        _source(
            artifact,
            "conditions[].vs_control.top_method_changed",
            derivation="count of conditions with vs_control.top_method_changed == true",
        ),
    )
    _record(
        numbers,
        "stress_detectron_top_count",
        summary.detectron_top_count,
        "conditions",
        _source(
            artifact,
            "conditions[].ranking",
            derivation="count of conditions whose top-ranked method is B3",
        ),
    )
    _record(
        numbers,
        "stress_p2_top_count",
        summary.p2_top_count,
        "conditions",
        _source(
            artifact,
            "conditions[].ranking",
            derivation="count of conditions whose top-ranked method is P2",
        ),
    )
    _record(
        numbers,
        "stress_p2_mean_rank",
        summary.p2_mean_rank,
        None,
        _source(
            artifact,
            "conditions[].methods[method=P2].rank",
            derivation="mean P2 rank across conditions",
        ),
    )
    _record(
        numbers,
        "stress_p2_worst_rank",
        summary.p2_worst_rank,
        None,
        _source(
            artifact,
            "conditions[].methods[method=P2].rank",
            derivation="maximum P2 rank across conditions",
        ),
    )
    for row in conditions:
        prefix = f"stress_{row.condition_id}"
        _record(
            numbers,
            f"{prefix}_p2_mae",
            row.p2_mae_steps_min,
            "steps/min",
            _source(
                artifact,
                f"conditions[condition_id={row.condition_id}].methods[method=P2].mae_steps_min",
            ),
        )
        _record(
            numbers,
            f"{prefix}_p2_rank",
            row.p2_rank,
            None,
            _source(
                artifact,
                f"conditions[condition_id={row.condition_id}].methods[method=P2].rank",
            ),
        )
    return summary


def _window_summary(artifact: Artifact, numbers: dict[str, NumberRecord]) -> WindowSummary:
    payload = artifact.payload
    all_models = payload["minimum_duration"]["primary"]["all_models"]
    condition_rows = {
        str(row["condition_id"]): row
        for row in payload.get("conditions", [])
        if row.get("condition_id") is not None
    }
    conditions: list[WindowCondition] = []
    for position in ("centered", "shifted"):
        block = all_models[position]
        tolerance = block["tolerance"]
        checks = tuple(
            WindowCheck(
                condition_id=str(check["condition_id"]),
                duration_s=float(check["duration_s"]),
                position=str(check["position"]),
                failure_rate_all=float(check["failure_rate_all"]),
                failure_rate_evaluable=_optional_float(check.get("failure_rate_evaluable")),
                n_attempted=_optional_int(
                    condition_rows.get(str(check["condition_id"]), {}).get("n_attempted")
                ),
                n_ok=_optional_int(condition_rows.get(str(check["condition_id"]), {}).get("n_ok")),
                n_evaluable=_optional_int(
                    condition_rows.get(str(check["condition_id"]), {}).get("n_evaluable")
                ),
                n_too_short=_optional_int(
                    condition_rows.get(str(check["condition_id"]), {}).get("n_too_short")
                ),
                observed_stride_cycles_median=_optional_float(
                    (
                        condition_rows.get(str(check["condition_id"]), {}).get(
                            "observed_stride_cycles"
                        )
                        or {}
                    ).get("median")
                ),
                worst_model=str(check["worst_model"]),
                worst_model_mae_steps_min=float(check["worst_model_mae_steps_min"]),
                worst_paired_model=str(check["worst_paired_model"]),
                worst_paired_mae_steps_min=float(check["worst_model_paired_mae_steps_min"]),
                coverage_complete=bool(check["coverage_complete"]),
                paired_coverage_complete=bool(check["paired_coverage_complete"]),
                satisfies=bool(check["satisfies"]),
                source=_source(
                    artifact,
                    (
                        f"minimum_duration.primary.all_models.{position}"
                        f".checks[condition_id={check['condition_id']}]"
                    ),
                ),
            )
            for check in block["checks"]
        )
        conditions.append(
            WindowCondition(
                position=position,
                tolerance_failure_rate_max=float(tolerance["failure_rate_max"]),
                tolerance_mae_max_steps_min=float(tolerance["mae_max_steps_min"]),
                tolerance_paired_mae_max_steps_min=float(tolerance["paired_mae_max_steps_min"]),
                checks=checks,
                selected_duration_s=(
                    None
                    if block.get("selected_duration_s") is None
                    else float(block["selected_duration_s"])
                ),
                selected_condition_ids=tuple(
                    str(value) for value in block.get("selected_condition_ids") or ()
                ),
                equivalent_stride_cycles_median=(
                    None
                    if block.get("equivalent_stride_cycles_median") is None
                    else float(block["equivalent_stride_cycles_median"])
                ),
                conclusion=str(block["conclusion"]),
                source=_source(artifact, f"minimum_duration.primary.all_models.{position}"),
            )
        )
    centered = conditions[0]
    centered_checks = centered.checks
    first_complete_check = next(
        (check for check in centered_checks if check.coverage_complete),
        None,
    )
    first_satisfying = next(
        (check.duration_s for check in centered_checks if check.satisfies),
        None,
    )
    durations = tuple(sorted({float(row["duration_s"]) for row in payload["conditions"]}))
    event_config = payload["event_config"]
    source = _source(artifact, "minimum_duration.primary.all_models.centered")
    summary = WindowSummary(
        n_conditions=len(payload["conditions"]),
        durations_s=durations,
        selected_duration_s=centered.selected_duration_s,
        selected_condition_ids=centered.selected_condition_ids,
        first_complete_coverage_duration_s=(
            None if first_complete_check is None else first_complete_check.duration_s
        ),
        first_complete_coverage_worst_model_mae_steps_min=(
            None if first_complete_check is None else first_complete_check.worst_model_mae_steps_min
        ),
        first_complete_coverage_worst_paired_mae_steps_min=(
            None
            if first_complete_check is None
            else first_complete_check.worst_paired_mae_steps_min
        ),
        first_satisfying_duration_s=first_satisfying,
        analysis_role=str(payload["scope"]["analysis_role"]),
        event_min_stride_intervals=int(event_config["min_stride_intervals"]),
        event_min_events_per_side=int(event_config["min_events_per_side"]),
        conditions=tuple(conditions),
        source=source,
    )
    _record(
        numbers,
        "window_n_conditions",
        summary.n_conditions,
        "conditions",
        _source(artifact, "conditions", derivation="length of the condition list"),
    )
    _record(
        numbers,
        "window_n_durations",
        len(summary.durations_s),
        "durations",
        _source(
            artifact,
            "conditions[].duration_s",
            derivation="count of distinct duration_s values",
        ),
    )
    if summary.first_complete_coverage_duration_s is not None:
        _record(
            numbers,
            "window_first_complete_coverage_duration",
            summary.first_complete_coverage_duration_s,
            "s",
            _source(
                artifact,
                "minimum_duration.primary.all_models.centered.checks",
                derivation="first check with coverage_complete == true",
            ),
        )
    if summary.first_complete_coverage_worst_model_mae_steps_min is not None:
        _record(
            numbers,
            "window_first_complete_worst_model_mae",
            summary.first_complete_coverage_worst_model_mae_steps_min,
            "steps/min",
            _source(
                artifact,
                "minimum_duration.primary.all_models.centered.checks",
                derivation="worst_model_mae_steps_min of the first coverage-complete check",
            ),
        )
    if summary.first_complete_coverage_worst_paired_mae_steps_min is not None:
        _record(
            numbers,
            "window_first_complete_worst_paired_mae",
            summary.first_complete_coverage_worst_paired_mae_steps_min,
            "steps/min",
            _source(
                artifact,
                "minimum_duration.primary.all_models.centered.checks",
                derivation="worst_model_paired_mae_steps_min of the first coverage-complete check",
            ),
        )
    if first_complete_check is not None:
        for field_name, unit in (
            ("failure_rate_all", None),
            ("failure_rate_evaluable", None),
            ("n_attempted", "clips"),
            ("n_ok", "clips"),
            ("n_evaluable", "clips"),
            ("n_too_short", "clips"),
            ("observed_stride_cycles_median", "cycles"),
        ):
            value = getattr(first_complete_check, field_name)
            if value is None:
                continue
            _record(
                numbers,
                f"window_first_complete_{field_name}",
                value,
                unit,
                _source(
                    artifact,
                    (
                        "minimum_duration.primary.all_models.centered.checks"
                        f"[condition_id={first_complete_check.condition_id}]"
                        f".{field_name}"
                        if field_name.startswith("failure_rate")
                        else (
                            f"conditions[condition_id={first_complete_check.condition_id}]"
                            ".observed_stride_cycles.median"
                            if field_name == "observed_stride_cycles_median"
                            else f"conditions[condition_id={first_complete_check.condition_id}]"
                            f".{field_name}"
                        )
                    ),
                ),
                format="percent" if field_name.startswith("failure_rate") else None,
            )
    if summary.first_satisfying_duration_s is not None:
        _record(
            numbers,
            "window_first_satisfying_duration",
            summary.first_satisfying_duration_s,
            "s",
            _source(
                artifact,
                "minimum_duration.primary.all_models.centered.checks",
                derivation="first check with satisfies == true",
            ),
        )
    if summary.selected_duration_s is not None:
        _record(
            numbers,
            "window_selected_duration",
            summary.selected_duration_s,
            "s",
            _source(artifact, "minimum_duration.primary.all_models.centered.selected_duration_s"),
        )
    _record(
        numbers,
        "window_failure_rate_max",
        centered.tolerance_failure_rate_max,
        None,
        _source(
            artifact,
            "minimum_duration.primary.all_models.centered.tolerance.failure_rate_max",
        ),
    )
    _record(
        numbers,
        "window_mae_max",
        centered.tolerance_mae_max_steps_min,
        "steps/min",
        _source(
            artifact,
            "minimum_duration.primary.all_models.centered.tolerance.mae_max_steps_min",
        ),
    )
    _record(
        numbers,
        "window_paired_mae_max",
        centered.tolerance_paired_mae_max_steps_min,
        "steps/min",
        _source(
            artifact,
            "minimum_duration.primary.all_models.centered.tolerance.paired_mae_max_steps_min",
        ),
    )
    _record(
        numbers,
        "window_event_min_stride_intervals",
        summary.event_min_stride_intervals,
        "stride intervals",
        _source(artifact, "event_config.min_stride_intervals"),
    )
    _record(
        numbers,
        "window_event_min_events_per_side",
        summary.event_min_events_per_side,
        "events per side",
        _source(artifact, "event_config.min_events_per_side"),
    )
    return summary


def _camera_methods(
    cell: Mapping[str, Any],
    artifact: Artifact,
    path: str,
) -> tuple[CameraMethod, ...]:
    methods: list[CameraMethod] = []
    for row in cell["methods"]:
        method = str(row["method"])
        status = str(row.get("status") or "ok")
        if status not in {"ok", "descriptive", "not_estimable"}:
            raise StageError(
                "report", f"camera cell {cell.get('cell_id')} method {method} has status {status}"
            )
        methods.append(
            CameraMethod(
                method=method,
                label=str(row["label"]),
                status=status,
                reason=None if row.get("reason") is None else str(row["reason"]),
                mae_steps_min=_optional_float(row.get("mae_steps_min")),
                ci_low_steps_min=_optional_float(row.get("mae_ci_low_steps_min")),
                ci_high_steps_min=_optional_float(row.get("mae_ci_high_steps_min")),
                worst_participant_mae_steps_min=_optional_float(
                    row.get("worst_subject_mae_steps_min")
                ),
                n_participants=int(row["n_participants"]),
                n_clips=int(row["n_clips"]),
                source=_source(artifact, f"{path}.methods[method={method}]"),
            )
        )
    return tuple(methods)


def _optional_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _optional_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _record_camera_methods(
    numbers: dict[str, NumberRecord],
    artifact: Artifact,
    prefix: str,
    path: str,
    methods: Sequence[CameraMethod],
) -> None:
    for method in methods:
        if method.mae_steps_min is None:
            continue
        key = method.method.lower()
        _record(
            numbers,
            f"{prefix}_{key}_mae",
            method.mae_steps_min,
            "steps/min",
            _source(artifact, f"{path}.methods[method={method.method}].mae_steps_min"),
        )
        if method.method == "P2" and method.ci_low_steps_min is not None:
            _record(
                numbers,
                f"{prefix}_p2_ci_low",
                method.ci_low_steps_min,
                "steps/min",
                _source(artifact, f"{path}.methods[method=P2].mae_ci_low_steps_min"),
            )
        if method.method == "P2" and method.ci_high_steps_min is not None:
            _record(
                numbers,
                f"{prefix}_p2_ci_high",
                method.ci_high_steps_min,
                "steps/min",
                _source(artifact, f"{path}.methods[method=P2].mae_ci_high_steps_min"),
            )


def _camera_summary(artifact: Artifact, numbers: dict[str, NumberRecord]) -> CameraSummary:
    payload = artifact.payload
    rows: list[CameraRow] = []
    for cell in payload["camera_marginals"]:
        camera = str(cell["cell_id"]).removeprefix("camera=")
        path = f"camera_marginals[cell_id={cell['cell_id']}]"
        rows.append(
            CameraRow(
                camera=camera,
                n_clips=int(cell["n_clips"]),
                n_participants=int(cell["n_participants"]),
                methods=_camera_methods(cell, artifact, path),
                source=_source(artifact, path),
            )
        )
    if len(rows) != 2:
        raise StageError("report", "camera-stratified artefact does not have two camera marginals")
    directions: list[CameraDirectionRow] = []
    for cell in payload["direction_marginals"]:
        direction = str(cell["cell_id"]).removeprefix("direction=")
        path = f"direction_marginals[cell_id={cell['cell_id']}]"
        directions.append(
            CameraDirectionRow(
                direction=direction,
                n_clips=int(cell["n_clips"]),
                n_participants=int(cell["n_participants"]),
                methods=_camera_methods(cell, artifact, path),
                source=_source(artifact, path),
            )
        )
    if len(directions) != 2:
        raise StageError(
            "report", "camera-stratified artefact does not have two direction marginals"
        )
    cells: list[CameraCell] = []
    for cell in payload["strata"]:
        path = f"strata[cell_id={cell['cell_id']}]"
        cells.append(
            CameraCell(
                cell_id=str(cell["cell_id"]),
                camera=str(cell["camera_position"]),
                direction=str(cell["walking_direction"]),
                n_clips=int(cell["n_clips"]),
                n_participants=int(cell["n_participants"]),
                methods=_camera_methods(cell, artifact, path),
                source=_source(artifact, path),
            )
        )
    if len(cells) != 4:
        raise StageError("report", "camera-stratified artefact does not have four strata")
    design = payload["design"]
    scope = payload["scope"]
    summary = CameraSummary(
        n_clips=int(design["observed_clips"]),
        n_participants=int(design["observed_participants"]),
        analysis_role=str(scope["analysis_role"]),
        camera_view=str(scope["camera_view"]),
        calibration_status=str(scope["calibration_status"]),
        rows=tuple(rows),
        directions=tuple(directions),
        cells=tuple(cells),
        source=_source(artifact, "camera_marginals"),
    )
    _record(
        numbers,
        "camera_n_clips",
        summary.n_clips,
        "clips",
        _source(artifact, "design.observed_clips"),
    )
    _record(
        numbers,
        "camera_n_participants",
        summary.n_participants,
        "位",
        _source(artifact, "design.observed_participants"),
    )
    for row in rows:
        path = f"camera_marginals[cell_id=camera={row.camera}]"
        _record_camera_methods(numbers, artifact, f"camera_{row.camera}", path, row.methods)
    for row in directions:
        path = f"direction_marginals[cell_id=direction={row.direction}]"
        _record_camera_methods(
            numbers, artifact, f"camera_direction_{row.direction}", path, row.methods
        )
    for cell in cells:
        path = f"strata[cell_id={cell.cell_id}]"
        _record_camera_methods(numbers, artifact, f"camera_{cell.cell_id}", path, cell.methods)
    return summary


def _agreement_summary(artifact: Artifact, numbers: dict[str, NumberRecord]) -> AgreementSummary:
    payload = artifact.payload
    summary = payload["summary"]
    overall = summary["overall"]
    within = summary["within_subject"]
    if overall.get("ci_low") is None or within.get("ci_low") is None:
        raise StageError("report", "agreement intervals are not estimable")
    rows = payload["rows"]
    points = tuple(
        AgreementPoint(
            clip_key=str(row["clip_key"]),
            participant_id=str(row["participant_id"]),
            cadence_range_steps_min=float(row["cadence_range_steps_min"]),
            max_abs_error_steps_min=float(row["max_abs_error_steps_min"]),
            common_mode_failure=bool(row["common_mode_failure"]),
            common_mode_risk=bool(row["common_mode_risk"]),
            source=_source(artifact, f"rows[clip_key={row['clip_key']}]"),
        )
        for row in rows
    )
    if len(points) != int(summary["n_clips"]):
        raise StageError("report", "agreement row count disagrees with summary n_clips")
    participant_ids = {point.participant_id for point in points}
    if len(participant_ids) != int(summary["n_participants"]):
        raise StageError("report", "agreement participant count disagrees with summary")
    common_mode = payload["common_mode"]
    definition = common_mode["definition"]
    failure_rate = common_mode.get("failure_rate")
    record = AgreementSummary(
        n_clips=int(summary["n_clips"]),
        n_participants=int(summary["n_participants"]),
        overall_spearman=float(overall["estimate"]),
        overall_ci_low=float(overall["ci_low"]),
        overall_ci_high=float(overall["ci_high"]),
        within_subject_spearman=float(within["estimate"]),
        within_ci_low=float(within["ci_low"]),
        within_ci_high=float(within["ci_high"]),
        median_cadence_range_steps_min=float(summary["median_cadence_range_steps_min"]),
        median_max_abs_error_steps_min=float(summary["median_max_abs_error_steps_min"]),
        n_common_mode_cases=int(common_mode["n_cases"]),
        common_mode_failure_rate=None if failure_rate is None else float(failure_rate),
        common_mode_threshold_steps_min=float(definition["error_threshold_steps_min"]),
        common_mode_min_ess=float(definition["min_ess"]),
        n_heuristic_flags_total=int(payload["heuristic_flags"]["n_flagged_total"]),
        n_heuristic_flags_complete_case=int(payload["heuristic_flags"]["n_flagged_complete_case"]),
        detection_status=str(common_mode["detection_status"]),
        analysis_role=str(payload["scope"]["analysis_role"]),
        points=points,
        source=_source(artifact, "summary"),
    )
    _record(
        numbers,
        "agreement_n_clips",
        record.n_clips,
        "clips",
        _source(artifact, "summary.n_clips"),
    )
    _record(
        numbers,
        "agreement_n_participants",
        record.n_participants,
        "位",
        _source(artifact, "summary.n_participants"),
    )
    _record(
        numbers,
        "agreement_overall_rho",
        record.overall_spearman,
        None,
        _source(artifact, "summary.overall.estimate"),
    )
    _record(
        numbers,
        "agreement_overall_ci_low",
        record.overall_ci_low,
        None,
        _source(artifact, "summary.overall.ci_low"),
    )
    _record(
        numbers,
        "agreement_overall_ci_high",
        record.overall_ci_high,
        None,
        _source(artifact, "summary.overall.ci_high"),
    )
    _record(
        numbers,
        "agreement_within_rho",
        record.within_subject_spearman,
        None,
        _source(artifact, "summary.within_subject.estimate"),
    )
    _record(
        numbers,
        "agreement_within_ci_low",
        record.within_ci_low,
        None,
        _source(artifact, "summary.within_subject.ci_low"),
    )
    _record(
        numbers,
        "agreement_within_ci_high",
        record.within_ci_high,
        None,
        _source(artifact, "summary.within_subject.ci_high"),
    )
    _record(
        numbers,
        "agreement_median_cadence_range",
        record.median_cadence_range_steps_min,
        "steps/min",
        _source(artifact, "summary.median_cadence_range_steps_min"),
    )
    _record(
        numbers,
        "agreement_median_max_abs_error",
        record.median_max_abs_error_steps_min,
        "steps/min",
        _source(artifact, "summary.median_max_abs_error_steps_min"),
    )
    _record(
        numbers,
        "agreement_common_mode_cases",
        record.n_common_mode_cases,
        "例",
        _source(artifact, "common_mode.n_cases"),
    )
    _record(
        numbers,
        "agreement_common_mode_threshold",
        record.common_mode_threshold_steps_min,
        "steps/min",
        _source(artifact, "common_mode.definition.error_threshold_steps_min"),
    )
    _record(
        numbers,
        "agreement_common_mode_min_ess",
        record.common_mode_min_ess,
        None,
        _source(artifact, "common_mode.definition.min_ess"),
    )
    if record.common_mode_failure_rate is not None:
        _record(
            numbers,
            "agreement_common_mode_failure_rate",
            record.common_mode_failure_rate,
            None,
            _source(artifact, "common_mode.failure_rate"),
        )
    _record(
        numbers,
        "agreement_heuristic_flags_total",
        record.n_heuristic_flags_total,
        "flags",
        _source(artifact, "heuristic_flags.n_flagged_total"),
    )
    _record(
        numbers,
        "agreement_heuristic_flags_complete_case",
        record.n_heuristic_flags_complete_case,
        "flags",
        _source(artifact, "heuristic_flags.n_flagged_complete_case"),
    )
    return record


def _measurement_scope(artifact: Artifact, numbers: dict[str, NumberRecord]) -> MeasurementScope:
    scope = artifact.payload["scope"]
    missing = scope["missing_data"]
    frame_rate = scope.get("frame_rate_hz")
    summary = MeasurementScope(
        camera_view=str(scope["camera_view"]),
        frame_rate_hz=None if frame_rate is None else float(frame_rate),
        calibration_status=str(scope["calibration_status"]),
        coordinate_frame="not_applicable; cadence is a temporal measure",
        missing_data=MissingDataSummary(
            n_fusion_clips=int(missing["n_fusion_clips"]),
            n_complete_case_clips=int(missing["n_complete_triples"]),
            n_incomplete_clips=int(missing["n_excluded_incomplete"]),
            complete_fraction=float(missing["complete_fraction"]),
            source=_source(artifact, "scope.missing_data"),
        ),
        source=_source(artifact, "scope"),
    )
    if summary.frame_rate_hz is not None:
        _record(
            numbers,
            "scope_frame_rate_hz",
            summary.frame_rate_hz,
            "Hz",
            _source(artifact, "scope.frame_rate_hz"),
        )
    _record(
        numbers,
        "scope_n_fusion_clips",
        summary.missing_data.n_fusion_clips,
        "clips",
        _source(artifact, "scope.missing_data.n_fusion_clips"),
    )
    _record(
        numbers,
        "scope_n_complete_case_clips",
        summary.missing_data.n_complete_case_clips,
        "clips",
        _source(artifact, "scope.missing_data.n_complete_triples"),
    )
    _record(
        numbers,
        "scope_n_incomplete_clips",
        summary.missing_data.n_incomplete_clips,
        "clips",
        _source(artifact, "scope.missing_data.n_excluded_incomplete"),
    )
    _record(
        numbers,
        "scope_complete_fraction",
        summary.missing_data.complete_fraction,
        None,
        _source(artifact, "scope.missing_data.complete_fraction"),
        format="percent",
    )
    return summary


def _representative_clip(
    artifact: Artifact, numbers: dict[str, NumberRecord]
) -> RepresentativeClip:
    rows = artifact.payload.get("rows")
    if not isinstance(rows, list) or not rows:
        raise StageError("report", "agreement artefact has no clip rows")
    for row in rows:
        if len(row["models"]) != 3 or len(row["cadence_steps_min"]) != 3:
            raise StageError("report", "representative clip requires three model cadences")
    selected = min(
        rows,
        key=lambda row: (-float(row["cadence_range_steps_min"]), str(row["clip_key"])),
    )
    clip_key = str(selected["clip_key"])
    source = _source(artifact, f"rows[clip_key={clip_key}]")
    clip = RepresentativeClip(
        clip_key=clip_key,
        models=tuple(str(model) for model in selected["models"]),
        reference_cadence_steps_min=float(selected["reference_cadence_steps_min"]),
        cadence_steps_min=tuple(float(value) for value in selected["cadence_steps_min"]),
        cadence_range_steps_min=float(selected["cadence_range_steps_min"]),
        max_abs_error_steps_min=float(selected["max_abs_error_steps_min"]),
        selection_rule=(
            "among complete three-model clips, select the largest cross-model cadence "
            "range; ties break on clip key"
        ),
        source=source,
    )
    _record(
        numbers,
        "representative_reference_cadence",
        clip.reference_cadence_steps_min,
        "steps/min",
        _source(artifact, f"rows[clip_key={clip_key}].reference_cadence_steps_min"),
    )
    _record(
        numbers,
        "representative_cadence_range",
        clip.cadence_range_steps_min,
        "steps/min",
        _source(artifact, f"rows[clip_key={clip_key}].cadence_range_steps_min"),
    )
    _record(
        numbers,
        "representative_max_abs_error",
        clip.max_abs_error_steps_min,
        "steps/min",
        _source(artifact, f"rows[clip_key={clip_key}].max_abs_error_steps_min"),
    )
    for index, (model, value) in enumerate(zip(clip.models, clip.cadence_steps_min, strict=True)):
        label = re.sub(r"[^a-z0-9]+", "_", model.lower()).strip("_")
        _record(
            numbers,
            f"representative_{label}_cadence",
            value,
            "steps/min",
            _source(artifact, f"rows[clip_key={clip_key}].cadence_steps_min[{index}]"),
        )
    return clip


def _transport_summary(artifact: Artifact, numbers: dict[str, NumberRecord]) -> TransportSummary:
    payload = artifact.payload
    t1 = payload["t1"]
    t2 = payload["t2"]
    t3 = payload["t3"]
    t1_status = str(t1["status"])
    if t1_status in {"supported", "not_supported", "inconclusive"}:
        for key in ("spearman_rho", "ci_low", "ci_high", "within_subject_spearman_rho"):
            if t1.get(key) is None:
                raise StageError("report", f"transport T1 {t1_status} has no {key}")
    participants = tuple(
        TransportParticipant(
            participant_id=str(row["participant_id"]),
            n_target_clips=int(row["n_target_clips"]),
            n_directions=int(row["n_directions"]),
            cross_camera_mae_steps_min=float(row["cross_camera_mae_steps_min"]),
            same_camera_mae_steps_min=float(row["same_camera_mae_steps_min"]),
            delta_mae_steps_min=float(row["delta_mae_steps_min"]),
            source=_source(artifact, f"participants[participant_id={row['participant_id']}]"),
        )
        for row in payload["participants"]
    )
    participant_ids = {row.participant_id for row in participants}
    if len(participant_ids) != len(participants):
        raise StageError("report", "transport participants are not unique")
    t2_n_participants = int(t2["n_participants"])
    t3_n_participants = int(t3["n_participants"])
    if len(participants) != t2_n_participants or len(participants) != t3_n_participants:
        raise StageError("report", "transport participant rows disagree with T2/T3 counts")
    summary = TransportSummary(
        overall_status=str(payload["overall_transport_status"]),
        t1_status=t1_status,
        t1_spearman=None if t1.get("spearman_rho") is None else float(t1["spearman_rho"]),
        t1_ci_low=None if t1.get("ci_low") is None else float(t1["ci_low"]),
        t1_ci_high=None if t1.get("ci_high") is None else float(t1["ci_high"]),
        t1_within_spearman=(
            None
            if t1.get("within_subject_spearman_rho") is None
            else float(t1["within_subject_spearman_rho"])
        ),
        t1_threshold=float(t1["threshold"]),
        t1_n_clips=int(t1["n_clips"]),
        t1_n_participants=int(t1["n_participants"]),
        t2_status=str(t2["status"]),
        t2_target_coverage=float(t2["target_coverage"]),
        t2_target_retained=int(t2["target_retained"]),
        t2_retained_clips=int(t2["n_retained"]),
        t2_coverage=float(t2["actual_coverage"]),
        t2_n_clips=int(t2["n_clips"]),
        t2_retained_participants=int(t2["n_retained_participants"]),
        t2_primary_participants=int(t2["n_primary_participants"]),
        t2_n_participants=t2_n_participants,
        t2_ess_excluded=int(t2.get("ess_excluded", 0)),
        t2_common_mode_excluded=int(t2.get("common_mode_excluded", 0)),
        t2_both_excluded=int(t2.get("both_excluded", 0)),
        t2_rank_excluded=int(t2.get("rank_excluded", 0)),
        t3_status=str(t3["status"]),
        t3_median_delta_mae=(
            None
            if t3.get("median_delta_mae_steps_min") is None
            else float(t3["median_delta_mae_steps_min"])
        ),
        t3_ci_low=(None if t3.get("ci_low_steps_min") is None else float(t3["ci_low_steps_min"])),
        t3_ci_high=(
            None if t3.get("ci_high_steps_min") is None else float(t3["ci_high_steps_min"])
        ),
        t3_n_participants=t3_n_participants,
        t3_n_positive=int(t3["n_positive"]),
        t3_n_negative=int(t3["n_negative"]),
        t3_n_zero=int(t3["n_zero"]),
        participants=participants,
        source=_source(artifact, "t1"),
    )
    if summary.t1_spearman is not None:
        _record(
            numbers,
            "transport_t1_rho",
            summary.t1_spearman,
            None,
            _source(artifact, "t1.spearman_rho"),
        )
    if summary.t1_ci_low is not None:
        _record(
            numbers,
            "transport_t1_ci_low",
            summary.t1_ci_low,
            None,
            _source(artifact, "t1.ci_low"),
        )
    if summary.t1_ci_high is not None:
        _record(
            numbers,
            "transport_t1_ci_high",
            summary.t1_ci_high,
            None,
            _source(artifact, "t1.ci_high"),
        )
    if summary.t1_within_spearman is not None:
        _record(
            numbers,
            "transport_t1_within_rho",
            summary.t1_within_spearman,
            None,
            _source(artifact, "t1.within_subject_spearman_rho"),
        )
    _record(
        numbers,
        "transport_t1_threshold",
        summary.t1_threshold,
        None,
        _source(artifact, "t1.threshold"),
    )
    _record(
        numbers,
        "transport_t1_n_clips",
        summary.t1_n_clips,
        "clips",
        _source(artifact, "t1.n_clips"),
    )
    _record(
        numbers,
        "transport_t1_n_participants",
        summary.t1_n_participants,
        "位",
        _source(artifact, "t1.n_participants"),
    )
    _record(
        numbers,
        "transport_t2_target_coverage",
        summary.t2_target_coverage,
        None,
        _source(artifact, "t2.target_coverage"),
        format="percent",
    )
    _record(
        numbers,
        "transport_t2_target_retained",
        summary.t2_target_retained,
        "clips",
        _source(artifact, "t2.target_retained"),
    )
    _record(
        numbers,
        "transport_t2_retained",
        summary.t2_retained_clips,
        "clips",
        _source(artifact, "t2.n_retained"),
    )
    _record(
        numbers,
        "transport_t2_coverage",
        summary.t2_coverage,
        None,
        _source(artifact, "t2.actual_coverage"),
        format="percent",
    )
    _record(
        numbers,
        "transport_t2_n_clips",
        summary.t2_n_clips,
        "clips",
        _source(artifact, "t2.n_clips"),
    )
    _record(
        numbers,
        "transport_t2_retained_participants",
        summary.t2_retained_participants,
        "位",
        _source(artifact, "t2.n_retained_participants"),
    )
    _record(
        numbers,
        "transport_t2_primary_participants",
        summary.t2_primary_participants,
        "位",
        _source(artifact, "t2.n_primary_participants"),
    )
    _record(
        numbers,
        "transport_t2_n_participants",
        summary.t2_n_participants,
        "位",
        _source(artifact, "t2.n_participants"),
    )
    for field_name in (
        "t2_ess_excluded",
        "t2_common_mode_excluded",
        "t2_both_excluded",
        "t2_rank_excluded",
    ):
        source_name = field_name.removeprefix("t2_")
        _record(
            numbers,
            f"transport_{field_name}",
            getattr(summary, field_name),
            "clips",
            _source(artifact, f"t2.{source_name}"),
        )
    if summary.t3_median_delta_mae is not None:
        _record(
            numbers,
            "transport_t3_median_delta",
            summary.t3_median_delta_mae,
            "steps/min",
            _source(artifact, "t3.median_delta_mae_steps_min"),
        )
    if summary.t3_ci_low is not None:
        _record(
            numbers,
            "transport_t3_ci_low",
            summary.t3_ci_low,
            "steps/min",
            _source(artifact, "t3.ci_low_steps_min"),
        )
    if summary.t3_ci_high is not None:
        _record(
            numbers,
            "transport_t3_ci_high",
            summary.t3_ci_high,
            "steps/min",
            _source(artifact, "t3.ci_high_steps_min"),
        )
    _record(
        numbers,
        "transport_t3_n_participants",
        summary.t3_n_participants,
        "位",
        _source(artifact, "t3.n_participants"),
    )
    _record(
        numbers,
        "transport_t3_n_positive",
        summary.t3_n_positive,
        "位",
        _source(artifact, "t3.n_positive"),
    )
    _record(
        numbers,
        "transport_t3_n_negative",
        summary.t3_n_negative,
        "位",
        _source(artifact, "t3.n_negative"),
    )
    _record(
        numbers,
        "transport_t3_n_zero",
        summary.t3_n_zero,
        "位",
        _source(artifact, "t3.n_zero"),
    )
    _record(
        numbers,
        "transport_n_participants",
        len(participants),
        "位",
        _source(artifact, "participants", derivation="length of participants"),
    )
    return summary


def _readiness_rows(source: ReadinessSource) -> tuple[ReadinessRow, ...]:
    anchor = "#7-dataset-readiness-matrix"
    actual = hashlib.sha256(source.text.encode("utf-8")).hexdigest()
    if actual != source.sha256:
        raise StageError("report", "readiness source text does not match its sha256")
    lines = source.text.splitlines()
    heading = next(
        (index for index, line in enumerate(lines) if line.strip().lower().startswith("## 7.")),
        None,
    )
    if heading is None:
        raise StageError("report", "readiness source has no section 7 matrix heading")
    table: list[list[str]] = []
    for line in lines[heading + 1 :]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            if table:
                break
            continue
        cells = [cell.strip().replace("`", "") for cell in stripped.strip("|").split("|")]
        table.append(cells)
    if len(table) < 3:
        raise StageError("report", "readiness source has no matrix table")
    expected_header = [
        "Dataset",
        "Multi-model pose",
        "Source RGB",
        "Reference cadence",
        "Full scheme testable",
        "What it can answer",
    ]
    if table[0] != expected_header:
        raise StageError("report", "readiness matrix header does not match the protocol")
    rows: list[ReadinessRow] = []
    for cells in table[2:]:
        if len(cells) != len(expected_header):
            raise StageError("report", "readiness matrix row has the wrong number of columns")
        if all(set(cell) <= {"-", ":"} for cell in cells):
            continue
        rows.append(
            ReadinessRow(
                dataset=cells[0],
                models=cells[1],
                source_rgb=cells[2],
                reference=cells[3],
                full_scheme_testable=cells[4],
                answers=cells[5],
                source=source.path,
                source_sha256=source.sha256,
                source_anchor=anchor,
            )
        )
    expected_datasets = ["TOAGA", "Health&Gait", "Future external"]
    if [row.dataset for row in rows] != expected_datasets:
        raise StageError("report", "readiness matrix does not list the three expected datasets")
    return tuple(rows)


def _checklist_rows(
    panels: Mapping[str, PanelStatus],
    numbers: Mapping[str, NumberRecord],
    dataset: DatasetSummary,
    methods: Sequence[MethodRow],
    head_to_head: Sequence[HeadToHeadRow],
    window: WindowSummary | None,
    agreement: AgreementSummary | None,
    transport: TransportSummary,
    stress: StressSummary,
) -> tuple[ChecklistRow, ...]:
    def text(key: str) -> str:
        return format_number(numbers[key])

    ranked_methods = sorted(
        (row for row in methods if not row.is_oracle),
        key=lambda row: (row.mae_steps_min, row.method),
    )
    top_three = ranked_methods[:3]
    top_three_text = "、".join(
        f"{row.method} {row.label} {text(f'{row.method.lower()}_mae')}" for row in top_three
    )
    head_to_head_text = "；".join(
        f"{row.method} vs {row.reference_method} {row.wins}/{row.ties}/{row.losses}"
        for row in head_to_head
    )

    if window is None:
        length_evidence = "window panel 已停用；無法確認最短可用影片長度"
        length_action = "stop"
        length_grade = "Not validated"
        length_source = dataset.source
    else:
        event_need = (
            f"event detector 需 ≥{text('window_event_min_stride_intervals')} stride intervals"
        )
        if window.selected_duration_s is not None:
            length_evidence = (
                f"{event_need}；canonical sweep 選定 {text('window_selected_duration')}"
            )
            length_action = "report"
        elif window.first_complete_coverage_duration_s is not None:
            length_evidence = (
                f"{event_need}；最短完整覆蓋 {text('window_first_complete_coverage_duration')}，"
                f"但 worst-model MAE {text('window_first_complete_worst_model_mae')} 未達 "
                f"{text('window_mae_max')}；沒有安全短窗口，短於完整 steady-state → caution"
            )
            length_action = "caution"
        else:
            length_evidence = (
                f"{event_need}；canonical sweep 沒有完整覆蓋長度，使用完整 steady-state"
            )
            length_action = "caution"
        length_grade = "Strong"
        length_source = window.source

    missing_evidence = (
        f"stress missing_20 P2 {text('stress_missing_20_p2_mae')}、"
        f"missing_40 {text('stress_missing_40_p2_mae')}、"
        f"missing_60 {text('stress_missing_60_p2_mae')}；"
        f"本資料集 {text('scope_n_incomplete_clips')}/{text('scope_n_fusion_clips')} clips "
        f"不完整（complete fraction {text('scope_complete_fraction')}）；"
        ">40% → caution、>60% → stop；這是 synthetic 證據"
    )
    incomplete_fraction = 1.0 - float(numbers["scope_complete_fraction"].value)
    missing_action = (
        "stop"
        if incomplete_fraction > 0.6
        else ("caution" if incomplete_fraction > 0.4 else "report")
    )
    position_evidence = (
        f"stress window_shift_p0p5 P2 {text('stress_window_shift_p0p5_p2_mae')}、"
        f"window_shift_p1p0 {text('stress_window_shift_p1p0_p2_mae')}；"
        "裁掉 steady-state 結尾 >0.5 s → caution、>1 s → stop"
    )
    model_evidence = (
        f"前三名依 MAE 為 {top_three_text}；head-to-head（wins/ties/losses）："
        f"{head_to_head_text}；CI 重疊，不能宣稱顯著較好；"
        "OpenPose → independent check；未報告 model/version → stop"
    )
    if agreement is None:
        agreement_evidence = "agreement panel 已停用；沒有跨模型一致與 common-mode 訊號"
        agreement_grade = "Not validated"
        agreement_source = dataset.source
    else:
        agreement_evidence = (
            f"overall ρ={text('agreement_overall_rho')}"
            f"（95% CI {text('agreement_overall_ci_low')}–{text('agreement_overall_ci_high')}）、"
            f"median cross-model range {text('agreement_median_cadence_range')}；"
            f"common-mode n={text('agreement_common_mode_cases')}，"
            f"{agreement.detection_status}；強烈分歧 → caution，一致 → 仍不保證"
        )
        agreement_grade = "Moderate" if agreement.n_common_mode_cases >= 5 else "Weak"
        agreement_source = agreement.source
    camera_evidence = (
        f"{text('n_participants')} 位高齡者、單一 TOAGA、室內直線行走；"
        f"transport T1 {transport.t1_status}、T2 {transport.t2_status}；"
        "不在 TOAGA 相機／族群範圍 → 不宣稱可用；需要外部多模型資料集；"
        "cross-camera transport 不是 external validation"
    )
    camera_grade = (
        "Moderate"
        if transport.t1_status == "supported" and transport.t2_status == "reached"
        else "Weak"
    )
    return (
        ChecklistRow(
            item="影片長度／步態週期數",
            action=length_action,
            grade=length_grade,
            evidence=length_evidence,
            source=length_source,
        ),
        ChecklistRow(
            item="缺失率與長 gap",
            action=missing_action,
            grade="Moderate",
            evidence=missing_evidence,
            source=stress.source,
        ),
        ChecklistRow(
            item="時間窗位置",
            action="caution",
            grade="Strong",
            evidence=position_evidence,
            source=stress.source,
        ),
        ChecklistRow(
            item="模型選擇",
            action="caution",
            grade="Strong",
            evidence=model_evidence,
            source=dataset.source,
        ),
        ChecklistRow(
            item="跨模型一致",
            action="caution",
            grade=agreement_grade,
            evidence=agreement_evidence,
            source=agreement_source,
        ),
        ChecklistRow(
            item="相機視角與場域",
            action="caution",
            grade=camera_grade,
            evidence=camera_evidence,
            source=transport.source,
        ),
    )


def _limitations(
    numbers: Mapping[str, NumberRecord],
    dataset: DatasetSummary,
    coverage: CoverageSummary,
    agreement: AgreementSummary | None,
    window: WindowSummary | None,
    camera: CameraSummary | None,
    panels: Mapping[str, PanelStatus],
    transport: TransportSummary,
) -> tuple[str, ...]:
    def text(key: str) -> str:
        return format_number(numbers[key])

    if agreement is not None and agreement.n_common_mode_cases < 5:
        common_mode = (
            f"common-mode 只有 n={text('agreement_common_mode_cases')}，"
            "failure rate 不可估計，不能說 abstention 有效。"
        )
    elif agreement is not None:
        common_mode = (
            f"common-mode 觀察 n={text('agreement_common_mode_cases')}，"
            "仍有個案代表性限制，不能當作已驗證的 abstention 規則。"
        )
    else:
        common_mode = "agreement panel 已停用，common-mode 無法估計。"
    if window is None or not panels["windows"].enabled:
        window_row = "window-length panel 已停用，沒有 canonical 短窗口建議。"
    elif window.selected_duration_s is None:
        if window.first_complete_coverage_duration_s is not None:
            window_row = (
                f"window sweep 沒有安全長度；"
                f"{text('window_first_complete_coverage_duration')} 雖完整覆蓋，"
                f"但 worst-model MAE {text('window_first_complete_worst_model_mae')}，"
                "短窗口建議只能當 descriptive，不是臨床門檻。"
            )
        else:
            window_row = "window sweep 沒有完整覆蓋的長度，短窗口建議只能當 descriptive。"
    else:
        window_row = (
            f"window sweep 選定 {text('window_selected_duration')}；"
            "短窗口建議仍只適用於這個 protocol。"
        )
    if camera is None or not panels["camera_stratified"].enabled:
        camera_note = "camera-stratified panel 已停用"
    else:
        camera_note = (
            "camera-stratified 是 secondary descriptive，不是 transport 或 external validation"
        )
    transport_text = (
        f"Cross-camera transport 整體為 {transport.overall_status}；T1 {transport.t1_status}"
    )
    if transport.t1_spearman is not None:
        transport_text += (
            f"（ρ={text('transport_t1_rho')}，95% CI "
            f"{text('transport_t1_ci_low')}–{text('transport_t1_ci_high')}）"
        )
    transport_text += (
        f"、T2 {transport.t2_status}（coverage {text('transport_t2_coverage')}，"
        f"目標 {text('transport_t2_target_coverage')}）、T3 {transport.t3_status}；"
        "只界定相機視角 transport 的邊界。"
    )
    if coverage.shortfall:
        coverage_row = (
            f"Coverage 只有 {text('coverage_primary')}（目標 {text('coverage_target')}）；"
            f"{text('coverage_excluded_participants')}受試者被排除"
            f"（{text('coverage_participant_exclusion_fraction')}），"
            "G2/S1/S2 因此 not_estimable。"
        )
    else:
        coverage_row = (
            f"Coverage 為 {text('coverage_primary')}（目標 {text('coverage_target')}），"
            "primary set 已達門檻；G2/S1/S2 不因覆蓋率不足而降級。"
        )
    return (
        f"{text('n_participants')}高齡者、單一 TOAGA 資料集；不能外推為臨床或族群結論。",
        "沒有外部多模型資料集；cross-camera transport 只測同資料集、同 reference、"
        "同 protocol 的相機視角轉移，不是 external validation。",
        "Health&Gait 只有 AlphaPose、沒有來源 RGB；ESS=1，不能測試 fusion、ESS 或 "
        "common-mode；synthetic perturbations 也不是真實場域失效模式。",
        f"{camera_note}；checklist 未經前瞻驗證，不能當作決策規則。",
        f"G4 點估計 ρ={text('reliability_overall_rho')}，但 95% CI "
        f"{text('reliability_overall_ci_low')}–{text('reliability_overall_ci_high')} "
        f"跨過 {text('reliability_g4_threshold')}，屬弱證據。",
        f"P2 的 MAE {text('p2_mae')} 未達 G1 {text('g1_threshold')}，與 Detectron "
        f"{text('b3_mae')} 的差距小於不確定性。",
        coverage_row,
        common_mode,
        window_row,
        transport_text,
    )


def _references() -> tuple[str, ...]:
    return (
        (
            "Mehdizadeh, S., Nabavi, H., Sabo, A., Arora, T., Iaboni, A., & Taati, B. "
            "(2022). The Toronto Older Adults Gait Archive: video and 3D inertial motion "
            "capture data of older adults' walking. Scientific Data, 9, 398. "
            "https://doi.org/10.1038/s41597-022-01495-z"
        ),
        (
            "Zafra-Palma, J., Marin-Jimenez, N., Castro-Pinero, J., Cuenca-Garcia, M., "
            "Munoz-Salinas, R., & Marin-Jimenez, M. J. (2025). Health & Gait: a dataset "
            "for gait-based analysis. Scientific Data, 12, 44. "
            "https://doi.org/10.1038/s41597-024-04327-4"
        ),
        (
            "Cao, Z., Hidalgo, G., Simon, T., Wei, S.-E., & Sheikh, Y. (2021). OpenPose: "
            "realtime multi-person 2D pose estimation using part affinity fields. "
            "IEEE Transactions on Pattern Analysis and Machine Intelligence, 43(1), 172-186."
        ),
        (
            "Fang, H.-S., Li, J., Tang, H., Xu, C., Zhu, H., Xiu, Y., Li, Y.-L., & Lu, C. "
            "(2023). AlphaPose: whole-body regional multi-person pose estimation and tracking "
            "in real time. IEEE Transactions on Pattern Analysis and Machine Intelligence, "
            "45(6), 7157-7173. https://doi.org/10.1109/TPAMI.2022.3222784"
        ),
        (
            "Wu, Y., Kirillov, A., Massa, F., Lo, W.-Y., & Girshick, R. (2019). "
            "Detectron2. https://github.com/facebookresearch/detectron2"
        ),
        (
            "Bland, J. M., & Altman, D. G. (1986). Statistical methods for assessing "
            "agreement between two methods of clinical measurement. The Lancet, 327(8476), "
            "307-310."
        ),
        (
            "Collins, G. S., Reitsma, J. B., Altman, D. G., & Moons, K. G. M. (2015). "
            "Transparent reporting of a multivariable prediction model for individual "
            "prognosis or diagnosis (TRIPOD): the TRIPOD statement. BMJ, 350, g7594."
        ),
        (
            "Steyerberg, E. W., & Vergouwe, Y. (2014). Towards better clinical prediction "
            "models: seven steps for development and an ABCD for validation. European Heart "
            "Journal, 35(29), 1925-1931."
        ),
        (
            "Stenum, J., Rossi, C., & Roemmich, R. T. (2021). Two-dimensional video-based "
            "analysis of human gait using pose estimation. PLOS Computational Biology, "
            "17(4), e1008935."
        ),
        (
            "Geifman, Y., & El-Yaniv, R. (2017). Selective classification for deep neural "
            "networks. Advances in Neural Information Processing Systems, 30."
        ),
    )


def _provenance(
    run_id: str,
    artifact_role: str,
    git_dirty: bool,
    generated_at_utc: str,
    code_commit: str,
    config_sha256: str,
    uv_lock_sha256: str,
    artifacts: Sequence[Artifact],
) -> Provenance:
    refs = tuple(
        SourceRef(
            artifact=artifact.name,
            run_id=str(artifact.payload["run_id"]),
            field_path="",
            sha256=artifact.sha256,
            git_commit=str(artifact.payload.get("git_commit") or "") or None,
            config_sha256=str(artifact.payload.get("config_sha256") or "") or None,
        )
        for artifact in artifacts
    )
    return Provenance(
        run_id=run_id,
        artifact_role=artifact_role,
        git_dirty=git_dirty,
        code_commit=code_commit,
        generated_at_utc=generated_at_utc,
        artifacts=refs,
        config_sha256=config_sha256,
        uv_lock_sha256=uv_lock_sha256,
    )


def _method(methods: Sequence[MethodRow], name: str) -> MethodRow:
    for row in methods:
        if row.method == name:
            return row
    raise StageError("report", f"report has no method row {name}")


def _gate_status(gates: Sequence[GateRow], code: str) -> str:
    for row in gates:
        if row.gate == code:
            return row.status
    raise StageError("report", f"report has no gate row {code}")


def _sections(
    numbers: Mapping[str, NumberRecord],
    dataset: DatasetSummary,
    scope: MeasurementScope,
    methods: Sequence[MethodRow],
    head_to_head: Sequence[HeadToHeadRow],
    gates: Sequence[GateRow],
    reliability: ReliabilitySummary,
    coverage: CoverageSummary,
    stress: StressSummary,
    window: WindowSummary | None,
    camera: CameraSummary | None,
    agreement: AgreementSummary | None,
    representative: RepresentativeClip | None,
    transport: TransportSummary,
    limitations: Sequence[str],
    references: Sequence[str],
    title: str,
    subtitle: str,
    thesis: str,
) -> tuple[Section, ...]:
    def text(key: str) -> str:
        return _placeholder(key)

    p2 = _method(methods, "P2")
    b3 = _method(methods, "B3")
    b1 = _method(methods, "B1")
    ranked_methods = sorted(
        (row for row in methods if not row.is_oracle),
        key=lambda row: (row.mae_steps_min, row.method),
    )
    top_three = ranked_methods[:3]
    top_three_text = "、".join(
        f"{row.method} {row.label} {text(f'{row.method.lower()}_mae')}" for row in top_three
    )
    head_to_head_text = "；".join(
        f"{row.method} vs {row.reference_method} {row.wins}/{row.ties}/{row.losses}"
        for row in head_to_head
    )
    gate_status = {row.gate: row.status for row in gates}
    missing_gates = [gate for gate in GATE_CODES if gate not in gate_status]
    if missing_gates:
        raise StageError("report", f"report is missing gates: {', '.join(missing_gates)}")
    not_estimable = [gate for gate in GATE_CODES if gate_status[gate] == "not_estimable"]

    frame_rate = "未記錄" if scope.frame_rate_hz is None else text("scope_frame_rate_hz")
    methods_content = [
        f"TOAGA：{text('n_participants')}高齡者、{text('n_clips')}、"
        f"完整三元組 {text('n_complete_case_clips')}、{text('n_models')}姿勢模型。",
        f"量測範圍：{scope.camera_view}；frame rate {frame_rate}；"
        f"calibration {scope.calibration_status}；座標框 {scope.coordinate_frame}。",
        f"缺失資料：{text('scope_n_incomplete_clips')}/{text('scope_n_fusion_clips')} "
        f"不完整，complete fraction {text('scope_complete_fraction')}。",
        "分析單位為受試者層級；participant-level split、固定 gates、"
        "participant-clustered bootstrap。",
        f"Reliability：LOSO ridge；stress：{text('stress_n_conditions')}（pose-level）。",
    ]
    methods_visuals = ["pipeline_diagram", "csv_schema", "manifest_schema"]
    if window is not None:
        methods_content.append(
            f"Window：{text('window_n_conditions')}，paired full-clip reference；"
            f"event detector 需 ≥{text('window_event_min_stride_intervals')}、"
            f"≥{text('window_event_min_events_per_side')}。"
        )
        methods_visuals.append("window_curve")
    if agreement is not None:
        methods_content.append(
            "Agreement：cross-model range、within-subject ρ 與 common-mode 觀察。"
        )
        methods_visuals.append("agreement_scatter")
    if camera is not None:
        methods_content.append("Camera：top/bottom 與 direction 的 secondary descriptive 分層。")
        methods_visuals.append("camera_stratified")
    methods_content.extend(
        (
            "Transport：top/bottom 相機、participant-disjoint、camera-disjoint；"
            "T1／T2／T3 為預先登記的 secondary checks。",
            "External harness 的資料契約要求 ≥2 個 pose models、reference cadence、"
            "participant ID、fps、view；缺欄位時 fail closed。",
        )
    )
    methods_visuals.append("transport_harness")

    gate_sentence = (
        "Gates：" + "、".join(f"{gate} {gate_status[gate]}" for gate in GATE_CODES) + "。"
    )
    if not_estimable:
        gate_sentence += (
            f"{'、'.join(not_estimable)} 為 not_estimable，因 primary coverage 只有 "
            f"{text('coverage_primary')}。"
        )

    results_content = [
        f"P2 subject-level MAE 為 {text('p2_mae')}"
        f"（95% CI {text('p2_mae_ci_low')} 到 {text('p2_mae_ci_high')}），"
        f"Detectron 為 {text('b3_mae')}，AlphaPose 為 {text('b1_mae')}，"
        f"OpenPose 為 {text('b2_mae')}。",
        f"前三名依 MAE 為 {top_three_text}；head-to-head（wins/ties/losses）："
        f"{head_to_head_text}。",
        "Reliability 與誤差相關：overall ρ="
        f"{text('reliability_overall_rho')}"
        f"（95% CI {text('reliability_overall_ci_low')} 到 "
        f"{text('reliability_overall_ci_high')}）、"
        f"within-subject ρ={text('reliability_within_rho')}；"
        "G4 只測 ranking，不測 calibration。",
        f"Coverage 目標 {text('coverage_target')}，"
        f"實際 {text('coverage_actual')}"
        f"（{text('coverage_retained')}）；primary 為 {text('coverage_primary')}"
        f"（{text('coverage_primary_clips')}）；G1 狀態為 {gate_status['G1']}。",
        f"Coverage curve：100% universe（{text('coverage_point_0_n_clips')}）"
        f"P2 MAE {text('coverage_point_0_p2_mae')}；"
        f"primary set（{text('coverage_point_1_n_clips')}）"
        f"P2 MAE {text('coverage_point_1_p2_mae')}；retained set 為 "
        f"{text('coverage_retained')}，沒有獨立 retained-set MAE；"
        "不把 primary MAE 說成 80% MAE。",
        f"False-confidence：{text('false_confidence_numerator_clips')}/"
        f"{text('false_confidence_denominator_clips')} clips，threshold "
        f"{text('false_confidence_threshold')}、ESS≥{text('false_confidence_min_ess')}；"
        "n=1，不能估計 failure rate。",
        gate_sentence,
        f"Stress：{text('stress_n_conditions')}，"
        f"clean 排序第一為 {stress.best_label}"
        f"（MAE {text('stress_best_mae')}）；"
        f"P2 MAE 範圍 {text('stress_p2_mae_min')}–{text('stress_p2_mae_max')}；"
        f"最佳方法改變 {text('stress_n_ranking_changes')} 次；"
        f"Detectron top {text('stress_detectron_top_count')}、"
        f"P2 top {text('stress_p2_top_count')}；"
        f"P2 mean rank {text('stress_p2_mean_rank')}、worst rank "
        f"{text('stress_p2_worst_rank')}。",
    ]
    if window is not None:
        if window.selected_duration_s is not None:
            results_content.append(
                f"Window：選定 {text('window_selected_duration')}；"
                f"paired MAE 門檻 {text('window_paired_mae_max')}。"
            )
        elif window.first_complete_coverage_duration_s is not None:
            results_content.append(
                f"Window：{text('window_n_conditions')}；"
                f"最短完整覆蓋為 {text('window_first_complete_coverage_duration')}，"
                f"failure rate {text('window_first_complete_failure_rate_all')}、"
                f"attempted {text('window_first_complete_n_attempted')}、"
                f"ok {text('window_first_complete_n_ok')}、"
                f"observed stride cycles "
                f"{text('window_first_complete_observed_stride_cycles_median')}，"
                f"但 worst-model MAE {text('window_first_complete_worst_model_mae')} 未達 "
                f"{text('window_mae_max')}、paired MAE "
                f"{text('window_first_complete_worst_paired_mae')} 未達 "
                f"{text('window_paired_mae_max')}，因此沒有選定安全長度。"
            )
        else:
            results_content.append(
                f"Window：{text('window_n_conditions')}；"
                "沒有完整覆蓋的長度，"
                f"paired MAE 門檻 {text('window_paired_mae_max')}。"
            )
    else:
        results_content.append("Window panel 已停用。")
    if agreement is not None:
        results_content.append(
            f"Agreement：overall ρ={text('agreement_overall_rho')}"
            f"（95% CI {text('agreement_overall_ci_low')} 到 "
            f"{text('agreement_overall_ci_high')}）、"
            f"within ρ={text('agreement_within_rho')}；"
            f"median cross-model range {text('agreement_median_cadence_range')}；"
            f"common-mode 觀察 n={text('agreement_common_mode_cases')}"
            f"（{agreement.detection_status}）；"
            "agreement 是 warning，不是 proof。"
        )
    else:
        results_content.append("Agreement panel 已停用。")
    if camera is not None:
        top = next((row for row in camera.rows if row.camera == "top"), None)
        bottom = next((row for row in camera.rows if row.camera == "bottom"), None)
        if top is None or bottom is None:
            raise StageError("report", "camera summary is missing top or bottom marginal")
        if "camera_top_p2_mae" in numbers and "camera_bottom_p2_mae" in numbers:
            results_content.append(
                f"Camera：P2 MAE top {text('camera_top_p2_mae')}、"
                f"bottom {text('camera_bottom_p2_mae')}；"
                f"{text('camera_n_clips')}／{text('camera_n_participants')}；"
                "secondary descriptive。"
            )
        else:
            results_content.append(
                "Camera：top/bottom 的 P2 cell 不足以估計，僅保留 descriptive 分層；"
                "secondary descriptive。"
            )
    else:
        results_content.append("Camera-stratified panel 已停用。")
    transport_text = (
        f"Cross-camera transport 整體狀態為 {transport.overall_status}；T1 {transport.t1_status}"
    )
    if transport.t1_spearman is not None:
        transport_text += (
            f"（ρ={text('transport_t1_rho')}，95% CI "
            f"{text('transport_t1_ci_low')}–{text('transport_t1_ci_high')}）"
        )
    transport_text += (
        f"、T2 {transport.t2_status}（coverage={text('transport_t2_coverage')}，"
        f"target={text('transport_t2_target_coverage')}，"
        f"retained {text('transport_t2_retained')}/{text('transport_t2_target_retained')}；"
        f"ESS excluded {text('transport_t2_ess_excluded')}、"
        f"common-mode excluded {text('transport_t2_common_mode_excluded')}、"
        f"both {text('transport_t2_both_excluded')}）"
        f"、T3 {transport.t3_status}"
    )
    if transport.t3_median_delta_mae is not None:
        if transport.t3_ci_low is not None and transport.t3_ci_high is not None:
            transport_text += (
                f"（ΔMAE={text('transport_t3_median_delta')}，95% CI "
                f"{text('transport_t3_ci_low')}–{text('transport_t3_ci_high')}）"
            )
        else:
            transport_text += f"（ΔMAE={text('transport_t3_median_delta')}，CI not estimable）"
    transport_text += "。"
    results_content.append(transport_text)

    results_visuals = [
        "mae_dot_plot",
        "per_subject_errors",
        "bland_altman",
        "calibration_bins",
        "reliability_ranking",
        "coverage_curve",
        "stress_family_plot",
    ]
    if window is not None:
        results_visuals.append("window_curve")
    if agreement is not None:
        results_visuals.append("agreement_scatter")
    if camera is not None:
        results_visuals.append("camera_stratified")
    results_visuals.extend(("transport_dumbbell", "trust_checklist"))

    motivation_content = [
        "步頻是高齡者步態的核心時序量，但姿勢估計誤差會沿管線放大。",
        "同一個動作、不同模型可能給出不同答案；現有文獻多只報平均精度，較少報何時不可信。",
        (
            f"代表 clip 的 cross-model range 為 {text('representative_cadence_range')}，"
            f"Xsens reference 為 {text('representative_reference_cadence')}；"
            "選取規則寫在 deck data。"
            if representative is not None
            else "agreement panel 停用，沒有代表 clip。"
        ),
    ]

    limitations_sources = [
        dataset.source,
        coverage.source,
        reliability.source,
        stress.source,
        transport.source,
    ]
    if window is not None:
        limitations_sources.append(window.source)
    if agreement is not None:
        limitations_sources.append(agreement.source)
    if camera is not None:
        limitations_sources.append(camera.source)

    sections = (
        _section(
            "cover",
            (title, subtitle, thesis),
            (dataset.source,),
            (),
            numbers,
        ),
        _section(
            "toc",
            ("七個內容區段與起始頁碼由 deck builder 依最終頁數計算。",),
            (dataset.source,),
            (),
            numbers,
        ),
        _section(
            "purpose",
            (
                "回答三件事：視覺步頻測量是否可重現、不確定性是否被如實報告、"
                "以及哪些結論超出資料支持範圍。",
                "RQ1 精度基準、RQ2 可靠度與選擇性預測、RQ3 敏感度與失效、"
                "RQ4 cross-camera transport 與 external readiness。",
                "交付物是 evidence-graded trust checklist，不是新模型，也不是診斷工具。",
            ),
            (dataset.source, scope.source),
            ("four_layer_diagram", "dataset_readiness_matrix"),
            numbers,
        ),
        _section(
            "motivation",
            tuple(motivation_content),
            (dataset.source, representative.source if representative else dataset.source),
            ("model_disagreement", "synthetic_skeleton"),
            numbers,
        ),
        _section(
            "methods",
            tuple(methods_content),
            (dataset.source, scope.source, p2.source, stress.source, transport.source),
            tuple(methods_visuals),
            numbers,
        ),
        _section(
            "results",
            tuple(results_content),
            (
                p2.source,
                b3.source,
                b1.source,
                reliability.source,
                coverage.source,
                stress.source,
                transport.source,
            ),
            tuple(results_visuals),
            numbers,
        ),
        _section(
            "limitations",
            tuple(limitations),
            tuple(limitations_sources),
            ("dataset_readiness_matrix", "coverage_curve"),
            numbers,
        ),
        _section(
            "conclusion",
            (
                "三個 lesson：fusion 不是唯一瓶頸、reliability≠calibration、"
                "domain 與量測條件是第一階。",
                "條件式信任：先檢查量測條件、模型選擇、品質訊號、場域與 provenance，"
                "再決定要不要報告這個步頻值。",
                "下一步是 external test protocol 與前瞻驗證；"
                "不是把 negative result 包裝成臨床工具。",
            ),
            (p2.source, reliability.source, transport.source, stress.source),
            ("trust_checklist", "transport_dumbbell"),
            numbers,
        ),
        _section(
            "references",
            tuple(references),
            (dataset.source,),
            ("provenance_manifest",),
            numbers,
        ),
        _section(
            "closing",
            ("謝謝；問題與討論。", "這是測量與決策支援研究，不是診斷、跌倒預測或治療建議。"),
            (dataset.source,),
            (),
            numbers,
        ),
    )
    return sections


def _section(
    name: str,
    content: Sequence[str],
    sources: Sequence[SourceRef],
    visual_ids: Sequence[str],
    numbers: Mapping[str, NumberRecord],
) -> Section:
    keys: list[str] = []
    for text in content:
        keys.extend(PLACEHOLDER_PATTERN.findall(text))
    rendered = tuple(_render_content(text, numbers) for text in content)
    refs = list(sources)
    seen = {ref.artifact for ref in refs}
    for key in keys:
        ref = numbers[key].source
        if ref.artifact not in seen:
            refs.append(ref)
            seen.add(ref.artifact)
    return Section(
        name=name,
        title=SECTION_TITLES[name],
        content=rendered,
        sources=tuple(refs),
        visual_ids=tuple(visual_ids),
        number_keys=tuple(dict.fromkeys(keys)),
    )


def _iter_source_refs(value: Any, path: str) -> Sequence[tuple[SourceRef, str]]:
    """Collect every provenance reference in a report subtree.

    ``Provenance.artifacts`` is the allow-list of canonical artefacts, so it is
    skipped: its entries deliberately carry no field path.
    """

    if isinstance(value, SourceRef):
        return ((value, path),)
    if isinstance(value, Provenance):
        return ()
    refs: list[tuple[SourceRef, str]] = []
    if is_dataclass(value):
        for name in value.__dataclass_fields__:
            child = f"{path}.{name}" if path else name
            refs.extend(_iter_source_refs(getattr(value, name), child))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            refs.extend(_iter_source_refs(item, f"{path}[{key!r}]"))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            refs.extend(_iter_source_refs(item, f"{path}[{index}]"))
    return tuple(refs)


def _validate_source_refs(report: ReportData) -> None:
    """Require every summary and section source to name a known canonical artefact."""

    known = {ref.artifact: ref.sha256 for ref in report.provenance.artifacts}
    for ref, path in _iter_source_refs(report, "report"):
        if not ref.artifact or not ref.run_id or not ref.field_path:
            raise StageError("report", f"{path} has an incomplete source")
        if not ref.sha256:
            raise StageError("report", f"{path} has no artefact hash")
        if known.get(ref.artifact) != ref.sha256:
            raise StageError(
                "report",
                f"{path} source {ref.artifact} is not in the report provenance",
            )


def _validate_sections(sections: Sequence[Section], numbers: Mapping[str, NumberRecord]) -> None:
    if tuple(section.name for section in sections) != SECTION_ORDER:
        raise StageError("report", "report sections are missing or out of order")
    for section in sections:
        if not section.content or any(not text.strip() for text in section.content):
            raise StageError("report", f"section {section.name} has empty content")
        if not section.sources:
            raise StageError("report", f"section {section.name} has no source")
        if section.name in CONTENT_SECTIONS and not section.visual_ids:
            raise StageError("report", f"content section {section.name} has no visual")
        source_artifacts = {ref.artifact for ref in section.sources}
        for text in section.content:
            for key in PLACEHOLDER_PATTERN.findall(text):
                if key not in numbers:
                    raise StageError(
                        "report",
                        f"section {section.name} references unknown number {key}",
                    )
        for key in section.number_keys:
            if key not in numbers:
                raise StageError(
                    "report",
                    f"section {section.name} references unknown number {key}",
                )
            if numbers[key].source.artifact not in source_artifacts:
                raise StageError(
                    "report",
                    (
                        f"section {section.name} references {key} from "
                        f"{numbers[key].source.artifact} but does not list that source"
                    ),
                )


def _validate_toc(toc: Sequence[TocEntry]) -> None:
    if tuple(entry.section for entry in toc) != CONTENT_SECTIONS:
        raise StageError("report", "toc does not list the seven content sections in order")
    for entry in toc:
        if entry.start_page < 1:
            raise StageError("report", f"toc entry {entry.section} has an invalid start page")
    if any(left.start_page >= right.start_page for left, right in zip(toc, toc[1:], strict=False)):
        raise StageError("report", "toc start pages are not strictly increasing")


def _stress_conditions(payloads: Mapping[str, Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
    return payloads["stress_pose"]["conditions"]


def _stress_p2_values(payloads: Mapping[str, Mapping[str, Any]]) -> list[float]:
    values: list[float] = []
    for condition in _stress_conditions(payloads):
        p2 = _method_row(condition["methods"], "P2")
        values.append(float(p2["mae_steps_min"]))
    return values


def _stress_p2_ranks(payloads: Mapping[str, Mapping[str, Any]]) -> list[float]:
    ranks: list[float] = []
    for condition in _stress_conditions(payloads):
        p2 = _method_row(condition["methods"], "P2")
        if p2.get("rank") is None:
            raise StageError("report", "stress condition has no P2 rank")
        ranks.append(float(p2["rank"]))
    return ranks


def _window_centered(payloads: Mapping[str, Mapping[str, Any]]) -> Mapping[str, Any]:
    return payloads["window_sweep"]["minimum_duration"]["primary"]["all_models"]["centered"]


def _first_window_check(
    payloads: Mapping[str, Mapping[str, Any]],
    field: str,
) -> Mapping[str, Any]:
    for check in _window_centered(payloads)["checks"]:
        if check.get(field) is True:
            return check
    raise StageError("report", f"window sweep has no check with {field} == true")


_DERIVATION_CHECKS: Mapping[str, Callable[[Mapping[str, Mapping[str, Any]]], float | int]] = {
    "n_models": lambda payloads: len(payloads["internal"]["config"]["models"]),
    "coverage_target": lambda payloads: (
        float(payloads["internal"]["coverage_plan"]["target_retained"])
        / int(payloads["internal"]["coverage_plan"]["n_clips"])
    ),
    "coverage_retained": lambda payloads: len(
        payloads["internal"]["coverage_plan"]["retained_clip_keys"]
    ),
    "coverage_primary_clips": lambda payloads: len(
        payloads["internal"]["coverage_plan"]["primary_clip_keys"]
    ),
    "coverage_excluded_participants": lambda payloads: len(
        payloads["internal"]["coverage_plan"]["excluded_subjects"]
    ),
    "stress_p2_mae_min": lambda payloads: min(_stress_p2_values(payloads)),
    "stress_p2_mae_max": lambda payloads: max(_stress_p2_values(payloads)),
    "stress_n_ranking_changes": lambda payloads: sum(
        1
        for condition in _stress_conditions(payloads)
        if (condition.get("vs_control") or {}).get("top_method_changed") is True
    ),
    "stress_detectron_top_count": lambda payloads: sum(
        1 for condition in _stress_conditions(payloads) if condition["ranking"][0] == "B3"
    ),
    "stress_p2_top_count": lambda payloads: sum(
        1 for condition in _stress_conditions(payloads) if condition["ranking"][0] == "P2"
    ),
    "stress_p2_mean_rank": lambda payloads: (
        sum(_stress_p2_ranks(payloads)) / len(_stress_p2_ranks(payloads))
    ),
    "stress_p2_worst_rank": lambda payloads: max(_stress_p2_ranks(payloads)),
    "window_n_conditions": lambda payloads: len(payloads["window_sweep"]["conditions"]),
    "window_n_durations": lambda payloads: len(
        {float(row["duration_s"]) for row in payloads["window_sweep"]["conditions"]}
    ),
    "window_first_complete_coverage_duration": lambda payloads: float(
        _first_window_check(payloads, "coverage_complete")["duration_s"]
    ),
    "window_first_complete_worst_model_mae": lambda payloads: float(
        _first_window_check(payloads, "coverage_complete")["worst_model_mae_steps_min"]
    ),
    "window_first_complete_worst_paired_mae": lambda payloads: float(
        _first_window_check(payloads, "coverage_complete")["worst_model_paired_mae_steps_min"]
    ),
    "window_first_satisfying_duration": lambda payloads: float(
        _first_window_check(payloads, "satisfies")["duration_s"]
    ),
    "transport_n_participants": lambda payloads: len(payloads["transport"]["participants"]),
}


def _validate_numbers(
    numbers: Mapping[str, NumberRecord],
    artifacts: Mapping[str, Artifact],
) -> None:
    payloads = {name: artifact.payload for name, artifact in artifacts.items()}
    for key, record in numbers.items():
        if not key:
            raise StageError("report", "deck number has an empty key")
        if isinstance(record.value, bool) or not isinstance(record.value, (int, float)):
            raise StageError("report", f"deck number {key} is not numeric")
        if not math.isfinite(float(record.value)):
            raise StageError("report", f"deck number {key} is not finite")
        artifact = artifacts.get(record.source.artifact)
        if artifact is None:
            raise StageError(
                "report",
                f"deck number {key} references unknown artefact {record.source.artifact}",
            )
        if record.source.run_id != artifact.payload.get("run_id"):
            raise StageError("report", f"deck number {key} has a stale run_id")
        if record.source.sha256 is not None and record.source.sha256 != artifact.sha256:
            raise StageError("report", f"deck number {key} has a stale artefact hash")
        if not record.source.field_path:
            raise StageError("report", f"deck number {key} has no field path")
        resolve_field_path(artifact.payload, record.source.field_path)
        if record.source.derivation is not None:
            if not record.source.derivation.strip():
                raise StageError("report", f"deck number {key} has an empty derivation")
            check = _DERIVATION_CHECKS.get(key)
            if check is None:
                raise StageError(
                    "report",
                    f"deck number {key} has no registered derivation check",
                )
            expected = check(payloads)
            if isinstance(expected, bool) or not isinstance(expected, (int, float)):
                raise StageError("report", f"deck number {key} derivation is not numeric")
            if not math.isclose(float(expected), float(record.value), rel_tol=0.0, abs_tol=1e-12):
                raise StageError(
                    "report",
                    (
                        f"deck number {key} value {record.value!r} does not match "
                        f"its derivation {expected!r}"
                    ),
                )
            continue
        resolved = resolve_field_path(artifact.payload, record.source.field_path)
        if isinstance(resolved, bool) or not isinstance(resolved, (int, float)):
            raise StageError(
                "report",
                f"deck number {key} field path does not resolve to a number",
            )
        if not math.isclose(float(resolved), float(record.value), rel_tol=0.0, abs_tol=1e-12):
            raise StageError(
                "report",
                (
                    f"deck number {key} value {record.value!r} does not match "
                    f"{record.source.field_path} value {resolved!r}"
                ),
            )
