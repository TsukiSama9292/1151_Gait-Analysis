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

from .calibration import (
    CalibrationDecision,
    CalibrationStatus,
    ConformalCalibrationConfig,
    DeploymentInterval,
)
from .errors import StageError
from .weights import WeightExplorationConfig

SECTION_ORDER = (
    "cover",
    "toc",
    "older_adults",
    "why_trust",
    "before_after",
    "timeline",
    "questions",
    "data",
    "methods",
    "accuracy",
    "reliability",
    "robustness",
    "calibration",
    "weights",
    "positioning",
    "checklist",
    "limitations",
    "conclusion",
    "references",
    "closing",
    "backup_thresholds",
    "backup_glossary",
)
CONTENT_SECTIONS = tuple(name for name in SECTION_ORDER if name not in {"cover", "toc", "closing"})
SECTION_TITLES = {
    "cover": "封面",
    "toc": "目錄",
    "older_adults": "這份研究和銀髮族有什麼關係",
    "why_trust": "為什麼一個步頻數字還不夠",
    "before_after": "從提案到結案：Before / After",
    "timeline": "中間發生了什麼",
    "questions": "我們想回答的四個問題",
    "data": "資料從哪裡來",
    "methods": "方法怎麼改",
    "accuracy": "哪個模型比較準",
    "reliability": "信心分數能不能預測誤差",
    "robustness": "換條件、換相機還成立嗎",
    "calibration": "把不確定性變成區間",
    "weights": "調整權重有沒有用",
    "positioning": "信心分數不是首創，我們不同在哪",
    "checklist": "貢獻與可信使用檢查表",
    "limitations": "限制、倫理與不能說的話",
    "conclusion": "結論：三個帶走的訊息",
    "references": "參考文獻",
    "closing": "謝謝",
    "backup_thresholds": "備用：關鍵門檻與判定",
    "backup_glossary": "備用：名詞與常見問題",
}
# The table of contents groups the twenty main pages into six story beats plus
# the reference page. Backup pages are deliberately excluded.
TOC_GROUPS = (
    ("older_adults", "研究起點"),
    ("before_after", "研究歷程"),
    ("questions", "研究設計"),
    ("accuracy", "研究結果"),
    ("positioning", "研究定位"),
    ("conclusion", "收束"),
    ("references", "參考文獻"),
)
MIN_DECK_PAGES = 22
MAX_DECK_PAGES = 22
MAIN_DECK_PAGES = 20
BACKUP_DECK_PAGES = 2
CALIBRATION_STATUSES = frozenset(get_args(CalibrationStatus))
_DEFAULT_CALIBRATION = ConformalCalibrationConfig()
_DEFAULT_WEIGHTS = WeightExplorationConfig()
CALIBRATION_TARGET_LEVELS = dict(
    zip(_DEFAULT_CALIBRATION.coverage_targets, _DEFAULT_CALIBRATION.min_hits, strict=True)
)
CALIBRATION_WIDTH_LIMITS = dict(
    zip(
        _DEFAULT_CALIBRATION.coverage_targets,
        _DEFAULT_CALIBRATION.max_mean_width_steps_min,
        strict=True,
    )
)
CALIBRATION_METHOD_LABELS = {
    "grid": "格子搜尋",
    "ga": "基因演算法",
    "genetic": "基因演算法",
    "budget_aligned": "預算對齊",
}
CALIBRATION_STATUS_LABELS = {
    "supported": "達標",
    "supported_too_wide": "校準有效但區間太寬",
    "coverage_below_target": "覆蓋率未達目標",
    "not_estimable": "無法估計",
}
CALIBRATION_SCOPE_LABELS = {
    "calibrated": "已校準",
    "normalized_only": "僅正規化",
    "pixels_only": "僅像素",
    "not_applicable": "不適用",
    "unknown": "未知",
}
WEIGHT_DECISION_LABELS = {
    "exploratory_advantage": "探索性優勢",
    "budget_confounded": "預算混淆",
    "no_clear_difference": "無明確差異",
    "exploratory_signal": "探索性訊號",
    "negative_signal": "負向訊號",
    "no_evidence": "無證據支持更優",
}
DECK_TITLE = "步頻量測的可信邊界"
DECK_SUBTITLE = "高齡者影片步頻分析的可重現性、不確定性與校準"
DECK_THESIS = (
    "視覺步頻量測的價值，不在於選出哪一個模型，"
    "而在於能否說清楚這個數字在什麼條件下可信、什麼時候應該停止報告。"
)
REQUIRED_ARTIFACTS = (
    "internal",
    "reliability",
    "fusion",
    "stress_pose",
    "transport",
    "calibration",
    "weights",
)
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
    older_adults: int
    why_trust: int
    before_after: int
    timeline: int
    questions: int
    data: int
    methods: int
    accuracy: int
    reliability: int
    robustness: int
    calibration: int
    weights: int
    positioning: int
    checklist: int
    limitations: int
    conclusion: int
    references: int
    closing: int
    backup_thresholds: int
    backup_glossary: int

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
                f"deck has {self.total_pages} pages; expected exactly {MIN_DECK_PAGES}",
            )
        backup_pages = counts["backup_thresholds"] + counts["backup_glossary"]
        main_pages = self.total_pages - backup_pages
        if main_pages != MAIN_DECK_PAGES:
            raise StageError(
                "report",
                f"deck has {main_pages} main pages; expected {MAIN_DECK_PAGES}",
            )
        if backup_pages != BACKUP_DECK_PAGES:
            raise StageError(
                "report",
                f"deck has {backup_pages} backup pages; expected {BACKUP_DECK_PAGES}",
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
                f"page plan must contain exactly the canonical sections; "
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
    "older_adults": {
        "content": ((0, 1, 2),),
        "visuals": (("synthetic_skeleton",),),
    },
    "why_trust": {
        "content": ((0, 1, 2),),
        "visuals": (("model_disagreement", "per_subject_errors"),),
    },
    "before_after": {
        "content": ((0, 1, 2),),
        "visuals": (("three_act_map",),),
    },
    "timeline": {
        "content": ((0, 1, 2, 3),),
        "visuals": (("pipeline_diagram",),),
    },
    "questions": {
        "content": ((0, 1, 2, 3),),
        "visuals": (("calibration_loo_diagram",),),
    },
    "data": {
        "content": ((0, 1, 2, 3),),
        "visuals": (("dataset_readiness_matrix",),),
    },
    "methods": {
        "content": ((0, 1, 2, 3),),
        "visuals": (("pipeline_diagram",),),
    },
    "accuracy": {
        "content": ((0, 1, 2, 3),),
        "visuals": (("mae_dot_plot", "per_subject_errors"),),
    },
    "reliability": {
        "content": ((0, 1, 2, 3),),
        "visuals": (("reliability_ranking", "calibration_bins"),),
    },
    "robustness": {
        "content": ((0, 1, 2, 3),),
        "visuals": (("transport_dumbbell", "agreement_scatter"),),
    },
    "calibration": {
        "content": ((0, 1, 2, 3),),
        "visuals": (("calibration_intervals_80", "calibration_tradeoff_80_90"),),
    },
    "weights": {
        "content": ((0, 1, 2, 3),),
        "visuals": (("weight_oof_comparison", "weight_simplex_grid"),),
    },
    "positioning": {
        "content": ((0, 1, 2, 3),),
        "visuals": (("trust_boundary",),),
    },
    "checklist": {
        "content": ((0, 1, 2),),
        "visuals": (("trust_checklist",),),
    },
    "limitations": {
        "content": ((0, 1, 2, 3, 4),),
        "visuals": (("coverage_curve",),),
    },
    "conclusion": {
        "content": ((0, 1, 2),),
        "visuals": (("trust_boundary",),),
    },
    "references": {
        "content": "all",
        "visuals": (("provenance_manifest",),),
    },
    "backup_thresholds": {
        "content": ((0, 1, 2, 3, 4),),
        "visuals": (("calibration_per_participant",),),
    },
    "backup_glossary": {
        "content": ((0, 1, 2, 3, 4),),
        "visuals": (("coverage_curve",),),
    },
}


def _layout_page_count(layout: Mapping[str, Any]) -> int:
    content = layout["content"]
    return 1 if content == "all" else len(content)


def _layout_visual_ids(section_name: str) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            visual_id
            for slide_visuals in CANONICAL_DECK_LAYOUT[section_name]["visuals"]
            for visual_id in slide_visuals
        )
    )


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
class CalibrationInterval:
    """One participant's jackknife+ interval at a fixed coverage target."""

    participant_id: str
    n_clips: int
    estimated_cadence_steps_min: float
    reference_cadence_steps_min: float
    abs_error_steps_min: float
    half_width_steps_min: float
    width_steps_min: float
    low_steps_min: float
    high_steps_min: float
    covered: bool
    estimable: bool
    source: SourceRef


@dataclass(frozen=True)
class CalibrationTarget:
    """Coverage and width for one target level of the primary calibration."""

    coverage_target: float
    alpha: float
    n_participants: int
    hits: int
    coverage: float
    coverage_ci_low: float
    coverage_ci_high: float
    mean_width_steps_min: float
    median_width_steps_min: float
    min_width_steps_min: float
    max_width_steps_min: float
    width_ci_low: float
    width_ci_high: float
    width_bootstrap_n_valid: int
    width_bootstrap_degenerate: bool
    decision: CalibrationDecision
    deployment: DeploymentInterval
    intervals: tuple[CalibrationInterval, ...]
    source: SourceRef

    def __post_init__(self) -> None:
        if len(self.intervals) != self.n_participants:
            raise StageError(
                "report",
                f"calibration target {self.coverage_target:g} has "
                f"{len(self.intervals)} intervals but reports n={self.n_participants}",
            )
        hits = sum(1 for interval in self.intervals if interval.covered)
        if hits != self.hits:
            raise StageError(
                "report",
                f"calibration target {self.coverage_target:g} reports {self.hits} hits "
                f"but its intervals contain {hits}",
            )
        if not all(interval.estimable for interval in self.intervals):
            raise StageError(
                "report",
                f"calibration target {self.coverage_target:g} has a not-estimable interval",
            )
        if self.decision.status not in CALIBRATION_STATUSES:
            raise StageError(
                "report",
                f"calibration target {self.coverage_target:g} has unknown decision "
                f"{self.decision.status!r}",
            )
        if self.decision.status == "not_estimable":
            raise StageError(
                "report",
                f"calibration target {self.coverage_target:g} is not estimable",
            )
        if not math.isclose(
            self.decision.coverage_target, self.coverage_target, rel_tol=0.0, abs_tol=1e-12
        ):
            raise StageError("report", "calibration decision coverage target does not match")
        if self.decision.hits != self.hits or self.decision.n != self.n_participants:
            raise StageError("report", "calibration decision counts do not match the target")
        if self.decision.coverage is None or not math.isclose(
            self.decision.coverage, self.coverage, rel_tol=0.0, abs_tol=1e-12
        ):
            raise StageError("report", "calibration decision coverage does not match the target")
        if self.decision.mean_width_steps_min is None or not math.isclose(
            self.decision.mean_width_steps_min,
            self.mean_width_steps_min,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise StageError("report", "calibration decision width does not match the target")
        expected_hits = CALIBRATION_TARGET_LEVELS.get(round(self.coverage_target, 3))
        if expected_hits is None or self.decision.min_hits != expected_hits:
            raise StageError(
                "report",
                f"calibration target {self.coverage_target:g} has an unexpected hit threshold",
            )
        expected_width = CALIBRATION_WIDTH_LIMITS[round(self.coverage_target, 3)]
        if not math.isclose(
            self.decision.max_mean_width_steps_min,
            expected_width,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise StageError(
                "report",
                f"calibration target {self.coverage_target:g} has an unexpected width threshold",
            )
        if not math.isclose(
            self.deployment.coverage_target, self.coverage_target, rel_tol=0.0, abs_tol=1e-12
        ):
            raise StageError("report", "calibration deployment coverage target does not match")
        if self.deployment.n_calibration != self.n_participants:
            raise StageError(
                "report",
                "calibration deployment must use every participant in the target",
            )


@dataclass(frozen=True)
class CalibrationSplit:
    label: str
    n_clips: int
    n_participants: int
    targets: tuple[CalibrationTarget, ...]
    source: SourceRef

    def __post_init__(self) -> None:
        if self.label not in {"primary", "sensitivity"}:
            raise StageError("report", f"unknown calibration split label {self.label!r}")
        if self.n_clips < 1 or self.n_participants < 1:
            raise StageError(
                "report", f"calibration split {self.label} has no clips or participants"
            )
        if len(self.targets) != 2:
            raise StageError("report", f"calibration split {self.label} needs two targets")
        levels = tuple(round(target.coverage_target, 3) for target in self.targets)
        if levels != (0.8, 0.9):
            raise StageError(
                "report",
                f"calibration split {self.label} must target 80% and 90%, got {levels}",
            )
        for target in self.targets:
            if target.n_participants != self.n_participants:
                raise StageError(
                    "report",
                    f"calibration split {self.label} target participant count does not match",
                )

    def target(self, coverage_target: float) -> CalibrationTarget:
        for item in self.targets:
            if math.isclose(item.coverage_target, coverage_target, abs_tol=1e-9):
                return item
        raise StageError(
            "report",
            f"calibration split {self.label} has no target {coverage_target:g}",
        )


@dataclass(frozen=True)
class RiskGroupTarget:
    coverage_target: float
    alpha: float
    n_calibration: int
    quantile_rank: int | None
    estimable: bool
    hits: int | None
    coverage: float | None
    coverage_ci_low: float | None
    coverage_ci_high: float | None
    mean_width_steps_min: float | None
    median_width_steps_min: float | None
    min_width_steps_min: float | None
    max_width_steps_min: float | None
    not_estimable_reason: str | None
    source: SourceRef


@dataclass(frozen=True)
class RiskGroup:
    label: str
    n_participants: int
    participants: tuple[str, ...]
    size_sufficient: bool
    targets: tuple[RiskGroupTarget, ...]
    source: SourceRef


@dataclass(frozen=True)
class RiskConditionalSummary:
    role: str
    model: str
    score_clip_set: str
    n_score_clips: int
    n_participants: int
    median_risk_score_steps_min: float
    boundary_tie: bool
    tied_participants: tuple[str, ...]
    size_gate_passed: bool
    low: RiskGroup
    high: RiskGroup
    caveat: str
    source: SourceRef


@dataclass(frozen=True)
class CalibrationSummary:
    primary: CalibrationSplit
    sensitivity: CalibrationSplit
    risk_conditional: RiskConditionalSummary | None
    risk_conditional_error: str | None
    source: SourceRef

    def __post_init__(self) -> None:
        if self.primary.label != "primary" or self.sensitivity.label != "sensitivity":
            raise StageError(
                "report", "calibration splits must be labelled primary and sensitivity"
            )
        if self.primary.n_clips != _DEFAULT_CALIBRATION.expected_primary_clips:
            raise StageError(
                "report",
                "primary calibration must use the "
                f"{_DEFAULT_CALIBRATION.expected_primary_clips} complete triples",
            )
        if self.sensitivity.n_clips != _DEFAULT_CALIBRATION.expected_sensitivity_clips:
            raise StageError(
                "report",
                "sensitivity calibration must use the "
                f"{_DEFAULT_CALIBRATION.expected_sensitivity_clips} Detectron clips",
            )
        expected_participants = _DEFAULT_CALIBRATION.expected_participants
        if (
            self.primary.n_participants != expected_participants
            or self.sensitivity.n_participants != expected_participants
        ):
            raise StageError(
                "report",
                f"calibration splits must use all {expected_participants} participants",
            )


@dataclass(frozen=True)
class ModelWeights:
    alphapose: float
    detectron: float
    openpose: float


@dataclass(frozen=True)
class WeightFold:
    held_out_participant: str
    alphapose: float
    detectron: float
    openpose: float
    train_mean_abs_error_steps_min: float
    test_abs_error_steps_min: float
    source: SourceRef


@dataclass(frozen=True)
class WeightMethodSummary:
    method: str
    n_folds: int
    mean_abs_error_steps_min: float
    median_abs_error_steps_min: float
    worst_abs_error_steps_min: float
    fold_weights_mean: ModelWeights
    detectron_dominant_folds: int
    folds: tuple[WeightFold, ...]
    source: SourceRef

    def __post_init__(self) -> None:
        if len(self.folds) != self.n_folds:
            raise StageError(
                "report",
                f"weight method {self.method} has {len(self.folds)} folds but reports "
                f"n={self.n_folds}",
            )


@dataclass(frozen=True)
class WeightSurfacePoint:
    """One point on the full-sample three-model weight simplex."""

    alphapose: float
    detectron: float
    openpose: float
    mean_abs_error_steps_min: float
    source: SourceRef

    def __post_init__(self) -> None:
        weights = (self.alphapose, self.detectron, self.openpose)
        if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
            raise StageError("report", "weight surface point has invalid weights")
        if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise StageError("report", "weight surface point weights do not sum to 100%")
        if not math.isfinite(self.mean_abs_error_steps_min) or self.mean_abs_error_steps_min < 0.0:
            raise StageError("report", "weight surface point has an invalid error")


@dataclass(frozen=True)
class WeightOofPoint:
    """Per-participant out-of-sample absolute error for the compared methods."""

    participant_id: str
    detectron_abs_error_steps_min: float
    grid_abs_error_steps_min: float
    genetic_abs_error_steps_min: float
    source: SourceRef

    def __post_init__(self) -> None:
        if not self.participant_id:
            raise StageError("report", "weight OOF point has no participant id")
        for value in (
            self.detectron_abs_error_steps_min,
            self.grid_abs_error_steps_min,
            self.genetic_abs_error_steps_min,
        ):
            if not math.isfinite(value) or value < 0.0:
                raise StageError("report", "weight OOF point has an invalid error")


@dataclass(frozen=True)
class WeightComparison:
    mean_difference_steps_min: float
    ci_low_steps_min: float
    ci_high_steps_min: float
    n_participants: int
    threshold_steps_min: float | None
    decision: str
    observed_direction: str | None
    source: SourceRef


@dataclass(frozen=True)
class WeightedCalibrationInterval:
    participant_id: str
    n_clips: int
    estimated_cadence_steps_min: float
    reference_cadence_steps_min: float
    abs_error_steps_min: float
    width_steps_min: float
    low_steps_min: float
    high_steps_min: float
    covered: bool
    source: SourceRef


@dataclass(frozen=True)
class WeightedCalibrationTarget:
    coverage_target: float
    n_participants: int
    hits: int
    coverage: float
    coverage_ci_low: float
    coverage_ci_high: float
    mean_width_steps_min: float
    median_width_steps_min: float
    min_width_steps_min: float
    max_width_steps_min: float
    width_ci_low: float
    width_ci_high: float
    width_bootstrap_degenerate: bool
    width_bootstrap_note: str | None
    intervals: tuple[WeightedCalibrationInterval, ...]
    source: SourceRef


@dataclass(frozen=True)
class WeightCalibration:
    selected_method: str
    algorithm_claim: str
    budget_confounded: bool
    note: str
    selected: tuple[WeightedCalibrationTarget, ...]
    by_method: Mapping[str, tuple[WeightedCalibrationTarget, ...]]
    source: SourceRef

    def target(self, coverage_target: float) -> WeightedCalibrationTarget:
        for item in self.selected:
            if math.isclose(item.coverage_target, coverage_target, abs_tol=1e-9):
                return item
        raise StageError(
            "report",
            f"weighted calibration has no selected target {coverage_target:g}",
        )


@dataclass(frozen=True)
class WeightSummary:
    selected_method: str
    selection_note: str
    grid: WeightMethodSummary
    genetic: WeightMethodSummary
    budget_aligned: WeightMethodSummary
    grid_vs_genetic: WeightComparison
    grid_vs_budget_aligned: WeightComparison
    weighted_vs_detectron: WeightComparison
    calibration: WeightCalibration
    full_sample_weights: ModelWeights
    surface: tuple[WeightSurfacePoint, ...]
    oof: tuple[WeightOofPoint, ...]
    grid_step_percent: int
    reproduction_match: bool
    claim_role: str
    source: SourceRef

    def __post_init__(self) -> None:
        if self.claim_role != "exploratory_secondary":
            raise StageError(
                "report", "weight summary must stay exploratory_secondary, never a primary claim"
            )
        if self.calibration.selected_method != self.selected_method:
            raise StageError(
                "report", "weight calibration method does not match the selected comparison method"
            )
        weights = (
            self.full_sample_weights.alphapose,
            self.full_sample_weights.detectron,
            self.full_sample_weights.openpose,
        )
        if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
            raise StageError("report", "full-sample weights are invalid")
        if not math.isclose(sum(weights), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise StageError("report", "full-sample weights do not sum to 100%")
        if not self.surface:
            raise StageError("report", "weight summary has no full-sample surface")
        if not self.oof:
            raise StageError("report", "weight summary has no per-participant OOF errors")
        if len({point.participant_id for point in self.oof}) != len(self.oof):
            raise StageError("report", "weight OOF points repeat a participant")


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
    """Typed deck payload.

    ``limitations`` is retained as a machine-readable audit trail; the rendered
    limitation copy lives in the final_results and conclusion sections.
    """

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
    calibration: CalibrationSummary
    weights: WeightSummary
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
    title: str = DECK_TITLE,
    subtitle: str = DECK_SUBTITLE,
    thesis: str = DECK_THESIS,
    allow_dirty_artifacts: bool = False,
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
    if git_dirty and not allow_dirty_artifacts:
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
    calibration = artifacts["calibration"]
    weights = artifacts["weights"]

    _validate_internal(internal, require_clean=not allow_dirty_artifacts)
    _validate_reliability(reliability, require_clean=not allow_dirty_artifacts)
    _validate_fusion(fusion, require_clean=not allow_dirty_artifacts)
    _validate_stress(stress, require_clean=not allow_dirty_artifacts)
    _validate_transport(transport, require_clean=not allow_dirty_artifacts)
    _validate_calibration(calibration, require_clean=not allow_dirty_artifacts)
    _validate_weights(weights, require_clean=not allow_dirty_artifacts)
    _validate_sources(
        artifacts,
        panels,
        reliability=reliability,
        internal=internal,
        fusion=fusion,
        stress=stress,
        transport=transport,
        calibration=calibration,
        weights=weights,
    )
    if panels["agreement"].enabled:
        _validate_agreement(artifacts["agreement"], require_clean=not allow_dirty_artifacts)
    if panels["windows"].enabled:
        _validate_window(artifacts["window_sweep"], require_clean=not allow_dirty_artifacts)
    if panels["camera_stratified"].enabled:
        _validate_camera_stratified(
            artifacts["camera_stratified"], require_clean=not allow_dirty_artifacts
        )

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
    calibration_summary = _guard("calibration summary", _calibration_summary, calibration, numbers)
    weight_summary = _guard("weight summary", _weights_summary, weights, numbers)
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
        calibration_summary,
        weight_summary,
        agreement_summary,
        representative_clip,
        transport_summary,
        window_summary,
        panels,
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
        calibration=calibration_summary,
        weights=weight_summary,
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
    _validate_source_refs(report, artifacts)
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
    starts: dict[str, int] = {}
    for name in SECTION_ORDER:
        if name not in section_page_counts:
            raise StageError("report", f"toc is missing section {name}")
        count = section_page_counts[name]
        if not isinstance(count, int) or isinstance(count, bool):
            raise StageError("report", f"section {name} page count is not an integer")
        if count < 1:
            raise StageError("report", f"section {name} has no slides")
        starts[name] = page
        page += count
    return tuple(
        TocEntry(section=section, title=title, start_page=starts[section])
        for section, title in TOC_GROUPS
    )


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
    try:
        report = _decode_dataclass(ReportData, body)
    except (TypeError, ValueError) as exc:
        raise StageError("report", f"cannot decode report payload: {exc}") from exc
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


def _validate_common(artifact: Artifact, *, require_clean: bool = True) -> None:
    if artifact.payload.get("artifact_role") != "canonical":
        raise StageError("report", f"{artifact.name} artefact is not canonical")
    if require_clean and artifact.payload.get("git_dirty") is not False:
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


def _validate_internal(artifact: Artifact, *, require_clean: bool = True) -> None:
    _validate_common(artifact, require_clean=require_clean)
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


def _validate_reliability(artifact: Artifact, *, require_clean: bool = True) -> None:
    _validate_common(artifact, require_clean=require_clean)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design_complete",)):
        raise StageError("report", "reliability artefact is not design-complete")
    if not isinstance(artifact.payload.get("overall_spearman"), (int, float)):
        raise StageError("report", "reliability artefact has no overall Spearman rho")
    if not isinstance(artifact.payload.get("within_subject_spearman"), (int, float)):
        raise StageError("report", "reliability artefact has no within-subject Spearman rho")


def _validate_fusion(artifact: Artifact, *, require_clean: bool = True) -> None:
    _validate_common(artifact, require_clean=require_clean)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "fusion artefact is not design-complete")


def _validate_stress(artifact: Artifact, *, require_clean: bool = True) -> None:
    _validate_common(artifact, require_clean=require_clean)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "stress artefact is not design-complete")
    if artifact.payload.get("clean_parity", {}).get("match") is not True:
        raise StageError("report", "stress artefact clean parity did not match")


def _validate_transport(artifact: Artifact, *, require_clean: bool = True) -> None:
    _validate_common(artifact, require_clean=require_clean)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "transport artefact is not design-complete")
    for key in ("t1", "t2", "t3"):
        if not isinstance(artifact.payload.get(key), Mapping):
            raise StageError("report", f"transport artefact has no {key} block")


def _validate_calibration(artifact: Artifact, *, require_clean: bool = True) -> None:
    _validate_common(artifact, require_clean=require_clean)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "calibration artefact is not design-complete")
    design = artifact.payload.get("design")
    if not isinstance(design, Mapping):
        raise StageError("report", "calibration artefact has no design block")
    expected = {
        "observed_primary_clips": _DEFAULT_CALIBRATION.expected_primary_clips,
        "observed_sensitivity_clips": _DEFAULT_CALIBRATION.expected_sensitivity_clips,
        "observed_participants": _DEFAULT_CALIBRATION.expected_participants,
    }
    for key, value in expected.items():
        if design.get(key) != value:
            raise StageError(
                "report",
                f"calibration artefact {key}={design.get(key)!r}; expected {value}",
            )
    parity = artifact.payload.get("parity")
    if not isinstance(parity, Mapping) or parity.get("match") is not True:
        raise StageError("report", "calibration artefact parity did not match")
    participants = int(design["observed_participants"])
    for label, expected_clips in (("primary", 88), ("sensitivity", 97)):
        split = artifact.payload.get(label)
        if not isinstance(split, Mapping):
            raise StageError("report", f"calibration artefact has no {label} split")
        if split.get("n_clips") != expected_clips:
            raise StageError(
                "report",
                f"calibration {label} split has {split.get('n_clips')} clips; "
                f"expected {expected_clips}",
            )
        if split.get("n_participants") != participants:
            raise StageError(
                "report",
                f"calibration {label} split has {split.get('n_participants')} participants; "
                f"expected {participants}",
            )
        targets = split.get("targets")
        if not isinstance(targets, list) or len(targets) != 2:
            raise StageError("report", f"calibration {label} split needs two targets")
        levels = set()
        for target in targets:
            if not isinstance(target, Mapping):
                raise StageError("report", f"calibration {label} target is not an object")
            coverage_target = target.get("coverage_target")
            if not isinstance(coverage_target, (int, float)):
                raise StageError("report", f"calibration {label} target has no coverage target")
            coverage_target = float(coverage_target)
            levels.add(round(coverage_target, 3))
            intervals = target.get("intervals")
            if not isinstance(intervals, list) or target.get("n_participants") != len(intervals):
                raise StageError(
                    "report",
                    f"calibration {label} target interval count does not match participants",
                )
            if target.get("n_participants") != participants:
                raise StageError(
                    "report",
                    f"calibration {label} target participant count does not match the split",
                )
            decision = target.get("decision")
            if not isinstance(decision, Mapping):
                raise StageError("report", f"calibration {label} target has no decision block")
            status = decision.get("status")
            if status not in CALIBRATION_STATUSES:
                raise StageError(
                    "report",
                    f"calibration {label} target has unknown decision status {status!r}",
                )
            if status == "not_estimable":
                # Hard contract: the deck renders only estimable primary and
                # sensitivity panels, so a partial calibration artefact fails
                # closed here rather than rendering a placeholder result.
                raise StageError(
                    "report", f"calibration {label} target must be estimable at 80% and 90%"
                )
            if decision.get("coverage_target") != coverage_target:
                raise StageError(
                    "report",
                    f"calibration {label} decision coverage target does not match",
                )
            if decision.get("hits") != target.get("hits"):
                raise StageError("report", f"calibration {label} decision hits do not match")
            if decision.get("n") != participants:
                raise StageError("report", f"calibration {label} decision n does not match")
            coverage = target.get("coverage")
            decision_coverage = decision.get("coverage")
            if (
                not isinstance(coverage, (int, float))
                or not isinstance(decision_coverage, (int, float))
                or not math.isclose(
                    float(decision_coverage),
                    float(coverage),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            ):
                raise StageError("report", f"calibration {label} decision coverage does not match")
            width = target.get("mean_width_steps_min")
            decision_width = decision.get("mean_width_steps_min")
            if (
                not isinstance(width, (int, float))
                or not isinstance(decision_width, (int, float))
                or not math.isclose(
                    float(decision_width),
                    float(width),
                    rel_tol=0.0,
                    abs_tol=1e-12,
                )
            ):
                raise StageError("report", f"calibration {label} decision width does not match")
            expected_hits = CALIBRATION_TARGET_LEVELS.get(round(coverage_target, 3))
            if expected_hits is None or decision.get("min_hits") != expected_hits:
                raise StageError(
                    "report", f"calibration {label} target has an unexpected hit threshold"
                )
            expected_width = CALIBRATION_WIDTH_LIMITS[round(coverage_target, 3)]
            if not math.isclose(
                float(decision.get("max_mean_width_steps_min", -1.0)),
                expected_width,
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise StageError(
                    "report", f"calibration {label} target has an unexpected width threshold"
                )
            deployment = target.get("deployment")
            if not isinstance(deployment, Mapping):
                raise StageError("report", f"calibration {label} target has no deployment block")
            if deployment.get("coverage_target") != coverage_target:
                raise StageError(
                    "report", f"calibration {label} deployment coverage target does not match"
                )
            if deployment.get("n_calibration") != participants:
                raise StageError(
                    "report", f"calibration {label} deployment calibration size does not match"
                )
            if deployment.get("estimable") is not True:
                raise StageError(
                    "report", f"calibration {label} deployment interval is not estimable"
                )
            quantile_rank = deployment.get("quantile_rank")
            if not isinstance(quantile_rank, int) or not 1 <= quantile_rank <= participants:
                raise StageError(
                    "report", f"calibration {label} deployment quantile rank is invalid"
                )
            half_width = deployment.get("half_width_steps_min")
            width = deployment.get("width_steps_min")
            if not isinstance(half_width, (int, float)) or not isinstance(width, (int, float)):
                raise StageError("report", f"calibration {label} deployment width is missing")
            if not math.isclose(float(width), 2.0 * float(half_width), rel_tol=0.0, abs_tol=1e-12):
                raise StageError("report", f"calibration {label} deployment width is inconsistent")
        if levels != {0.8, 0.9}:
            raise StageError(
                "report", f"calibration {label} targets must be 80% and 90%, got {sorted(levels)}"
            )
    risk = artifact.payload.get("risk_conditional")
    risk_error = artifact.payload.get("risk_conditional_error")
    if risk is None and not risk_error:
        raise StageError(
            "report",
            "calibration artefact has neither a risk-conditional panel nor an error reason",
        )
    if risk is not None:
        if not isinstance(risk, Mapping):
            raise StageError("report", "risk-conditional panel is not an object")
        if risk.get("role") != "secondary_descriptive":
            raise StageError("report", "risk-conditional panel is not secondary descriptive")
        if risk.get("n_score_clips") != _DEFAULT_CALIBRATION.expected_sensitivity_clips:
            raise StageError("report", "risk-conditional panel must use all 97 score clips")
        if risk.get("score_clip_set") is None:
            raise StageError("report", "risk-conditional panel has no score_clip_set note")
        for label in ("low", "high"):
            group = risk.get(label)
            if not isinstance(group, Mapping):
                raise StageError("report", f"risk-conditional panel has no {label} group")
            participants = group.get("participants")
            if not isinstance(participants, list) or group.get("n_participants") != len(
                participants
            ):
                raise StageError(
                    "report", f"risk-conditional {label} participant count does not match"
                )
            targets = group.get("targets")
            if not isinstance(targets, list) or len(targets) != 2:
                raise StageError("report", f"risk-conditional {label} group needs two targets")
            for target in targets:
                if not isinstance(target, Mapping):
                    raise StageError("report", f"risk-conditional {label} target is not an object")
                summary = target.get("summary")
                if not isinstance(summary, Mapping):
                    raise StageError("report", f"risk-conditional {label} target has no summary")
                estimable = summary.get("estimable")
                if not isinstance(estimable, bool):
                    raise StageError(
                        "report", f"risk-conditional {label} target has no estimable flag"
                    )
                if estimable and any(
                    summary.get(key) is None for key in ("hits", "coverage", "mean_width_steps_min")
                ):
                    raise StageError(
                        "report",
                        f"risk-conditional {label} target is estimable but misses values",
                    )
                if not estimable and target.get("not_estimable_reason") is None:
                    raise StageError(
                        "report",
                        f"risk-conditional {label} target has no not-estimable reason",
                    )


def _weight_target_signature(target: Any, context: str) -> tuple[Any, ...]:
    if not isinstance(target, Mapping):
        raise StageError("report", f"{context} is not an object")
    try:
        return (
            round(float(target["coverage_target"]), 6),
            int(target["n_participants"]),
            int(target["hits"]),
            round(float(target["coverage"]), 9),
            round(float(target["mean_width_steps_min"]), 9),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise StageError("report", f"{context} has a malformed summary") from exc


def _validate_weight_target(target: Any, context: str) -> None:
    if not isinstance(target, Mapping):
        raise StageError("report", f"{context} is not an object")
    for key in (
        "coverage_target",
        "n_participants",
        "hits",
        "coverage",
        "mean_width_steps_min",
        "median_width_steps_min",
        "min_width_steps_min",
        "max_width_steps_min",
        "width_bootstrap_degenerate",
    ):
        if key not in target:
            raise StageError("report", f"{context} has no {key}")
    for interval_key in ("coverage_interval", "width_bootstrap_interval"):
        interval = target.get(interval_key)
        if not isinstance(interval, Mapping) or not all(
            isinstance(interval.get(key), (int, float)) for key in ("ci_low", "ci_high")
        ):
            raise StageError("report", f"{context} has no {interval_key}")
    intervals = target.get("intervals")
    if not isinstance(intervals, list) or not intervals:
        raise StageError("report", f"{context} has no participant intervals")
    for row in intervals:
        if not isinstance(row, Mapping) or not all(
            key in row
            for key in (
                "participant_id",
                "n_clips",
                "estimated_cadence_steps_min",
                "reference_cadence_steps_min",
                "abs_error_steps_min",
                "low_steps_min",
                "high_steps_min",
                "width_steps_min",
                "covered",
            )
        ):
            raise StageError("report", f"{context} has a malformed participant interval")


def _validate_weight_surface(grid: Mapping[str, Any]) -> None:
    selection = grid.get("full_sample_selection")
    if not isinstance(selection, Mapping) or not isinstance(selection.get("weights"), Mapping):
        raise StageError("report", "grid search has no full-sample selection")
    if not isinstance(selection.get("note"), str) or not selection["note"].strip():
        raise StageError("report", "grid search full-sample selection has no note")
    surface = grid.get("full_sample_surface")
    if not isinstance(surface, list) or not surface:
        raise StageError("report", "grid search has no full-sample surface")
    step = _DEFAULT_WEIGHTS.grid_step_percent
    if step <= 0 or 100 % step:
        raise StageError("report", "grid search step is not a divisor of 100")
    declared_step = grid.get("step_percent")
    if declared_step != step:
        raise StageError(
            "report",
            f"grid search step_percent={declared_step!r}; expected {step}",
        )
    grid_steps = 100 // step
    expected_points = (grid_steps + 1) * (grid_steps + 2) // 2
    if grid.get("n_candidates") != expected_points:
        raise StageError(
            "report",
            f"grid search n_candidates={grid.get('n_candidates')!r}; expected {expected_points}",
        )
    if len(surface) != expected_points:
        raise StageError(
            "report",
            f"grid surface has {len(surface)} points; expected {expected_points}",
        )
    seen: set[tuple[float, float, float]] = set()
    for index, point in enumerate(surface):
        if not isinstance(point, Mapping) or not isinstance(point.get("weights"), Mapping):
            raise StageError("report", f"grid surface point {index} is malformed")
        weights = point["weights"]
        try:
            triple = tuple(float(weights[name]) for name in ("Alphapose", "Detectron", "OpenPose"))
            error = float(point["mean_abs_error_steps_min"])
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError("report", f"grid surface point {index} is malformed") from exc
        if any(
            isinstance(weights[name], bool) for name in ("Alphapose", "Detectron", "OpenPose")
        ) or isinstance(point["mean_abs_error_steps_min"], bool):
            raise StageError("report", f"grid surface point {index} is malformed")
        if any(not math.isfinite(value) or value < 0.0 for value in triple):
            raise StageError("report", f"grid surface point {index} has invalid weights")
        if not math.isclose(sum(triple), 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise StageError("report", f"grid surface point {index} weights do not sum to 100%")
        for value in triple:
            lattice_steps = value * grid_steps
            if not math.isclose(lattice_steps, round(lattice_steps), rel_tol=0.0, abs_tol=1e-6):
                raise StageError(
                    "report",
                    f"grid surface point {index} is off the {step}% lattice",
                )
        if not math.isfinite(error) or error < 0.0:
            raise StageError("report", f"grid surface point {index} has an invalid error")
        signature = tuple(round(value, 9) for value in triple)
        if signature in seen:
            raise StageError("report", f"grid surface point {index} duplicates a weight triple")
        seen.add(signature)
    selected = selection["weights"]
    try:
        selected_triple = tuple(
            float(selected[name]) for name in ("Alphapose", "Detectron", "OpenPose")
        )
        selected_error = float(selection["train_mean_abs_error_steps_min"])
    except (KeyError, TypeError, ValueError) as exc:
        raise StageError("report", "grid full-sample selection is malformed") from exc
    if any(
        isinstance(selected[name], bool) for name in ("Alphapose", "Detectron", "OpenPose")
    ) or isinstance(selection["train_mean_abs_error_steps_min"], bool):
        raise StageError("report", "grid full-sample selection is malformed")
    signature = tuple(round(value, 9) for value in selected_triple)
    matching = [
        float(point["mean_abs_error_steps_min"])
        for point in surface
        if tuple(
            round(float(point["weights"][name]), 9)
            for name in ("Alphapose", "Detectron", "OpenPose")
        )
        == signature
    ]
    if len(matching) != 1 or not math.isclose(
        matching[0], selected_error, rel_tol=0.0, abs_tol=1e-9
    ):
        raise StageError("report", "grid full-sample selection does not match its surface point")


def _validate_weight_oof(comparison: Mapping[str, Any]) -> None:
    block = comparison.get("per_participant_oof_abs_errors_steps_min")
    if not isinstance(block, Mapping):
        raise StageError("report", "weight comparison has no per-participant OOF errors")
    expected = _DEFAULT_WEIGHTS.expected_participants
    key_sets: dict[str, set[str]] = {}
    for model in ("Detectron", "grid", "ga"):
        rows = block.get(model)
        if not isinstance(rows, Mapping) or len(rows) != expected:
            raise StageError(
                "report",
                f"weight comparison {model} OOF errors must cover {expected} participants",
            )
        key_sets[model] = {str(participant_id) for participant_id in rows}
        for participant_id, value in rows.items():
            if (
                not str(participant_id).strip()
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                raise StageError("report", f"weight comparison {model} OOF row is malformed")
            if not math.isfinite(float(value)) or float(value) < 0.0:
                raise StageError("report", f"weight comparison {model} OOF row is invalid")
    reference = key_sets["Detectron"]
    for model, keys in key_sets.items():
        if keys != reference:
            mismatch = ", ".join(sorted(keys.symmetric_difference(reference)))
            raise StageError(
                "report",
                f"weight comparison {model} OOF participants disagree: {mismatch}",
            )
    selected = str(comparison["selected_method"])
    selected_block = comparison.get("selected")
    selected_errors = (
        selected_block.get("errors_by_participant") if isinstance(selected_block, Mapping) else None
    )
    if not isinstance(selected_errors, Mapping) or set(selected_errors) != set(block[selected]):
        raise StageError("report", "weight comparison selected errors do not match the OOF map")
    for participant_id, value in selected_errors.items():
        if (isinstance(value, bool) or not isinstance(value, (int, float))) or not math.isclose(
            float(value), float(block[selected][participant_id]), rel_tol=0.0, abs_tol=1e-9
        ):
            raise StageError(
                "report", "weight comparison selected errors disagree with the OOF map"
            )


def _validate_weights(artifact: Artifact, *, require_clean: bool = True) -> None:
    _validate_common(artifact, require_clean=require_clean)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "weight artefact is not design-complete")
    if artifact.payload.get("claim_role") != "exploratory_secondary":
        raise StageError(
            "report",
            "weight artefact claim_role must be exploratory_secondary, never a primary claim",
        )
    if artifact.payload.get("citable") is not True:
        raise StageError("report", "weight artefact is not marked citable")
    design = artifact.payload.get("design")
    if not isinstance(design, Mapping):
        raise StageError("report", "weight artefact has no design block")
    if design.get("protocol_complete") is not True:
        raise StageError("report", "weight artefact did not use the frozen search protocol")
    if design.get("problems") != []:
        raise StageError(
            "report", f"weight artefact design has problems: {design.get('problems')!r}"
        )
    expected = {
        "observed_participants": _DEFAULT_WEIGHTS.expected_participants,
        "observed_clips": _DEFAULT_WEIGHTS.expected_clips,
        "observed_unique_clips": _DEFAULT_WEIGHTS.expected_unique_clips,
    }
    for key, value in expected.items():
        if design.get(key) != value:
            raise StageError(
                "report",
                f"weight artefact {key}={design.get(key)!r}; expected {value}",
            )
    parity = artifact.payload.get("parity")
    if not isinstance(parity, Mapping) or parity.get("match") is not True:
        raise StageError("report", "weight artefact parity did not match")
    reproduction = artifact.payload.get("reproduction")
    if not isinstance(reproduction, Mapping) or reproduction.get("match") is not True:
        raise StageError("report", "weight artefact fold recomputation did not match")
    for method in ("grid", "genetic", "budget_aligned"):
        block = artifact.payload.get(method)
        if not isinstance(block, Mapping):
            raise StageError("report", f"weight artefact has no {method} block")
        folds = block.get("folds")
        if (
            block.get("n_folds") != _DEFAULT_WEIGHTS.expected_participants
            or not isinstance(folds, list)
            or len(folds) != _DEFAULT_WEIGHTS.expected_participants
        ):
            raise StageError("report", f"weight method {method} must have 11 folds")
        for fold in folds:
            if not isinstance(fold, Mapping) or not isinstance(fold.get("weights"), Mapping):
                raise StageError("report", f"weight method {method} has a malformed fold")
            weights = fold["weights"]
            try:
                total = sum(float(weights[name]) for name in ("Alphapose", "Detectron", "OpenPose"))
            except (KeyError, TypeError, ValueError) as exc:
                raise StageError(
                    "report", f"weight method {method} fold has invalid weights"
                ) from exc
            if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
                raise StageError(
                    "report", f"weight method {method} fold weights do not sum to 100%"
                )
        out_of_sample = block.get("out_of_sample")
        if not isinstance(out_of_sample, Mapping):
            raise StageError("report", f"weight method {method} has no out-of-sample block")
        for key in (
            "mean_abs_error_steps_min",
            "median_abs_error_steps_min",
            "worst_abs_error_steps_min",
        ):
            if not isinstance(out_of_sample.get(key), (int, float)):
                raise StageError("report", f"weight method {method} has no {key}")
        if method == "grid":
            _validate_weight_surface(block)
    comparison = artifact.payload.get("comparison")
    if not isinstance(comparison, Mapping):
        raise StageError("report", "weight artefact has no comparison block")
    selected = comparison.get("selected_method")
    if selected not in {"grid", "ga"}:
        raise StageError("report", "weight artefact selected_method must be 'grid' or 'ga'")
    selection_note = comparison.get("selection_note")
    if not isinstance(selection_note, str) or not selection_note.strip():
        raise StageError("report", "weight artefact has no selection note")
    comparison_selected = comparison.get("selected")
    if (
        not isinstance(comparison_selected, Mapping)
        or comparison_selected.get("method") != selected
    ):
        raise StageError(
            "report", "weight comparison selected block does not match selected_method"
        )
    for key in ("grid_vs_genetic", "grid_vs_budget_aligned", "weighted_vs_detectron"):
        block = comparison.get(key)
        if not isinstance(block, Mapping):
            raise StageError("report", f"weight comparison {key} is missing")
        if block.get("decision") not in {
            "exploratory_advantage",
            "budget_confounded",
            "no_clear_difference",
            "exploratory_signal",
            "negative_signal",
            "no_evidence",
        }:
            raise StageError("report", f"weight comparison {key} has an unknown decision")
        for field_name in ("mean_difference_steps_min", "ci_low_steps_min", "ci_high_steps_min"):
            if not isinstance(block.get(field_name), (int, float)):
                raise StageError("report", f"weight comparison {key} has no {field_name}")
        threshold = block.get("threshold_steps_min")
        if threshold is not None and (
            not isinstance(threshold, (int, float))
            or not math.isclose(
                float(threshold),
                _DEFAULT_WEIGHTS.advantage_threshold_steps_min,
                abs_tol=1e-9,
            )
        ):
            raise StageError(
                "report",
                f"weight comparison {key} threshold does not match the frozen protocol",
            )
    _validate_weight_oof(comparison)
    calibration = artifact.payload.get("calibration")
    if not isinstance(calibration, Mapping):
        raise StageError("report", "weight artefact has no calibration block")
    if calibration.get("selected_method") != selected:
        raise StageError("report", "weight calibration selected_method must match the comparison")
    algorithm_claim = calibration.get("algorithm_claim")
    if algorithm_claim not in {
        "exploratory_advantage",
        "budget_confounded",
        "no_clear_difference",
    }:
        raise StageError("report", "weight calibration has an unknown algorithm claim")
    if comparison["grid_vs_genetic"].get("algorithm_claim") != algorithm_claim:
        raise StageError(
            "report", "weight comparison and calibration disagree on the algorithm claim"
        )
    if not isinstance(calibration.get("budget_confounded"), bool):
        raise StageError("report", "weight calibration has no budget_confounded flag")
    calibration_note = calibration.get("note")
    if not isinstance(calibration_note, str) or not calibration_note.strip():
        raise StageError("report", "weight calibration has no note")
    selected_block = calibration.get("selected")
    if not isinstance(selected_block, Mapping) or selected_block.get("method") != selected:
        raise StageError(
            "report", "weight calibration selected block does not match selected_method"
        )
    selected_targets = selected_block.get("targets")
    if not isinstance(selected_targets, list) or len(selected_targets) != 2:
        raise StageError("report", "weight calibration needs two selected targets")
    by_method = calibration.get("by_method")
    if not isinstance(by_method, Mapping) or selected not in by_method:
        raise StageError(
            "report", f"weight calibration has no targets for selected method {selected}"
        )
    method_block = by_method[selected]
    method_targets = method_block.get("targets") if isinstance(method_block, Mapping) else None
    if not isinstance(method_targets, list) or len(method_targets) != 2:
        raise StageError("report", f"weight calibration method {selected} needs two targets")
    for target in selected_targets:
        _validate_weight_target(target, "weight calibration selected target")
    for target in method_targets:
        _validate_weight_target(target, f"weight calibration {selected} target")
    selected_signatures = sorted(
        _weight_target_signature(target, "weight calibration selected target")
        for target in selected_targets
    )
    method_signatures = sorted(
        _weight_target_signature(target, f"weight calibration {selected} target")
        for target in method_targets
    )
    if selected_signatures != method_signatures:
        raise StageError(
            "report", "weight calibration selected targets must match the selected method"
        )
    if {signature[0] for signature in selected_signatures} != {0.8, 0.9}:
        raise StageError("report", "weight calibration targets must be 80% and 90%")
    checked = artifact.payload.get("reproduction", {}).get("checked_fold_evaluations")
    if isinstance(checked, bool) or not isinstance(checked, int) or checked <= 0:
        raise StageError("report", "weight artefact reproduction has no checked fold evaluations")


def _validate_agreement(artifact: Artifact, *, require_clean: bool = True) -> None:
    _validate_common(artifact, require_clean=require_clean)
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


def _validate_window(artifact: Artifact, *, require_clean: bool = True) -> None:
    _validate_common(artifact, require_clean=require_clean)
    _validate_manifest(artifact)
    if not _design_complete(artifact, ("design", "complete")):
        raise StageError("report", "window artefact is not design-complete")
    if artifact.payload.get("full_clip_parity", {}).get("match") is not True:
        raise StageError("report", "window artefact full-clip parity did not match")


def _validate_camera_stratified(artifact: Artifact, *, require_clean: bool = True) -> None:
    _validate_common(artifact, require_clean=require_clean)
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
    calibration: Artifact,
    weights: Artifact,
) -> None:
    pairs = [
        (internal, "source_reliability", reliability),
        (internal, "source_fusion", fusion),
        (stress, "source_reliability", reliability),
        (stress, "source_internal", internal),
        (transport, "source_reliability", reliability),
        (transport, "source_fusion", fusion),
        (calibration, "source_reliability", reliability),
        (calibration, "source_fusion", fusion),
        (calibration, "source_internal", internal),
        (weights, "source_reliability", reliability),
        (weights, "source_fusion", fusion),
        (weights, "source_internal", internal),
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
        "個片段",
        _source(internal, "n_clips_all"),
    )
    _record(
        numbers,
        "n_complete_case_clips",
        dataset.n_complete_case_clips,
        "個片段",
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
            ("wins", "勝"),
            ("ties", "平"),
            ("losses", "負"),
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
        "個片段",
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
        "個片段",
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
        "個片段",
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
        "個片段",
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
        "個片段",
        _source(internal, "coverage_curve.eligible_n_clips"),
    )
    for index, point in enumerate(points):
        prefix = f"coverage_point_{index}"
        for field_name, source_name, unit in (
            ("coverage", "coverage", None),
            ("n_clips", "n_clips", "個片段"),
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
        "個條件",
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
        "個條件",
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
        "個條件",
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


def _calibration_summary(
    artifact: Artifact,
    numbers: dict[str, NumberRecord],
) -> CalibrationSummary:
    payload = artifact.payload

    def target_path(label: str, target: Mapping[str, Any]) -> str:
        return f"{label}.targets[coverage_target={float(target['coverage_target']):g}]"

    def build_target(label: str, target: Mapping[str, Any]) -> CalibrationTarget:
        path = target_path(label, target)
        coverage_target = float(target["coverage_target"])
        pct = int(round(coverage_target * 100))
        prefix = f"calibration_{label}_{pct}"
        intervals = tuple(
            CalibrationInterval(
                participant_id=str(row["participant_id"]),
                n_clips=int(row["n_clips"]),
                estimated_cadence_steps_min=float(row["estimated_cadence_steps_min"]),
                reference_cadence_steps_min=float(row["reference_cadence_steps_min"]),
                abs_error_steps_min=float(row["abs_error_steps_min"]),
                half_width_steps_min=float(row["half_width_steps_min"]),
                width_steps_min=float(row["width_steps_min"]),
                low_steps_min=float(row["low_steps_min"]),
                high_steps_min=float(row["high_steps_min"]),
                covered=bool(row["covered"]),
                estimable=bool(row["estimable"]),
                source=_source(
                    artifact,
                    f"{path}.intervals[participant_id={row['participant_id']}]",
                ),
            )
            for row in target["intervals"]
        )
        coverage_interval = target["coverage_interval"]
        width_interval = target["width_bootstrap_interval"]
        decision_payload = target["decision"]
        deployment_payload = target["deployment"]
        decision = CalibrationDecision(
            coverage_target=float(decision_payload["coverage_target"]),
            status=str(decision_payload["status"]),
            hits=int(decision_payload["hits"]),
            n=int(decision_payload["n"]),
            coverage=float(decision_payload["coverage"]),
            mean_width_steps_min=float(decision_payload["mean_width_steps_min"]),
            min_hits=int(decision_payload["min_hits"]),
            max_mean_width_steps_min=float(decision_payload["max_mean_width_steps_min"]),
            message=str(decision_payload["message"]),
        )
        deployment = DeploymentInterval(
            coverage_target=float(deployment_payload["coverage_target"]),
            n_calibration=int(deployment_payload["n_calibration"]),
            quantile_rank=(
                None
                if deployment_payload.get("quantile_rank") is None
                else int(deployment_payload["quantile_rank"])
            ),
            half_width_steps_min=_optional_float(deployment_payload.get("half_width_steps_min")),
            width_steps_min=_optional_float(deployment_payload.get("width_steps_min")),
            estimable=bool(deployment_payload["estimable"]),
        )
        result = CalibrationTarget(
            coverage_target=coverage_target,
            alpha=float(target["alpha"]),
            n_participants=int(target["n_participants"]),
            hits=int(target["hits"]),
            coverage=float(target["coverage"]),
            coverage_ci_low=float(coverage_interval["ci_low"]),
            coverage_ci_high=float(coverage_interval["ci_high"]),
            mean_width_steps_min=float(target["mean_width_steps_min"]),
            median_width_steps_min=float(target["median_width_steps_min"]),
            min_width_steps_min=float(target["min_width_steps_min"]),
            max_width_steps_min=float(target["max_width_steps_min"]),
            width_ci_low=float(width_interval["ci_low"]),
            width_ci_high=float(width_interval["ci_high"]),
            width_bootstrap_n_valid=int(width_interval["n_valid"]),
            width_bootstrap_degenerate=bool(target["width_bootstrap_degenerate"]),
            decision=decision,
            deployment=deployment,
            intervals=intervals,
            source=_source(artifact, path),
        )
        _record(numbers, f"{prefix}_hits", result.hits, "位", _source(artifact, f"{path}.hits"))
        _record(
            numbers,
            f"{prefix}_coverage",
            result.coverage,
            None,
            _source(artifact, f"{path}.coverage"),
            format="percent",
        )
        _record(
            numbers,
            f"{prefix}_coverage_ci_low",
            result.coverage_ci_low,
            None,
            _source(artifact, f"{path}.coverage_interval.ci_low"),
            format="percent",
        )
        _record(
            numbers,
            f"{prefix}_coverage_ci_high",
            result.coverage_ci_high,
            None,
            _source(artifact, f"{path}.coverage_interval.ci_high"),
            format="percent",
        )
        _record(
            numbers,
            f"{prefix}_mean_width",
            result.mean_width_steps_min,
            "steps/min",
            _source(artifact, f"{path}.mean_width_steps_min"),
        )
        _record(
            numbers,
            f"{prefix}_width_ci_low",
            result.width_ci_low,
            "steps/min",
            _source(artifact, f"{path}.width_bootstrap_interval.ci_low"),
        )
        _record(
            numbers,
            f"{prefix}_width_ci_high",
            result.width_ci_high,
            "steps/min",
            _source(artifact, f"{path}.width_bootstrap_interval.ci_high"),
        )
        _record(
            numbers,
            f"{prefix}_min_hits",
            result.decision.min_hits,
            "位",
            _source(artifact, f"{path}.decision.min_hits"),
        )
        _record(
            numbers,
            f"{prefix}_max_mean_width",
            result.decision.max_mean_width_steps_min,
            "steps/min",
            _source(artifact, f"{path}.decision.max_mean_width_steps_min"),
        )
        if result.deployment.quantile_rank is not None:
            _record(
                numbers,
                f"{prefix}_deployment_quantile_rank",
                result.deployment.quantile_rank,
                "residuals",
                _source(artifact, f"{path}.deployment.quantile_rank"),
            )
        if (
            result.deployment.half_width_steps_min is not None
            and result.deployment.width_steps_min is not None
        ):
            _record(
                numbers,
                f"{prefix}_deployment_half_width",
                result.deployment.half_width_steps_min,
                "steps/min",
                _source(artifact, f"{path}.deployment.half_width_steps_min"),
            )
            _record(
                numbers,
                f"{prefix}_deployment_width",
                result.deployment.width_steps_min,
                "steps/min",
                _source(artifact, f"{path}.deployment.width_steps_min"),
            )
        return result

    def build_split(label: str) -> CalibrationSplit:
        split = payload[label]
        targets = tuple(build_target(label, target) for target in split["targets"])
        prefix = f"calibration_{label}"
        _record(
            numbers,
            f"{prefix}_n_clips",
            int(split["n_clips"]),
            "個片段",
            _source(artifact, f"{label}.n_clips"),
        )
        _record(
            numbers,
            f"{prefix}_n_participants",
            int(split["n_participants"]),
            "位",
            _source(artifact, f"{label}.n_participants"),
        )
        return CalibrationSplit(
            label=label,
            n_clips=int(split["n_clips"]),
            n_participants=int(split["n_participants"]),
            targets=targets,
            source=_source(artifact, label),
        )

    primary = build_split("primary")
    sensitivity = build_split("sensitivity")
    risk_payload = payload.get("risk_conditional")
    risk_error = payload.get("risk_conditional_error")
    risk_summary = None
    if risk_payload is not None:

        def build_group(label: str) -> RiskGroup:
            group = risk_payload[label]
            prefix = f"calibration_risk_{label}"
            targets: list[RiskGroupTarget] = []
            for target in group["targets"]:
                coverage_target = float(target["coverage_target"])
                path = f"risk_conditional.{label}.targets[coverage_target={coverage_target:g}]"
                pct = int(round(coverage_target * 100))
                summary = target["summary"]
                estimable = bool(summary["estimable"])
                coverage_interval = summary.get("coverage_interval") or {}
                result = RiskGroupTarget(
                    coverage_target=coverage_target,
                    alpha=float(target["alpha"]),
                    n_calibration=int(target["n_calibration"]),
                    quantile_rank=(
                        None
                        if target.get("quantile_rank") is None
                        else int(target["quantile_rank"])
                    ),
                    estimable=estimable,
                    hits=None if summary.get("hits") is None else int(summary["hits"]),
                    coverage=(
                        None if summary.get("coverage") is None else float(summary["coverage"])
                    ),
                    coverage_ci_low=(
                        None
                        if coverage_interval.get("ci_low") is None
                        else float(coverage_interval["ci_low"])
                    ),
                    coverage_ci_high=(
                        None
                        if coverage_interval.get("ci_high") is None
                        else float(coverage_interval["ci_high"])
                    ),
                    mean_width_steps_min=_optional_float(summary.get("mean_width_steps_min")),
                    median_width_steps_min=_optional_float(summary.get("median_width_steps_min")),
                    min_width_steps_min=_optional_float(summary.get("min_width_steps_min")),
                    max_width_steps_min=_optional_float(summary.get("max_width_steps_min")),
                    not_estimable_reason=target.get("not_estimable_reason"),
                    source=_source(artifact, path),
                )
                targets.append(result)
                if result.estimable:
                    if (
                        result.hits is None
                        or result.coverage is None
                        or result.mean_width_steps_min is None
                    ):
                        raise StageError(
                            "report",
                            f"risk-conditional {label} target {pct}% is estimable "
                            "but is missing hits, coverage, or width",
                        )
                    _record(
                        numbers,
                        f"{prefix}_{pct}_hits",
                        result.hits,
                        "位",
                        _source(artifact, f"{path}.summary.hits"),
                    )
                    _record(
                        numbers,
                        f"{prefix}_{pct}_coverage",
                        result.coverage,
                        None,
                        _source(artifact, f"{path}.summary.coverage"),
                        format="percent",
                    )
                    _record(
                        numbers,
                        f"{prefix}_{pct}_mean_width",
                        result.mean_width_steps_min,
                        "steps/min",
                        _source(artifact, f"{path}.summary.mean_width_steps_min"),
                    )
            _record(
                numbers,
                f"{prefix}_n_participants",
                int(group["n_participants"]),
                "位",
                _source(artifact, f"risk_conditional.{label}.n_participants"),
            )
            return RiskGroup(
                label=label,
                n_participants=int(group["n_participants"]),
                participants=tuple(str(item) for item in group["participants"]),
                size_sufficient=bool(group["size_sufficient"]),
                targets=tuple(targets),
                source=_source(artifact, f"risk_conditional.{label}"),
            )

        risk_summary = RiskConditionalSummary(
            role=str(risk_payload["role"]),
            model=str(risk_payload["model"]),
            score_clip_set=str(risk_payload["score_clip_set"]),
            n_score_clips=int(risk_payload["n_score_clips"]),
            n_participants=int(risk_payload["n_participants"]),
            median_risk_score_steps_min=float(risk_payload["median_risk_score_steps_min"]),
            boundary_tie=bool(risk_payload["boundary_tie"]),
            tied_participants=tuple(str(item) for item in risk_payload["tied_participants"]),
            size_gate_passed=bool(risk_payload["size_gate_passed"]),
            low=build_group("low"),
            high=build_group("high"),
            caveat=str(risk_payload["caveat"]),
            source=_source(artifact, "risk_conditional"),
        )
        _record(
            numbers,
            "calibration_risk_n_score_clips",
            risk_summary.n_score_clips,
            "個片段",
            _source(artifact, "risk_conditional.n_score_clips"),
        )
        _record(
            numbers,
            "calibration_risk_n_participants",
            risk_summary.n_participants,
            "位",
            _source(artifact, "risk_conditional.n_participants"),
        )
    return CalibrationSummary(
        primary=primary,
        sensitivity=sensitivity,
        risk_conditional=risk_summary,
        risk_conditional_error=None if risk_error is None else str(risk_error),
        source=_source(artifact, "primary"),
    )


def _weights_summary(
    artifact: Artifact,
    numbers: dict[str, NumberRecord],
) -> WeightSummary:
    payload = artifact.payload

    def model_weights(raw: Mapping[str, Any]) -> ModelWeights:
        return ModelWeights(
            alphapose=float(raw["Alphapose"]),
            detectron=float(raw["Detectron"]),
            openpose=float(raw["OpenPose"]),
        )

    def method_summary(method_key: str, number_key: str) -> WeightMethodSummary:
        block = payload[method_key]
        out_of_sample = block["out_of_sample"]
        folds = tuple(
            WeightFold(
                held_out_participant=str(fold["held_out_participant"]),
                alphapose=float(fold["weights"]["Alphapose"]),
                detectron=float(fold["weights"]["Detectron"]),
                openpose=float(fold["weights"]["OpenPose"]),
                train_mean_abs_error_steps_min=float(fold["train_mean_abs_error_steps_min"]),
                test_abs_error_steps_min=float(fold["test_abs_error_steps_min"]),
                source=_source(
                    artifact,
                    f"{method_key}.folds[held_out_participant={fold['held_out_participant']}]",
                ),
            )
            for fold in block["folds"]
        )
        result = WeightMethodSummary(
            method=str(block["method"]),
            n_folds=int(block["n_folds"]),
            mean_abs_error_steps_min=float(out_of_sample["mean_abs_error_steps_min"]),
            median_abs_error_steps_min=float(out_of_sample["median_abs_error_steps_min"]),
            worst_abs_error_steps_min=float(out_of_sample["worst_abs_error_steps_min"]),
            fold_weights_mean=model_weights(block["fold_weights"]["mean"]),
            detectron_dominant_folds=int(block["fold_weights"]["detectron_dominant_folds"]),
            folds=folds,
            source=_source(artifact, method_key),
        )
        _record(
            numbers,
            f"weights_{number_key}_oof_mae",
            result.mean_abs_error_steps_min,
            "steps/min",
            _source(artifact, f"{method_key}.out_of_sample.mean_abs_error_steps_min"),
        )
        return result

    grid = method_summary("grid", "grid")
    genetic = method_summary("genetic", "ga")
    budget_aligned = method_summary("budget_aligned", "budget_aligned")
    _record(
        numbers,
        "weights_grid_fold_detectron_dominant",
        grid.detectron_dominant_folds,
        "folds",
        _source(artifact, "grid.fold_weights.detectron_dominant_folds"),
    )
    _record(
        numbers,
        "weights_grid_n_folds",
        grid.n_folds,
        "folds",
        _source(artifact, "grid.n_folds"),
    )
    _record(
        numbers,
        "weights_grid_weight_alphapose",
        grid.fold_weights_mean.alphapose,
        "None",
        _source(artifact, "grid.fold_weights.mean.Alphapose"),
    )
    _record(
        numbers,
        "weights_grid_weight_detectron",
        grid.fold_weights_mean.detectron,
        "None",
        _source(artifact, "grid.fold_weights.mean.Detectron"),
    )
    _record(
        numbers,
        "weights_grid_weight_openpose",
        grid.fold_weights_mean.openpose,
        "None",
        _source(artifact, "grid.fold_weights.mean.OpenPose"),
    )

    def comparison(path: str) -> WeightComparison:
        block = payload["comparison"][path]
        return WeightComparison(
            mean_difference_steps_min=float(block["mean_difference_steps_min"]),
            ci_low_steps_min=float(block["ci_low_steps_min"]),
            ci_high_steps_min=float(block["ci_high_steps_min"]),
            n_participants=int(block["n_participants"]),
            threshold_steps_min=(
                None
                if block.get("threshold_steps_min") is None
                else float(block["threshold_steps_min"])
            ),
            decision=str(block["decision"]),
            observed_direction=(
                None
                if block.get("observed_direction") is None
                else str(block["observed_direction"])
            ),
            source=_source(artifact, f"comparison.{path}"),
        )

    grid_vs_genetic = comparison("grid_vs_genetic")
    grid_vs_budget = comparison("grid_vs_budget_aligned")
    weighted_vs_detectron = comparison("weighted_vs_detectron")
    for prefix, item in (
        ("grid_vs_ga", grid_vs_genetic),
        ("grid_vs_budget", grid_vs_budget),
        ("weighted_vs_detectron", weighted_vs_detectron),
    ):
        block_path = {
            "grid_vs_ga": "comparison.grid_vs_genetic",
            "grid_vs_budget": "comparison.grid_vs_budget_aligned",
            "weighted_vs_detectron": "comparison.weighted_vs_detectron",
        }[prefix]
        _record(
            numbers,
            f"weights_{prefix}_difference",
            item.mean_difference_steps_min,
            "steps/min",
            _source(artifact, f"{block_path}.mean_difference_steps_min"),
        )
        _record(
            numbers,
            f"weights_{prefix}_ci_low",
            item.ci_low_steps_min,
            "steps/min",
            _source(artifact, f"{block_path}.ci_low_steps_min"),
        )
        _record(
            numbers,
            f"weights_{prefix}_ci_high",
            item.ci_high_steps_min,
            "steps/min",
            _source(artifact, f"{block_path}.ci_high_steps_min"),
        )
        if item.threshold_steps_min is not None:
            _record(
                numbers,
                f"weights_{prefix}_threshold",
                item.threshold_steps_min,
                "steps/min",
                _source(artifact, f"{block_path}.threshold_steps_min"),
            )

    def weighted_target(
        method_path: str,
        target: Mapping[str, Any],
    ) -> WeightedCalibrationTarget:
        coverage_target = float(target["coverage_target"])
        path = f"{method_path}[coverage_target={coverage_target:g}]"
        intervals = tuple(
            WeightedCalibrationInterval(
                participant_id=str(row["participant_id"]),
                n_clips=int(row["n_clips"]),
                estimated_cadence_steps_min=float(row["estimated_cadence_steps_min"]),
                reference_cadence_steps_min=float(row["reference_cadence_steps_min"]),
                abs_error_steps_min=float(row["abs_error_steps_min"]),
                width_steps_min=float(row["width_steps_min"]),
                low_steps_min=float(row["low_steps_min"]),
                high_steps_min=float(row["high_steps_min"]),
                covered=bool(row["covered"]),
                source=_source(
                    artifact,
                    f"{path}.intervals[participant_id={row['participant_id']}]",
                ),
            )
            for row in target["intervals"]
        )
        coverage_interval = target["coverage_interval"]
        width_interval = target["width_bootstrap_interval"]
        return WeightedCalibrationTarget(
            coverage_target=coverage_target,
            n_participants=int(target["n_participants"]),
            hits=int(target["hits"]),
            coverage=float(target["coverage"]),
            coverage_ci_low=float(coverage_interval["ci_low"]),
            coverage_ci_high=float(coverage_interval["ci_high"]),
            mean_width_steps_min=float(target["mean_width_steps_min"]),
            median_width_steps_min=float(target["median_width_steps_min"]),
            min_width_steps_min=float(target["min_width_steps_min"]),
            max_width_steps_min=float(target["max_width_steps_min"]),
            width_ci_low=float(width_interval["ci_low"]),
            width_ci_high=float(width_interval["ci_high"]),
            width_bootstrap_degenerate=bool(target["width_bootstrap_degenerate"]),
            width_bootstrap_note=target.get("width_bootstrap_note"),
            intervals=intervals,
            source=_source(artifact, path),
        )

    calibration_block = payload["calibration"]
    selected = tuple(
        weighted_target("calibration.selected.targets", target)
        for target in calibration_block["selected"]["targets"]
    )
    by_method = {
        str(method): tuple(
            weighted_target(f"calibration.by_method.{method}.targets", target)
            for target in block["targets"]
        )
        for method, block in calibration_block["by_method"].items()
    }
    weight_calibration = WeightCalibration(
        selected_method=str(calibration_block["selected_method"]),
        algorithm_claim=str(calibration_block["algorithm_claim"]),
        budget_confounded=bool(calibration_block["budget_confounded"]),
        note=str(calibration_block["note"]),
        selected=selected,
        by_method=by_method,
        source=_source(artifact, "calibration"),
    )
    _record(
        numbers,
        "weights_selected_n_participants",
        selected[0].n_participants,
        "位",
        _source(artifact, "calibration.selected.targets[0].n_participants"),
    )
    for target in selected:
        pct = int(round(target.coverage_target * 100))
        path = f"calibration.selected.targets[coverage_target={target.coverage_target:g}]"
        _record(
            numbers,
            f"weights_selected_{pct}_hits",
            target.hits,
            "位",
            _source(artifact, f"{path}.hits"),
        )
        _record(
            numbers,
            f"weights_selected_{pct}_coverage",
            target.coverage,
            None,
            _source(artifact, f"{path}.coverage"),
            format="percent",
        )
        _record(
            numbers,
            f"weights_selected_{pct}_mean_width",
            target.mean_width_steps_min,
            "steps/min",
            _source(artifact, f"{path}.mean_width_steps_min"),
        )
        _record(
            numbers,
            f"weights_selected_{pct}_width_ci_low",
            target.width_ci_low,
            "steps/min",
            _source(artifact, f"{path}.width_bootstrap_interval.ci_low"),
        )
        _record(
            numbers,
            f"weights_selected_{pct}_width_ci_high",
            target.width_ci_high,
            "steps/min",
            _source(artifact, f"{path}.width_bootstrap_interval.ci_high"),
        )
    _record(
        numbers,
        "weights_reproduction_checked_folds",
        int(payload["reproduction"]["checked_fold_evaluations"]),
        "folds",
        _source(artifact, "reproduction.checked_fold_evaluations"),
    )
    selection = payload["grid"]["full_sample_selection"]
    full_sample_weights = model_weights(selection["weights"])
    _record(
        numbers,
        "weights_full_sample_weight_alphapose",
        full_sample_weights.alphapose,
        "None",
        _source(artifact, "grid.full_sample_selection.weights.Alphapose"),
    )
    _record(
        numbers,
        "weights_full_sample_weight_detectron",
        full_sample_weights.detectron,
        "None",
        _source(artifact, "grid.full_sample_selection.weights.Detectron"),
    )
    _record(
        numbers,
        "weights_full_sample_weight_openpose",
        full_sample_weights.openpose,
        "None",
        _source(artifact, "grid.full_sample_selection.weights.OpenPose"),
    )
    surface = tuple(
        WeightSurfacePoint(
            alphapose=float(point["weights"]["Alphapose"]),
            detectron=float(point["weights"]["Detectron"]),
            openpose=float(point["weights"]["OpenPose"]),
            mean_abs_error_steps_min=float(point["mean_abs_error_steps_min"]),
            source=_source(artifact, f"grid.full_sample_surface[{index}]"),
        )
        for index, point in enumerate(payload["grid"]["full_sample_surface"])
    )
    _record(
        numbers,
        "weights_grid_surface_points",
        len(surface),
        "points",
        _source(
            artifact,
            "grid.full_sample_surface",
            derivation="len(grid.full_sample_surface)",
        ),
    )
    oof_block = payload["comparison"]["per_participant_oof_abs_errors_steps_min"]
    oof = tuple(
        WeightOofPoint(
            participant_id=participant_id,
            detectron_abs_error_steps_min=float(oof_block["Detectron"][participant_id]),
            grid_abs_error_steps_min=float(oof_block["grid"][participant_id]),
            genetic_abs_error_steps_min=float(oof_block["ga"][participant_id]),
            source=_source(artifact, "comparison.per_participant_oof_abs_errors_steps_min"),
        )
        for participant_id in sorted(oof_block["Detectron"])
    )
    _record(
        numbers,
        "weights_oof_n_participants",
        len(oof),
        "位",
        _source(
            artifact,
            "comparison.per_participant_oof_abs_errors_steps_min",
            derivation="len(comparison.per_participant_oof_abs_errors_steps_min.Detectron)",
        ),
    )
    return WeightSummary(
        selected_method=str(payload["comparison"]["selected_method"]),
        selection_note=str(payload["comparison"]["selection_note"]),
        grid=grid,
        genetic=genetic,
        budget_aligned=budget_aligned,
        grid_vs_genetic=grid_vs_genetic,
        grid_vs_budget_aligned=grid_vs_budget,
        weighted_vs_detectron=weighted_vs_detectron,
        calibration=weight_calibration,
        full_sample_weights=full_sample_weights,
        surface=surface,
        oof=oof,
        grid_step_percent=int(payload["grid"]["step_percent"]),
        reproduction_match=bool(payload["reproduction"]["match"]),
        claim_role=str(payload["claim_role"]),
        source=_source(artifact, "comparison"),
    )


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
        "個條件",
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
            ("n_attempted", "個片段"),
            ("n_ok", "個片段"),
            ("n_evaluable", "個片段"),
            ("n_too_short", "個片段"),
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
        "個片段",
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
        "個片段",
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
        "個片段",
        _source(artifact, "scope.missing_data.n_fusion_clips"),
    )
    _record(
        numbers,
        "scope_n_complete_case_clips",
        summary.missing_data.n_complete_case_clips,
        "個片段",
        _source(artifact, "scope.missing_data.n_complete_triples"),
    )
    _record(
        numbers,
        "scope_n_incomplete_clips",
        summary.missing_data.n_incomplete_clips,
        "個片段",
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
        "個片段",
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
        "個片段",
        _source(artifact, "t2.target_retained"),
    )
    _record(
        numbers,
        "transport_t2_retained",
        summary.t2_retained_clips,
        "個片段",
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
        "個片段",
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
            "個片段",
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
            "選擇性輸出、敏感度與共同失效門檻因此無法估計。"
        )
    else:
        coverage_row = (
            f"Coverage 為 {text('coverage_primary')}（目標 {text('coverage_target')}），"
            "主要集合已達門檻；選擇性輸出、敏感度與共同失效門檻不因覆蓋率不足而降級。"
        )
    return (
        f"{text('n_participants')}高齡者、單一 TOAGA 資料集；不能外推為臨床或族群結論。",
        "沒有外部多模型資料集；cross-camera transport 只測同資料集、同 reference、"
        "同 protocol 的相機視角轉移，不是 external validation。",
        "Health&Gait 只有 AlphaPose、沒有來源 RGB；ESS=1，不能測試 fusion、ESS 或 "
        "common-mode；synthetic perturbations 也不是真實場域失效模式。",
        f"{camera_note}；checklist 未經前瞻驗證，不能當作決策規則。",
        f"可靠度排序的點估計 ρ={text('reliability_overall_rho')}，但 95% CI "
        f"{text('reliability_overall_ci_low')}–{text('reliability_overall_ci_high')} "
        f"跨過預先設定的 {text('reliability_g4_threshold')} 門檻，屬弱證據。",
        f"P2 的 MAE {text('p2_mae')} 未達整體精度門檻 {text('g1_threshold')}，與 Detectron "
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
        (
            "Vovk, V., Gammerman, A., & Shafer, G. (2005). Algorithmic Learning in a "
            "Random World. Springer."
        ),
        (
            "Angelopoulos, A. N., & Bates, S. (2021). A gentle introduction to conformal "
            "prediction and distribution-free uncertainty quantification. "
            "arXiv:2107.07511. https://arxiv.org/abs/2107.07511"
        ),
        (
            "Barber, R. F., Candes, E. J., Ramdas, A., & Tibshirani, R. J. (2021). "
            "Predictive inference with the jackknife+. Annals of Statistics, 49(1), "
            "486-507. https://doi.org/10.1214/20-AOS1965"
        ),
        (
            "Clopper, C. J., & Pearson, E. S. (1934). The use of confidence or fiducial "
            "limits illustrated in the case of the binomial. Biometrika, 26(4), 404-413. "
            "https://doi.org/10.1093/biomet/26.4.404"
        ),
        (
            "Efron, B., & Tibshirani, R. J. (1993). An Introduction to the Bootstrap. "
            "Chapman & Hall/CRC."
        ),
        (
            "Caruana, R., Nicolescu, R., Gener, Y., & Schaffer, C. (2004). Model selection "
            "using ensemble averaging. In F. Esposito et al. (Ed.), Machine Learning: ECML "
            "2004 (pp. 76-87). Springer, Lecture Notes in Computer Science, 3176."
        ),
        (
            "Holland, J. H. (1975). Adaptation in Natural and Artificial Systems. "
            "University of Michigan Press."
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
    calibration: CalibrationSummary,
    weights: WeightSummary,
    agreement: AgreementSummary | None,
    representative: RepresentativeClip | None,
    transport: TransportSummary,
    window: WindowSummary | None,
    panels: Mapping[str, PanelStatus],
    references: Sequence[str],
    title: str,
    subtitle: str,
    thesis: str,
) -> tuple[Section, ...]:
    def text(key: str) -> str:
        return _placeholder(key)

    gate_status = {row.gate: row.status for row in gates}
    missing_gates = [gate for gate in GATE_CODES if gate not in gate_status]
    if missing_gates:
        raise StageError("report", f"report is missing gates: {', '.join(missing_gates)}")

    p2 = _method(methods, "P2")
    b3 = _method(methods, "B3")
    b1 = _method(methods, "B1")
    b2 = _method(methods, "B2")
    agreement_source = agreement.source if agreement is not None else dataset.source
    window_source = window.source if window is not None else dataset.source

    older_adults_content = (
        "高齡者走路變慢，往往不是單一疾病造成，而是肌力、平衡、視力與環境一起改變。"
        "步頻是每分鐘步數，是行動能力最直觀的時序指標，也是影片最容易取得的數字之一。",
        f"分析樣本包含 {text('n_participants')}高齡者、{text('n_clips')}；"
        "談的是測量與決策支援，不是診斷，也不是跌倒預測。",
        "如果一個數字看起來很精確，卻說不出它在什麼條件下成立，對高齡者與照顧者都沒有幫助。",
    )
    if representative is not None:
        why_trust_lead = (
            f"同一個走路片段，不同姿勢模型可能給出不同步頻；代表片段的模型間差距是 "
            f"{text('representative_cadence_range')}，慣性量測參考值是 "
            f"{text('representative_reference_cadence')}。"
        )
    else:
        why_trust_lead = (
            "同一個走路片段，不同姿勢模型可能給出不同步頻；"
            "但代表片段與跨模型差距因一致面板停用而無法估計。"
        )
    why_trust_content = (
        why_trust_lead,
        f"平均誤差也會藏住個體差異：本研究方法最差一位參與者的誤差是 "
        f"{text('p2_worst_participant_mae')}，比排名之間的差距還大。",
        "所以問題不是哪個模型奪冠，而是這個數字在什麼條件下可信、什麼時候應該停止報告。",
    )
    before_after_content = (
        "提案時，我們想證明可靠度加權融合能改善步頻；當時的重點是模型排名與平均誤差。",
        "結案時，問題改成可信邊界：可靠度能不能預測誤差、選擇性輸出夠不夠、"
        "跨相機能不能外推、不確定性區間有多寬。",
        "同樣的資料與模型，結論從『誰比較準』變成『什麼時候不能報』；"
        "負面結果與未執行項目都留在交付物裡。",
    )
    timeline_content = (
        "十一月十八日：公開提案，主軸是融合與模型比較，假設可靠度加權會帶來更好的步頻。",
        "十二月二日：文獻回顧與負面結果迫使我們轉向可信度研究；舊提案線封存，不再當成結果。",
        "十二月五日：校準與最終規格定案；十二月十日完成參考文獻查核與交付封存。",
        "沒有做的包括光流補位、臨床關聯分析，以及 Health & Gait 的三模型完整外部驗證；"
        "這些缺口如實寫在限制裡。",
    )
    questions_content = (
        "問題一：哪個模型比較準？我們看受試者層級的平均絕對誤差與信賴區間，不看單一片段。",
        "問題二：信心分數能不能預測誤差？我們看排序相關、選擇性輸出的覆蓋率與共同失效。",
        "問題三：換條件、換相機還成立嗎？我們跑壓力測試、視窗長度與跨相機外推。",
        "問題四：不確定性怎麼變成可檢查的區間？我們用受試者層級共形預測，分別看八成與九成。",
    )
    data_content = (
        f"公開的高齡者步態資料集 TOAGA 提供 {text('n_participants')}高齡者、"
        f"{text('n_clips')}，其中 {text('n_complete_case_clips')}有完整的三個姿勢模型。",
        "慣性量測系統 Xsens 作為步頻參考；上方（top）與下方（bottom）兩台相機沒有同步，"
        "所以我們不做事件層級或跨視角一致性宣稱。",
        "Health & Gait 只釋出姿勢模型 AlphaPose 的結果，沒有原始彩色影像，"
        "也沒有 Detectron 與 OpenPose（皆為姿勢估計模型）；"
        "因此只能作單模型可攜性提醒，不能當完整外部驗證。",
        f"分析集以參與者為單位：{text('n_complete_case_participants')}高齡者、"
        f"{text('n_models')}姿勢模型，完整三元組比例是 {text('scope_complete_fraction')}。",
    )
    if window is not None:
        window_clause = f"視窗長度 {text('window_n_conditions')}、"
    else:
        window_clause = "視窗長度面板停用、"
    methods_content = (
        "第一層是固定的資料與分析單位：每位參與者一個分割，測試集在建模前凍結，"
        "不讓同一個人的片段同時出現在訓練與測試。",
        "第二層是可重現的管線：每個階段有型別邊界與中繼資料清單（manifest），"
        "缺值或失敗都回報具名錯誤，不默默補值、不默默跳格。",
        "第三層是不確定性：可靠度模型、受試者層級重抽樣（bootstrap）、"
        "Clopper–Pearson 信賴區間與共形預測。",
        f"第四層是邊界檢查：壓力測試 {text('stress_n_conditions')}、"
        f"{window_clause}跨相機外推與"
        "失敗即停止（fail-closed）的外部協定。",
    )
    accuracy_content = (
        f"受試者層級平均絕對誤差：Detectron {text('b3_mae')}、本研究方法 {text('p2_mae')}、"
        f"三模型中位數 {text('b5_mae')}；AlphaPose {text('b1_mae')}、OpenPose {text('b2_mae')}。",
        f"Detectron 與本研究方法的差距只有 {text('head_to_head_p2_vs_b3_mae_difference')}，"
        f"配對結果是 {text('head_to_head_p2_vs_b3_wins')}、"
        f"{text('head_to_head_p2_vs_b3_ties')}、{text('head_to_head_p2_vs_b3_losses')}。",
        f"最差個體誤差是 {text('p2_worst_participant_mae')}，個體差異大於排名差距；"
        "只看平均會把這件事藏起來。",
        "所以我們不宣稱哪個模型顯著較好；重點是前幾名幾乎打平，排名不是穩定結論。",
    )
    reliability_content = (
        f"可靠度分數與絕對誤差的整體排序相關是 {text('reliability_overall_rho')}，"
        f"信賴區間 {text('reliability_overall_ci_low')}–{text('reliability_overall_ci_high')}。",
        f"個體內相關是 {text('reliability_within_rho')}，比整體高，但仍不是校準；"
        "可靠度只能排序誤差，不能保證區間命中。",
        f"低不確定度那一組的誤差中位數仍有 {text('calibration_bin_0_abs_error_median')}，"
        "所以『信心高』不等於『答案對』。",
        f"選擇性輸出目標是保留 {text('coverage_target')}，主要分析實際只保留 "
        f"{text('coverage_primary')}（{text('coverage_primary_clips')}），"
        "所以選擇性門檻無法估計。",
    )
    if transport.t1_spearman is not None:
        transport_clause = (
            f"跨相機外推整體不被支持：檢查一的相關係數是 {text('transport_t1_rho')}，"
            f"檢查二只保留 {text('transport_t2_coverage')}，低於目標 "
            f"{text('transport_t2_target_coverage')}。"
        )
    else:
        transport_clause = (
            "跨相機外推整體不被支持：檢查一的排序相關無法估計；"
            f"檢查二只保留 {text('transport_t2_coverage')}，低於目標 "
            f"{text('transport_t2_target_coverage')}。"
        )
    if agreement is not None:
        common_mode_clause = (
            f"共同失效只觀察到 {text('agreement_common_mode_cases')}；這是警告，"
            "不是方法有效的證明，也不能說我們解決了共同失效。"
        )
    else:
        common_mode_clause = (
            "共同失效訊號因一致面板停用而無法估計；這是邊界提醒，不是方法有效的證明。"
        )
    if window is not None:
        window_clause = (
            f"最短可用視窗是 {text('window_first_complete_coverage_duration')}，"
            f"但最差模型誤差達 {text('window_first_complete_worst_model_mae')}；"
            "視窗越短，邊界越窄，能說的越少。"
        )
    else:
        window_clause = "最短可用視窗因視窗長度面板停用而無法確認；視窗越短，邊界越窄，能說的越少。"
    robustness_content = (
        f"壓力測試共 {text('stress_n_conditions')}，其中 "
        f"{text('stress_n_ranking_changes')} 個條件的第一名改變；本研究方法的誤差範圍是 "
        f"{text('stress_p2_mae_min')}–{text('stress_p2_mae_max')}。",
        transport_clause,
        common_mode_clause,
        window_clause,
    )
    primary_80 = calibration.primary.target(0.8)
    primary_90 = calibration.primary.target(0.9)
    status_80 = CALIBRATION_STATUS_LABELS[primary_80.decision.status]
    status_90 = CALIBRATION_STATUS_LABELS[primary_90.decision.status]
    if primary_80.decision.status == "supported_too_wide":
        width_80_clause = (
            f"平均寬度 {text('calibration_primary_80_mean_width')}，超過實用門檻 "
            f"{text('calibration_primary_80_max_mean_width')}；"
            "限制是資料量與尾端誤差，不是把門檻放寬；"
            f"判定為「{status_80}」，不是成功，也不是失敗。"
        )
    elif primary_80.decision.status == "supported":
        width_80_clause = (
            f"平均寬度 {text('calibration_primary_80_mean_width')}，未超過實用門檻 "
            f"{text('calibration_primary_80_max_mean_width')}；判定為「{status_80}」。"
        )
    else:
        width_80_clause = (
            f"平均寬度 {text('calibration_primary_80_mean_width')}（門檻 "
            f"{text('calibration_primary_80_max_mean_width')}）；判定為「{status_80}」。"
        )
    calibration_content = (
        f"八成區間：{text('calibration_primary_80_hits')}命中、共 "
        f"{text('calibration_primary_n_participants')}，覆蓋率 "
        f"{text('calibration_primary_80_coverage')}，{width_80_clause}",
        f"九成區間：{text('calibration_primary_90_hits')}命中、覆蓋率 "
        f"{text('calibration_primary_90_coverage')}、平均寬度 "
        f"{text('calibration_primary_90_mean_width')}，判定為「{status_90}」。",
        "共形預測用過去誤差分佈決定區間寬度，讓新個體有指定命中率；代價是寬度，不能畫窄假裝可用。",
        "這件事的價值不是把區間畫得很窄，而是把『能不能用』變成命中數與寬度兩個可檢查的承諾。",
    )
    weights_content = (
        f"固定權重、格子搜尋與基因演算法皆樣本外評估；格子 "
        f"{text('weights_grid_oof_mae')}、基因 {text('weights_ga_oof_mae')}。",
        f"加權方法與 Detectron 的差異是 {text('weights_weighted_vs_detectron_difference')}，"
        f"信賴區間 {text('weights_weighted_vs_detectron_ci_low')}–"
        f"{text('weights_weighted_vs_detectron_ci_high')}，包含零。",
        f"全樣本最佳權重：Detectron {text('weights_full_sample_weight_detectron')}、"
        f"AlphaPose {text('weights_full_sample_weight_alphapose')}、"
        f"OpenPose {text('weights_full_sample_weight_openpose')}；"
        "這只是描述，不是對外推的承諾。",
        "所以權重探索是有機制的負面結果：它沒有打敗最佳單一模型，只作探索性次要分析。",
    )
    positioning_content = (
        "信心分數不是首創：姿勢模型的信心值、跨模型比較與不確定性量化，"
        "在影像步態研究中都已被使用。",
        "本研究不主張信心分數、跨模型比較或不確定性量化的首創；"
        "也不主張第一個把這些訊號放進步態分析。",
        "可辯護的差異，是把信心、跨模型離散度、缺值率與步態週期性特徵組合成可預測步頻誤差的訊號，"
        "再用共形預測建立停止報告的條件。",
        "另一個差異，是把共同失效、可靠度加權、選擇性輸出與跨相機外推放在同一個評估框架裡，"
        "讓負面結果也能被檢查。",
    )
    checklist_content = (
        "使用步頻數字前，先過六個檢查：影片長度與步態週期數、缺失率與長 gap、時間窗位置、"
        "模型選擇、跨模型一致、相機視角與場域。",
        "任何一項不通過就停止報告；這次的範例是跨相機外推不被支持，以及八成區間寬度超過實用門檻。",
        "檢查表是決策輔助，不是診斷規則；它還沒有前瞻驗證，不能直接放進臨床流程。",
    )
    limitations_content = (
        f"樣本只有 {text('n_participants')}高齡者、單一公開資料集；"
        "受試者層級分析讓有效樣本數看起來更小。",
        "沒有外部多模型資料集，所以不能說外部驗證；跨相機只換視角，不是換場域。",
        "Health & Gait 只有單一模型，不能用來驗證融合或共同失效；"
        "光流補位與臨床關聯分析沒有執行，不能寫成結果。",
        "所有數字都是測量與決策支援，不是診斷、跌倒預測或治療建議；"
        "資料不足時，停下來比補數字重要。",
        "倫理與資料治理：公開展示只用彙總數字與合成示意圖，"
        "不含參與者影片、影像、骨架原始檔或可識別資訊。",
    )
    conclusion_content = (
        "第一句話：點估計需要區間；沒有區間的步頻，只是一個看起來精確的數字。",
        "第二句話：區間需要邊界；邊界來自資料、模型、場域與中繼資料清單（manifest）。",
        "第三句話：邊界需要誠實；資料不足時，停止報告比補數字重要。",
    )
    backup_thresholds_content = (
        f"整體精度門檻：平均絕對誤差 ≤ {text('g1_threshold')}；"
        f"本研究方法實際 {text('g1_value')}，未達標。",
        f"可靠度排序門檻：排序相關 ≥ {text('reliability_g4_threshold')}；"
        f"點估計 {text('reliability_overall_rho')} 通過，但信賴區間跨過門檻，算弱證據。",
        f"八成區間門檻：至少 {text('calibration_primary_80_min_hits')}命中、平均寬度 ≤ "
        f"{text('calibration_primary_80_max_mean_width')}；實際 "
        f"{text('calibration_primary_80_hits')}命中、"
        f"{text('calibration_primary_80_mean_width')}，判為校準有效但太寬。",
        f"九成區間門檻：至少 {text('calibration_primary_90_min_hits')}命中、平均寬度 ≤ "
        f"{text('calibration_primary_90_max_mean_width')}；實際 "
        f"{text('calibration_primary_90_hits')}命中、"
        f"{text('calibration_primary_90_mean_width')}，達標。",
        "備用頁：只在被問到門檻細節時使用；主線不逐條念出。",
    )
    backup_glossary_content = (
        "步頻：每分鐘步數。平均絕對誤差：預測值與參考值差距的平均，越小越好。",
        "共形預測：用過去誤差的分佈決定區間寬度，讓新個體有事先指定的命中率。",
        "共同失效：多個模型在同一個片段一起錯；它會讓共識看起來很安全，其實不是。",
        "跨相機外推：只換相機視角，不換資料集與場域；它不是外部驗證。",
        "備用頁：只在被問到名詞時使用；回答完就回到主線。",
    )

    sections = (
        _section("cover", (title, subtitle, thesis), (dataset.source,), (), numbers),
        _section(
            "toc",
            ("先看研究起點與研究歷程，再看研究設計與結果，最後是研究定位與收束。",),
            (dataset.source,),
            (),
            numbers,
        ),
        _section(
            "older_adults",
            older_adults_content,
            (dataset.source, scope.source),
            ("synthetic_skeleton",),
            numbers,
        ),
        _section(
            "why_trust",
            why_trust_content,
            (
                dataset.source,
                representative.source if representative is not None else dataset.source,
                p2.source,
            ),
            ("model_disagreement", "per_subject_errors"),
            numbers,
        ),
        _section(
            "before_after",
            before_after_content,
            (
                dataset.source,
                scope.source,
                p2.source,
                reliability.source,
                coverage.source,
                stress.source,
                calibration.source,
                weights.source,
                transport.source,
                agreement_source,
            ),
            ("three_act_map",),
            numbers,
        ),
        _section(
            "timeline",
            timeline_content,
            (dataset.source, scope.source),
            ("pipeline_diagram",),
            numbers,
        ),
        _section(
            "questions",
            questions_content,
            (
                p2.source,
                reliability.source,
                coverage.source,
                stress.source,
                transport.source,
                calibration.source,
            ),
            ("calibration_loo_diagram",),
            numbers,
        ),
        _section(
            "data",
            data_content,
            (dataset.source, scope.source),
            ("dataset_readiness_matrix",),
            numbers,
        ),
        _section(
            "methods",
            methods_content,
            (dataset.source, scope.source, stress.source, window_source, transport.source),
            ("pipeline_diagram",),
            numbers,
        ),
        _section(
            "accuracy",
            accuracy_content,
            (p2.source, b3.source, b1.source, b2.source),
            ("mae_dot_plot", "per_subject_errors"),
            numbers,
        ),
        _section(
            "reliability",
            reliability_content,
            (reliability.source, coverage.source),
            ("reliability_ranking", "calibration_bins"),
            numbers,
        ),
        _section(
            "robustness",
            robustness_content,
            (stress.source, transport.source, agreement_source, window_source),
            (
                ("transport_dumbbell",)
                if agreement is None
                else ("transport_dumbbell", "agreement_scatter")
            ),
            numbers,
        ),
        _section(
            "calibration",
            calibration_content,
            (calibration.source,),
            ("calibration_intervals_80", "calibration_tradeoff_80_90"),
            numbers,
        ),
        _section(
            "weights",
            weights_content,
            (weights.source,),
            ("weight_oof_comparison", "weight_simplex_grid"),
            numbers,
        ),
        _section(
            "positioning",
            positioning_content,
            (dataset.source, scope.source, reliability.source, coverage.source, transport.source),
            ("trust_boundary",),
            numbers,
        ),
        _section(
            "checklist",
            checklist_content,
            (
                stress.source,
                transport.source,
                calibration.source,
                coverage.source,
                window_source,
                agreement_source,
            ),
            ("trust_checklist",),
            numbers,
        ),
        _section(
            "limitations",
            limitations_content,
            (dataset.source, scope.source, transport.source),
            ("coverage_curve",),
            numbers,
        ),
        _section(
            "conclusion",
            conclusion_content,
            (p2.source, reliability.source, transport.source, stress.source),
            ("trust_boundary",),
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
            ("謝謝；有問題歡迎提出。", "這是測量與決策支援研究，不是診斷、跌倒預測或治療建議。"),
            (dataset.source,),
            (),
            numbers,
        ),
        _section(
            "backup_thresholds",
            backup_thresholds_content,
            (p2.source, reliability.source, calibration.source),
            ("calibration_per_participant",),
            numbers,
        ),
        _section(
            "backup_glossary",
            backup_glossary_content,
            (dataset.source, calibration.source, coverage.source, transport.source),
            ("coverage_curve",),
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


def _validate_source_refs(
    report: ReportData,
    artifacts: Mapping[str, Artifact] | None = None,
) -> None:
    """Require every summary and section source to name a known canonical artefact.

    When the artifact payloads are available, every field path must resolve
    against its source. The serialized report only carries hashes, so loading
    from ``deck_numbers.json`` checks presence and provenance but cannot
    re-resolve the payloads.
    """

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
        if artifacts is None:
            _split_field_path(ref.field_path)
            continue
        artifact = artifacts.get(ref.artifact)
        if artifact is None:
            raise StageError("report", f"{path} source {ref.artifact} is not loaded")
        try:
            resolve_field_path(artifact.payload, ref.field_path)
        except StageError as exc:
            raise StageError(
                "report",
                f"{path} source {ref.artifact}:{ref.field_path} does not resolve: {exc}",
            ) from exc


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
    expected = tuple(section for section, _title in TOC_GROUPS)
    if tuple(entry.section for entry in toc) != expected:
        raise StageError("report", "toc does not list the canonical story beats in order")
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
    "weights_grid_surface_points": lambda payloads: len(
        payloads["weights"]["grid"]["full_sample_surface"]
    ),
    "weights_oof_n_participants": lambda payloads: len(
        payloads["weights"]["comparison"]["per_participant_oof_abs_errors_steps_min"]["Detectron"]
    ),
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
