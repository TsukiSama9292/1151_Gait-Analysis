"""Evidence visuals and the ``visual_assets`` registry.

The deck builder may only use images listed in ``visual_assets.json``. Every
asset records its section, source, licence, SHA256, alt text, and whether it is
synthetic. Data charts are rendered from :class:`~gait_analysis.report.ReportData`
so their numbers match ``deck_numbers.json``; diagrams are generated from
templates or a deterministic synthetic pose.

Nothing here reads participant video, frames, pose dumps, or identifiers.
"""

from __future__ import annotations

import hashlib
import math
import struct
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from .errors import StageError  # noqa: E402
from .report import (  # noqa: E402
    CALIBRATION_STATUS_LABELS,
    CONTENT_SECTIONS,
    SECTION_ORDER,
    WEIGHT_DECISION_LABELS,
    GateRow,
    MethodRow,
    ReportData,
)

ASSET_TYPES = ("data_chart", "data_structure", "synthetic_pose")
ALLOWED_LICENSES = ("CC0-1.0", "CC-BY-4.0", "repo-internal")
REQUIRED_ASSET_KEYS = (
    "id",
    "section",
    "type",
    "source",
    "license",
    "sha256",
    "alt_text",
    "synthetic",
    "path",
    "caption",
    "n",
    "units",
    "takeaway",
    "width_px",
    "height_px",
    "contains_identifiable_media",
)
FIGURE_SIZE = (10.0, 5.625)
DPI = 200
MIN_WIDTH_PX = 1200
MIN_HEIGHT_PX = 600
MIN_BYTES = 10_000
MIN_ALT_LENGTH = 20


@dataclass(frozen=True)
class VisualAsset:
    """One validated image and its deck metadata."""

    id: str
    section: str
    type: str
    source: str
    license: str
    sha256: str
    alt_text: str
    synthetic: bool
    path: str
    caption: str
    n: int | None
    units: str | None
    takeaway: str | None
    width_px: int
    height_px: int
    contains_identifiable_media: bool = False


@dataclass(frozen=True)
class VisualRegistry:
    """The complete set of assets for one deck build."""

    visuals_git_commit: str
    visuals_git_dirty: bool
    uv_lock_sha256: str
    source_report_run_id: str
    source_report_git_commit: str
    generated_at_utc: str
    source_report_sha256: str
    source_report_path: str
    assets: tuple[VisualAsset, ...]


class _Builder:
    def __init__(self, root: Path, out_dir: Path) -> None:
        self.root = root
        self.out_dir = out_dir
        self.assets: list[VisualAsset] = []
        self._ids: set[str] = set()

    def add(
        self,
        *,
        asset_id: str,
        section: str,
        asset_type: str,
        path: Path,
        source: str,
        alt_text: str,
        caption: str,
        synthetic: bool = False,
        n: int | None = None,
        units: str | None = None,
        takeaway: str | None = None,
        license: str = "repo-internal",
    ) -> None:
        if asset_id in self._ids:
            raise StageError("visuals", f"duplicate visual asset id: {asset_id}")
        self._ids.add(asset_id)
        width, height = _png_size(path)
        self.assets.append(
            VisualAsset(
                id=asset_id,
                section=section,
                type=asset_type,
                source=source,
                license=license,
                sha256=_sha256(path),
                alt_text=alt_text,
                synthetic=synthetic,
                path=_display_path(path, self.root),
                caption=caption,
                n=n,
                units=units,
                takeaway=takeaway,
                width_px=width,
                height_px=height,
                contains_identifiable_media=False,
            )
        )


def build_visual_assets(
    report: ReportData,
    *,
    out_dir: Path,
    repo_root: Path,
    generated_at_utc: str,
    source_report_sha256: str,
    source_report_path: str | Path,
    visuals_git_commit: str,
    visuals_git_dirty: bool,
    uv_lock_sha256: str,
    allow_dirty: bool = False,
) -> VisualRegistry:
    """Render every deck visual and return the validated registry."""

    if report.provenance.artifact_role != "canonical":
        raise StageError("visuals", "visuals require a canonical report run")
    if report.provenance.git_dirty and not allow_dirty:
        raise StageError("visuals", "cannot build visuals from a dirty report run")
    if visuals_git_dirty and not allow_dirty:
        raise StageError("visuals", "a dirty visual build cannot be canonical")
    if not visuals_git_commit:
        raise StageError("visuals", "visuals_git_commit is required")
    if not uv_lock_sha256:
        raise StageError("visuals", "uv_lock_sha256 is required")
    if not generated_at_utc:
        raise StageError("visuals", "generated_at_utc is required")
    if not source_report_sha256:
        raise StageError("visuals", "source_report_sha256 is required")
    if not str(source_report_path).strip():
        raise StageError("visuals", "source_report_path is required")
    source_report_display = _display_path(Path(source_report_path), repo_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    builder = _Builder(repo_root, out_dir)
    _style()

    _render_mae_dot(report, out_dir / "mae_dot_ci.png")
    builder.add(
        asset_id="mae_dot_plot",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "mae_dot_ci.png",
        source="results/deck_numbers.json#methods",
        alt_text=_mae_alt(report),
        caption="各方法 subject-level MAE 與 95% CI（steps/min）",
        n=report.methods[0].n_participants,
        units="steps/min",
        takeaway=_mae_takeaway(report),
    )
    if report.representative_clip is not None:
        _render_model_disagreement(report, out_dir / "model_disagreement.png")
        builder.add(
            asset_id="model_disagreement",
            section="motivation",
            asset_type="data_chart",
            path=out_dir / "model_disagreement.png",
            source="results/deck_numbers.json#representative_clip",
            alt_text=_model_disagreement_alt(report),
            caption="同一個 clip 的三模型 cadence 與 Xsens 參考值（steps/min）",
            n=len(report.representative_clip.models),
            units="steps/min",
            takeaway=_model_disagreement_takeaway(report),
        )
    else:
        _render_disabled_panel(
            out_dir / "model_disagreement.png",
            title="Representative clip：panel disabled",
            detail="Agreement panel 不可用，因此沒有模型分歧圖。",
        )
        builder.add(
            asset_id="model_disagreement",
            section="motivation",
            asset_type="data_structure",
            path=out_dir / "model_disagreement.png",
            source="report panel config",
            alt_text=(
                "Representative clip panel is disabled because the agreement panel "
                "is unavailable; no model cadence comparison is shown."
            ),
            caption="Representative clip panel disabled（沒有模型分歧資料）",
            takeaway="沒有 agreement panel 時不展示模型分歧。",
        )
    _render_subject_errors(report, out_dir / "subject_errors_p2.png")
    builder.add(
        asset_id="per_subject_errors",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "subject_errors_p2.png",
        source="results/deck_numbers.json#methods[P2]",
        alt_text=_subject_alt(report),
        caption="P2 每位受試者的絕對步頻誤差（steps/min）",
        n=len(_method(report.methods, "P2").subject_errors),
        units="steps/min",
        takeaway=_subject_takeaway(report),
    )
    _render_calibration_bins(report, out_dir / "calibration_bins.png")
    builder.add(
        asset_id="calibration_bins",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "calibration_bins.png",
        source="results/deck_numbers.json#reliability.bins",
        alt_text=_calibration_alt(report),
        caption="Reliability sigma 分箱後的絕對誤差中位數與 IQR（steps/min）",
        n=sum(bin_row.n for bin_row in report.reliability.bins),
        units="steps/min",
        takeaway=_calibration_takeaway(report),
    )
    _render_reliability_ranking(report, out_dir / "reliability_ranking.png")
    builder.add(
        asset_id="reliability_ranking",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "reliability_ranking.png",
        source="results/deck_numbers.json#reliability.points",
        alt_text=(
            "Rank-percentile scatter of the reliability sigma score against absolute "
            "cadence error for every out-of-fold prediction; points near the diagonal "
            "mean the reliability ranking matches the observed error ranking."
        ),
        caption="Reliability sigma 與絕對步頻誤差的 rank–rank（rank percentile）",
        n=len(report.reliability.points),
        units="rank percentile",
        takeaway=(
            f"整體排序 ρ={report.reliability.overall_spearman:.3f}、"
            f"個體內 ρ={report.reliability.within_subject_spearman:.3f}；"
            "可靠度可排序誤差，但不保證校準。"
        ),
    )
    _render_coverage_curve(report, out_dir / "coverage_curve.png")
    builder.add(
        asset_id="coverage_curve",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "coverage_curve.png",
        source="results/deck_numbers.json#coverage.points",
        alt_text=_coverage_alt(report),
        caption="Coverage 與 P2 MAE 的取捨曲線（steps/min）",
        n=report.coverage.curve_universe_clips,
        units="steps/min",
        takeaway=_coverage_takeaway(report),
    )
    if report.agreement is not None:
        _render_agreement_scatter(report, out_dir / "agreement_scatter.png")
        builder.add(
            asset_id="agreement_scatter",
            section="three_acts",
            asset_type="data_chart",
            path=out_dir / "agreement_scatter.png",
            source="results/deck_numbers.json#agreement.points",
            alt_text=_agreement_alt(report),
            caption="模型間 cadence range 與最大絕對誤差（steps/min）",
            n=report.agreement.n_clips,
            units="steps/min",
            takeaway="Agreement 是 warning signal，不是 correctness proof。",
        )
    else:
        _render_disabled_panel(
            out_dir / "agreement_scatter.png",
            title="Agreement：panel disabled",
            detail="Agreement panel 不可用，因此沒有模型一致度散佈圖。",
        )
        builder.add(
            asset_id="agreement_scatter",
            section="three_acts",
            asset_type="data_structure",
            path=out_dir / "agreement_scatter.png",
            source="report panel config",
            alt_text=(
                "Agreement scatter panel is disabled because the agreement panel "
                "is unavailable; no cross-model range comparison is shown."
            ),
            caption="Agreement scatter panel disabled（沒有 agreement 資料）",
            takeaway="沒有 agreement panel 時不展示模型一致度。",
        )
    _render_transport_dumbbell(report, out_dir / "transport_dumbbell.png")
    builder.add(
        asset_id="transport_dumbbell",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "transport_dumbbell.png",
        source="results/deck_numbers.json#transport.participants",
        alt_text=_transport_alt(report),
        caption="Same-camera 與 cross-camera MAE 的 participant-level dumbbell",
        n=len(report.transport.participants),
        units="steps/min",
        takeaway=_transport_takeaway(report),
    )
    _render_readiness_matrix(report, out_dir / "readiness_matrix.png")
    builder.add(
        asset_id="dataset_readiness_matrix",
        section="final_results",
        asset_type="data_chart",
        path=out_dir / "readiness_matrix.png",
        source="docs/external-transport-protocol.md#7-dataset-readiness-matrix",
        alt_text=_readiness_alt(report),
        caption="Dataset readiness matrix：哪些資料集能測完整 scheme",
        n=len(report.readiness),
        units="datasets",
        takeaway=_readiness_takeaway(report),
    )
    _render_three_act_map(out_dir / "three_act_map.png")
    builder.add(
        asset_id="three_act_map",
        section="purpose",
        asset_type="data_structure",
        path=out_dir / "three_act_map.png",
        source="src/gait_analysis/visuals.py#_render_three_act_map",
        alt_text=(
            "Illustrative three-act research map: initial findings compare three "
            "pose models and fusion, diagnosis examines coverage and common-mode "
            "failure, and the adjusted act adds participant-level calibration and "
            "weight exploration. No participant media is shown."
        ),
        caption="三幕研究設計流程（illustrative，非參與者資料）",
        synthetic=True,
        takeaway="三幕依序回答排名、邊界與調整後結果，判定規則事先寫好。",
    )
    _render_trust_boundary(out_dir / "trust_boundary.png")
    builder.add(
        asset_id="trust_boundary",
        section="conclusion",
        asset_type="data_structure",
        path=out_dir / "trust_boundary.png",
        source="src/gait_analysis/visuals.py#_render_trust_boundary",
        alt_text=(
            "Illustrative trust-boundary diagram: a point estimate needs units, "
            "calibration status, and quality flags; an interval needs participant-"
            "level calibration and width; otherwise the report stops with a fail-"
            "closed explanation. No participant media is shown."
        ),
        caption="可信邊界示意：點估計→區間→停止報告（illustrative，非參與者資料）",
        synthetic=True,
        takeaway="當資料、校準或場域不足時，停止報告比給出一個漂亮數字更誠實。",
    )
    primary_80 = report.calibration.primary.target(0.8)
    _render_calibration_loo_diagram(
        out_dir / "calibration_loo_diagram.png", primary_80.n_participants
    )
    builder.add(
        asset_id="calibration_loo_diagram",
        section="three_acts",
        asset_type="data_structure",
        path=out_dir / "calibration_loo_diagram.png",
        source="src/gait_analysis/visuals.py#_render_calibration_loo_diagram",
        alt_text=(
            "Illustrative leave-one-participant-out calibration diagram: "
            f"{primary_80.n_participants} participants take turns being held out; "
            "the remaining participants supply the residuals that set the interval "
            "width, which is then applied to the held-out participant. No real "
            "skeleton or participant media is shown."
        ),
        caption=(
            f"留一校準設計：{primary_80.n_participants} 人輪流當考官（illustrative，非參與者資料）"
        ),
        synthetic=True,
        takeaway="每個人當一次留出者；區間寬度只由其他人的殘差決定。",
    )
    _render_calibration_intervals_80(report, out_dir / "calibration_intervals_80.png")
    builder.add(
        asset_id="calibration_intervals_80",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "calibration_intervals_80.png",
        source=(
            "results/deck_numbers.json#calibration.primary.targets[coverage_target=0.8].intervals"
        ),
        alt_text=(
            f"Participant-level 80% calibration intervals for "
            f"{primary_80.n_participants} older adults; {primary_80.hits} intervals "
            f"cover the Xsens reference and {primary_80.n_participants - primary_80.hits} "
            f"miss; mean interval width is {primary_80.mean_width_steps_min:.2f} "
            "steps per minute. Hit and miss rows carry text labels, not colour alone."
        ),
        caption=(
            f"80% 校準區間：{primary_80.hits}/{primary_80.n_participants} 命中"
            f"（平均寬度 {primary_80.mean_width_steps_min:.2f} steps/min）"
        ),
        n=primary_80.n_participants,
        units="steps/min",
        takeaway=(
            f"80% 區間 {primary_80.hits}/{primary_80.n_participants} 命中，"
            f"平均寬度 {primary_80.mean_width_steps_min:.2f} steps/min；"
            f"判定 {CALIBRATION_STATUS_LABELS[primary_80.decision.status]}。"
        ),
    )
    _render_calibration_per_participant(report, out_dir / "calibration_per_participant.png")
    errors_80 = [row.abs_error_steps_min for row in primary_80.intervals]
    widths_80 = [row.width_steps_min for row in primary_80.intervals]
    builder.add(
        asset_id="calibration_per_participant",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "calibration_per_participant.png",
        source=(
            "results/deck_numbers.json#calibration.primary.targets[coverage_target=0.8].intervals"
        ),
        alt_text=(
            f"Per-participant 80% calibration panel for {primary_80.n_participants} "
            f"older adults, sorted by absolute error; errors range from "
            f"{min(errors_80):.2f} to {max(errors_80):.2f} steps per minute and "
            f"interval widths range from {min(widths_80):.2f} to {max(widths_80):.2f} "
            "steps per minute. Hit and miss labels are written on the participant rows."
        ),
        caption="80% 逐人誤差與區間寬度（依誤差排序）",
        n=primary_80.n_participants,
        units="steps/min",
        takeaway=(
            f"最大誤差 {max(errors_80):.2f} steps/min；區間寬度 "
            f"{min(widths_80):.2f}–{max(widths_80):.2f} steps/min；"
            "命中／未命中以文字標在列上。"
        ),
    )
    _render_calibration_tradeoff(report, out_dir / "calibration_tradeoff_80_90.png")
    primary_90 = report.calibration.primary.target(0.9)
    builder.add(
        asset_id="calibration_tradeoff_80_90",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "calibration_tradeoff_80_90.png",
        source="results/deck_numbers.json#calibration.primary.targets",
        alt_text=(
            f"Coverage and width trade-off for {primary_80.n_participants} older "
            f"adults: the 80% target covers {primary_80.coverage:.0%} with mean width "
            f"{primary_80.mean_width_steps_min:.2f} steps per minute; the 90% target "
            f"covers {primary_90.coverage:.0%} with mean width "
            f"{primary_90.mean_width_steps_min:.2f} steps per minute. "
            "Width error bars are bootstrap 95% confidence intervals; coverage "
            "error bars are Clopper-Pearson 95% confidence intervals."
        ),
        caption="80% 與 90% 的覆蓋率／寬度取捨（95% CI）",
        n=primary_80.n_participants,
        units="steps/min / percent",
        takeaway=(
            f"80% {primary_80.hits}/{primary_80.n_participants}、寬度 "
            f"{primary_80.mean_width_steps_min:.2f}；90% {primary_90.hits}/"
            f"{primary_90.n_participants}、寬度 "
            f"{primary_90.mean_width_steps_min:.2f} steps/min；兩者一起看。"
        ),
    )
    _render_weight_simplex_grid(report, out_dir / "weight_simplex_grid.png")
    selected = report.weights.full_sample_weights
    builder.add(
        asset_id="weight_simplex_grid",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "weight_simplex_grid.png",
        source="results/deck_numbers.json#weights.surface",
        alt_text=(
            f"Two-dimensional simplex scatter of {len(report.weights.surface)} "
            "five-percent grid weight triples for AlphaPose, Detectron, and OpenPose; "
            f"colour encodes mean absolute error, and the selected full-sample "
            f"weights are AlphaPose {selected.alphapose:.2f}, Detectron "
            f"{selected.detectron:.2f}, OpenPose {selected.openpose:.2f}, marked with "
            "a star and a text annotation."
        ),
        caption=(
            f"三模型權重單純形：{len(report.weights.surface)} 點格子搜尋誤差"
            "（steps/min，全樣本描述）"
        ),
        n=len(report.weights.surface),
        units="steps/min",
        takeaway=(
            f"全樣本選中 AlphaPose {selected.alphapose:.2f}／Detectron "
            f"{selected.detectron:.2f}／OpenPose {selected.openpose:.2f}；"
            "只用於描述，不用於樣本外評估。"
        ),
    )
    _render_weight_oof_comparison(report, out_dir / "weight_oof_comparison.png")
    oof = report.weights.oof
    detectron_mean = sum(point.detectron_abs_error_steps_min for point in oof) / len(oof)
    grid_mean = sum(point.grid_abs_error_steps_min for point in oof) / len(oof)
    genetic_mean = sum(point.genetic_abs_error_steps_min for point in oof) / len(oof)
    weight_decision = WEIGHT_DECISION_LABELS.get(
        report.weights.grid_vs_genetic.decision,
        report.weights.grid_vs_genetic.decision,
    )
    builder.add(
        asset_id="weight_oof_comparison",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "weight_oof_comparison.png",
        source="results/deck_numbers.json#weights.oof",
        alt_text=(
            f"Per-participant out-of-sample absolute cadence error for {len(oof)} "
            f"older adults across three methods: Detectron mean {detectron_mean:.2f}, "
            f"grid search mean {grid_mean:.2f}, and genetic algorithm mean "
            f"{genetic_mean:.2f} steps per minute. Detectron is unfitted and uses all "
            "88 clips; grid and the genetic algorithm use nested leave-one-out."
        ),
        caption="逐人樣本外誤差：Detectron、格子搜尋、基因演算法（steps/min）",
        n=len(oof),
        units="steps/min",
        takeaway=(
            f"平均 OOF：Detectron {detectron_mean:.2f}、格子 {grid_mean:.2f}、"
            f"GA {genetic_mean:.2f} steps/min；比較判定 "
            f"{weight_decision}，只作 exploratory secondary。"
        ),
    )

    _render_cover_camera_view(out_dir / "cover_camera_view.png")
    builder.add(
        asset_id="cover_camera_view",
        section="cover",
        asset_type="data_structure",
        path=out_dir / "cover_camera_view.png",
        source="src/gait_analysis/visuals.py#_render_cover_camera_view",
        alt_text=(
            "Abstract camera-view diagram with sagittal and frontal panels, a "
            "camera box, a walking-direction arrow, and a floor line; no person or "
            "participant media is shown."
        ),
        caption="相機視角示意圖：sagittal／frontal（abstract，無人物）",
    )

    _render_pipeline_diagram(out_dir / "pipeline_diagram.png")
    builder.add(
        asset_id="pipeline_diagram",
        section="background",
        asset_type="data_structure",
        path=out_dir / "pipeline_diagram.png",
        source="src/gait_analysis/visuals.py#_render_pipeline_diagram",
        alt_text=(
            "Nine-stage pipeline diagram from ingest and decode through pose, "
            "track, calibrate, segment, measure, quality, and report; each stage "
            "has a typed boundary."
        ),
        caption="九階段分析管線與 typed stage boundary",
    )
    _render_synthetic_skeleton(out_dir / "synthetic_skeleton.png")
    builder.add(
        asset_id="synthetic_skeleton",
        section="background",
        asset_type="synthetic_pose",
        path=out_dir / "synthetic_skeleton.png",
        source="src/gait_analysis/visuals.py#synthetic_skeleton_fixture",
        alt_text=(
            "Three synthetic stick-figure poses at heel strike, midstance, and "
            "toe-off; illustrative only, not a real participant or real pose dump."
        ),
        caption="Synthetic skeleton 動作相位示意（illustrative，非參與者資料）",
        synthetic=True,
        takeaway="同一個動作、不同模型會給出不同 cadence。",
    )
    _render_checklist(report, out_dir / "trust_checklist.png")
    builder.add(
        asset_id="trust_checklist",
        section="final_results",
        asset_type="data_structure",
        path=out_dir / "trust_checklist.png",
        source="results/deck_numbers.json#checklist",
        alt_text=_checklist_alt(report),
        caption=f"{len(report.checklist)} 個 trust checklist 條件、action 與 grade",
        takeaway="報告數字必須同時帶 quality flags、不確定性與適用邊界。",
    )
    _render_provenance(report, out_dir / "provenance_manifest.png")
    builder.add(
        asset_id="provenance_manifest",
        section="references",
        asset_type="data_structure",
        path=out_dir / "provenance_manifest.png",
        source="results/deck_numbers.json#provenance",
        alt_text=(
            f"Provenance panel with report run id, code commit, config hash, uv lock "
            f"hash, and truncated hashes for {len(report.provenance.artifacts)} "
            "canonical artefacts."
        ),
        caption="Run manifest 與 canonical artefact hashes（路徑 redact）",
        takeaway="每個結果都能回溯到 commit、config、model 與 input hash。",
    )

    registry = VisualRegistry(
        visuals_git_commit=visuals_git_commit,
        visuals_git_dirty=visuals_git_dirty,
        uv_lock_sha256=uv_lock_sha256,
        source_report_run_id=report.provenance.run_id,
        source_report_git_commit=report.provenance.code_commit,
        generated_at_utc=generated_at_utc,
        source_report_sha256=source_report_sha256,
        source_report_path=source_report_display,
        assets=tuple(builder.assets),
    )
    payload = visual_registry_to_payload(registry)
    expected_visual_ids = [
        visual_id for section in report.sections for visual_id in section.visual_ids
    ]
    expected_visual_sections = {
        visual_id: tuple(
            section.name for section in report.sections if visual_id in section.visual_ids
        )
        for visual_id in expected_visual_ids
    }
    validate_visual_registry(
        payload,
        repo_root=repo_root,
        require_clean=not allow_dirty,
        expected_source_run_id=report.provenance.run_id,
        expected_source_report_sha256=source_report_sha256,
        expected_source_report_path=source_report_path,
        expected_visual_ids=expected_visual_ids,
        expected_visual_sections=expected_visual_sections,
        asset_root=out_dir,
    )
    return registry


def _asset_payload(asset: VisualAsset) -> dict[str, Any]:
    return {
        "id": asset.id,
        "section": asset.section,
        "type": asset.type,
        "source": asset.source,
        "license": asset.license,
        "sha256": asset.sha256,
        "alt_text": asset.alt_text,
        "synthetic": asset.synthetic,
        "path": asset.path,
        "caption": asset.caption,
        "n": asset.n,
        "units": asset.units,
        "takeaway": asset.takeaway,
        "width_px": asset.width_px,
        "height_px": asset.height_px,
        "contains_identifiable_media": asset.contains_identifiable_media,
    }


def validate_visual_assets(
    registry: VisualRegistry,
    *,
    repo_root: Path,
    asset_root: Path,
) -> None:
    """Validate typed registry assets with the same rules as the JSON payload."""

    seen: set[str] = set()
    for asset in registry.assets:
        _validate_asset(
            _asset_payload(asset),
            repo_root=repo_root,
            asset_root=asset_root,
            seen_ids=seen,
        )


def visual_registry_to_payload(registry: VisualRegistry) -> dict[str, Any]:
    return {
        "visuals_git_commit": registry.visuals_git_commit,
        "visuals_git_dirty": registry.visuals_git_dirty,
        "uv_lock_sha256": registry.uv_lock_sha256,
        "source_report_run_id": registry.source_report_run_id,
        "source_report_git_commit": registry.source_report_git_commit,
        "generated_at_utc": registry.generated_at_utc,
        "source_report_sha256": registry.source_report_sha256,
        "source_report_path": registry.source_report_path,
        "assets": [_asset_payload(asset) for asset in registry.assets],
    }


def validate_visual_registry(
    payload: Any,
    *,
    repo_root: Path,
    asset_root: Path,
    expected_source_run_id: str | None = None,
    expected_source_report_sha256: str | None = None,
    expected_source_report_path: str | Path | None = None,
    expected_visual_ids: Sequence[str] | None = None,
    expected_visual_sections: Mapping[str, Sequence[str]] | None = None,
    require_clean: bool = True,
) -> None:
    """Fail when a visual asset is missing, unsafe, or not traceable."""

    if not isinstance(payload, dict):
        raise StageError("visuals", "visual registry is not an object")
    required = (
        "visuals_git_commit",
        "visuals_git_dirty",
        "uv_lock_sha256",
        "source_report_run_id",
        "source_report_git_commit",
        "generated_at_utc",
        "source_report_sha256",
        "source_report_path",
        "assets",
    )
    for key in required:
        if key not in payload:
            raise StageError("visuals", f"visual registry is missing {key}")
    if not _non_empty_str(payload["visuals_git_commit"]):
        raise StageError("visuals", "visual registry has no visuals_git_commit")
    if require_clean and payload["visuals_git_dirty"] is not False:
        raise StageError("visuals", "visual registry was produced from a dirty tree")
    if not _non_empty_str(payload["uv_lock_sha256"]):
        raise StageError("visuals", "visual registry has no uv_lock_sha256")
    if not _non_empty_str(payload["source_report_run_id"]):
        raise StageError("visuals", "visual registry has no source_report_run_id")
    if not _non_empty_str(payload["source_report_git_commit"]):
        raise StageError("visuals", "visual registry has no source_report_git_commit")
    if not _non_empty_str(payload["generated_at_utc"]):
        raise StageError("visuals", "visual registry has no generated_at_utc")
    if (
        expected_source_run_id is not None
        and payload["source_report_run_id"] != expected_source_run_id
    ):
        raise StageError("visuals", "visual registry run_id does not match the report")
    source_report_sha256 = payload.get("source_report_sha256")
    if not _non_empty_str(source_report_sha256):
        raise StageError("visuals", "visual registry has no source report hash")
    if (
        expected_source_report_sha256 is not None
        and source_report_sha256 != expected_source_report_sha256
    ):
        raise StageError("visuals", "visual registry source report hash does not match")
    _validate_source_report_path(
        payload,
        repo_root=repo_root,
        expected_source_report_path=expected_source_report_path,
    )
    assets = payload["assets"]
    if not isinstance(assets, list) or not assets:
        raise StageError("visuals", "visual registry has no assets")
    seen_ids: set[str] = set()
    sections: set[str] = set()
    for asset in assets:
        _validate_asset(
            asset,
            repo_root=repo_root,
            asset_root=asset_root,
            seen_ids=seen_ids,
        )
        sections.add(str(asset["section"]))
    # An asset owns one primary section but may be reused by other deck
    # sections, so coverage is checked against the report's usage when the
    # caller knows it and falls back to the registry's own sections otherwise.
    covered = set(sections)
    if expected_visual_sections is not None:
        for allowed_sections in expected_visual_sections.values():
            covered.update(allowed_sections)
    missing = [section for section in CONTENT_SECTIONS if section not in covered]
    if missing:
        raise StageError("visuals", f"content sections without a visual: {', '.join(missing)}")
    expected_ids = set(expected_visual_ids or ())
    if expected_visual_sections is not None:
        expected_ids.update(expected_visual_sections)
    missing_ids = sorted(expected_ids - seen_ids)
    if missing_ids:
        raise StageError(
            "visuals",
            f"report references unknown visual assets: {', '.join(missing_ids)}",
        )
    if expected_visual_sections is not None:
        by_id = {str(asset["id"]): asset for asset in assets}
        for visual_id, allowed_sections in expected_visual_sections.items():
            asset = by_id[visual_id]
            if asset["section"] not in allowed_sections:
                raise StageError(
                    "visuals",
                    f"visual asset {visual_id} is in section {asset['section']}, "
                    f"expected one of: {', '.join(allowed_sections)}",
                )


def report_visual_expectations(
    report: ReportData,
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Derive the registry ids and allowed sections from the report sections."""

    ordered = tuple(
        dict.fromkeys(visual_id for section in report.sections for visual_id in section.visual_ids)
    )
    sections = {
        visual_id: tuple(
            section.name for section in report.sections if visual_id in section.visual_ids
        )
        for visual_id in ordered
    }
    return ordered, sections


def validate_registry_for_report(
    payload: Mapping[str, Any],
    report: ReportData,
    *,
    repo_root: Path,
    asset_root: Path,
    source_report_path: str | Path | None = None,
    source_report_sha256: str | None = None,
    require_clean: bool = True,
) -> None:
    """Validate a registry against the visual ids that a typed report references."""

    expected_ids, expected_sections = report_visual_expectations(report)
    validate_visual_registry(
        payload,
        repo_root=repo_root,
        require_clean=require_clean,
        asset_root=asset_root,
        expected_source_run_id=report.provenance.run_id,
        expected_source_report_sha256=source_report_sha256,
        expected_source_report_path=source_report_path,
        expected_visual_ids=expected_ids,
        expected_visual_sections=expected_sections,
    )


def _non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_source_report_path(
    payload: dict[str, Any],
    *,
    repo_root: Path,
    expected_source_report_path: str | Path | None,
) -> None:
    recorded = payload.get("source_report_path")
    if recorded is None:
        if expected_source_report_path is not None:
            raise StageError("visuals", "visual registry is missing source_report_path")
        return
    if not _non_empty_str(recorded):
        raise StageError("visuals", "visual registry has an empty source_report_path")
    path = repo_root / recorded
    try:
        path.resolve().relative_to(repo_root.resolve())
    except ValueError as exc:
        raise StageError("visuals", "source report path is outside the repository") from exc
    if not path.is_file():
        raise StageError("visuals", f"source report file is missing: {recorded}")
    if _sha256(path) != payload["source_report_sha256"]:
        raise StageError("visuals", "source report hash does not match the recorded file")
    if expected_source_report_path is not None:
        expected = _display_path(Path(expected_source_report_path), repo_root)
        if _display_path(path, repo_root) != expected:
            raise StageError("visuals", "source report path does not match the expected report")


def _validate_asset(
    asset: Any,
    *,
    repo_root: Path,
    asset_root: Path,
    seen_ids: set[str],
) -> None:
    if not isinstance(asset, dict):
        raise StageError("visuals", "visual asset is not an object")
    missing = [key for key in REQUIRED_ASSET_KEYS if key not in asset]
    if missing:
        raise StageError("visuals", f"visual asset is missing fields: {', '.join(missing)}")
    for key in ("id", "section", "type", "source", "license", "path", "caption", "alt_text"):
        if not _non_empty_str(asset[key]):
            raise StageError("visuals", f"visual asset has a non-string or empty {key}")
    asset_id = asset["id"]
    if asset_id in seen_ids:
        raise StageError("visuals", f"visual asset id is duplicated: {asset_id}")
    seen_ids.add(asset_id)
    if asset["section"] not in SECTION_ORDER:
        raise StageError("visuals", f"visual asset {asset_id} has an unknown section")
    if asset["type"] not in ASSET_TYPES:
        raise StageError("visuals", f"visual asset {asset_id} has an unknown type")
    if asset["license"] not in ALLOWED_LICENSES:
        raise StageError("visuals", f"visual asset {asset_id} has an unknown license")
    if not isinstance(asset["synthetic"], bool):
        raise StageError("visuals", f"visual asset {asset_id} has a non-boolean synthetic flag")
    if asset["contains_identifiable_media"] is not False:
        raise StageError("visuals", f"visual asset {asset_id} may contain identifiable media")
    alt_text = asset["alt_text"].strip()
    if len(alt_text) < MIN_ALT_LENGTH:
        raise StageError("visuals", f"visual asset {asset_id} has empty or generic alt text")
    if not _non_empty_str(asset["caption"]):
        raise StageError("visuals", f"visual asset {asset_id} has no caption")
    if asset["synthetic"] and "illustrative" not in (alt_text + asset["caption"]).lower():
        raise StageError("visuals", f"synthetic asset {asset_id} is not marked illustrative")
    if asset["type"] == "data_chart":
        if not isinstance(asset["n"], int) or isinstance(asset["n"], bool) or asset["n"] < 1:
            raise StageError("visuals", f"data chart {asset_id} has no positive n")
        if not _non_empty_str(asset["units"]):
            raise StageError("visuals", f"data chart {asset_id} has no units")
        if not _non_empty_str(asset["takeaway"]):
            raise StageError("visuals", f"data chart {asset_id} has no text takeaway")
    elif asset["n"] is not None or _non_empty_str(asset["units"]):
        raise StageError(
            "visuals",
            f"non-data visual {asset_id} must not claim a sample size or units",
        )
    if not _non_empty_str(asset["sha256"]):
        raise StageError("visuals", f"visual asset {asset_id} has no SHA256")
    path = repo_root / asset["path"]
    try:
        relative = path.resolve().relative_to(repo_root.resolve())
    except ValueError as exc:
        raise StageError("visuals", f"visual asset {asset_id} is outside the repository") from exc
    if relative.parts and relative.parts[0] in {"data", "outputs", "runs"}:
        raise StageError(
            "visuals",
            f"visual asset {asset_id} is under a sensitive data directory",
        )
    try:
        path.resolve().relative_to(Path(asset_root).resolve())
    except ValueError as exc:
        raise StageError(
            "visuals",
            f"visual asset {asset_id} is outside the asset output directory",
        ) from exc
    if not path.is_file():
        raise StageError("visuals", f"visual asset file is missing: {asset['path']}")
    if path.stat().st_size < MIN_BYTES:
        raise StageError("visuals", f"visual asset file is too small: {asset['path']}")
    if path.read_bytes()[:8] != b"\x89PNG\r\n\x1a\n":
        raise StageError("visuals", f"visual asset is not a PNG: {asset['path']}")
    width, height = _png_size(path)
    if width < MIN_WIDTH_PX or height < MIN_HEIGHT_PX:
        raise StageError(
            "visuals",
            f"visual asset {asset_id} is too small: {width}x{height}",
        )
    if (
        not isinstance(asset["width_px"], int)
        or isinstance(asset["width_px"], bool)
        or not isinstance(asset["height_px"], int)
        or isinstance(asset["height_px"], bool)
    ):
        raise StageError("visuals", f"visual asset {asset_id} has non-integer dimensions")
    if asset["width_px"] != width or asset["height_px"] != height:
        raise StageError("visuals", f"visual asset {asset_id} has stale dimensions")
    if asset["sha256"] != _sha256(path):
        raise StageError("visuals", f"visual asset {asset_id} has a stale SHA256")


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Noto Sans CJK TC", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def _new_fig(height: float = FIGURE_SIZE[1]) -> tuple[Any, Any]:
    _style()
    return plt.subplots(figsize=(FIGURE_SIZE[0], height), dpi=DPI)


def _save(
    fig: Any,
    path: Path,
    *,
    tight: bool = True,
    left: float = 0.02,
    right: float = 0.98,
    top: float = 0.90,
    bottom: float = 0.04,
) -> None:
    if tight:
        fig.tight_layout()
    else:
        fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    fig.savefig(path, dpi=DPI, metadata={"Software": "gait-analysis visuals"})
    plt.close(fig)


def _render_mae_dot(report: ReportData, path: Path) -> None:
    rows = sorted(report.methods, key=lambda row: row.mae_steps_min)
    fig, ax = _new_fig()
    y = np.arange(len(rows))
    for index, row in enumerate(rows):
        if row.ci_low_steps_min is not None and row.ci_high_steps_min is not None:
            ax.hlines(
                index,
                row.ci_low_steps_min,
                row.ci_high_steps_min,
                color="#4c78a8",
                linewidth=2,
            )
    ax.scatter(
        [row.mae_steps_min for row in rows],
        y,
        color="#1f4e79",
        s=48,
        zorder=3,
    )
    ax.set_yticks(y, [f"{row.method} · {row.label}" for row in rows])
    ax.set_xlabel("MAE（steps/min）")
    ax.set_title("各方法步頻誤差與 95% CI")
    threshold = _gate(report.gates, "G1").threshold
    ax.axvline(threshold, color="#c44e52", linestyle="--", linewidth=1)
    ax.text(
        threshold,
        len(rows) - 0.4,
        f" 整體精度門檻 {threshold:g} steps/min（P2，完整覆蓋）",
        color="#c44e52",
        va="top",
    )
    ax.set_xlim(left=0)
    _save(fig, path)


def _render_model_disagreement(report: ReportData, path: Path) -> None:
    clip = report.representative_clip
    if clip is None:
        raise StageError("visuals", "report has no representative clip")
    values = list(clip.cadence_steps_min)
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(values), 1)))
    fig, ax = _new_fig()
    x = np.arange(len(values))
    ax.bar(x, values, color=colors[: len(values)], width=0.6)
    ax.axhline(
        clip.reference_cadence_steps_min,
        color="#c44e52",
        linestyle="--",
        linewidth=1.4,
        label=f"reference {clip.reference_cadence_steps_min:.2f}",
    )
    for index, value in enumerate(values):
        ax.text(index, value + 2.0, f"{value:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x, clip.models)
    ax.set_ylabel("Cadence（steps/min）")
    ax.set_title(f"同一 clip 的模型分歧（range {clip.cadence_range_steps_min:.2f} steps/min）")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    _save(fig, path)


def _render_subject_errors(report: ReportData, path: Path) -> None:
    row = _method(report.methods, "P2")
    errors = sorted(row.subject_errors, key=lambda item: item.abs_error_steps_min)
    fig, ax = _new_fig()
    y = np.arange(len(errors))
    ax.hlines(y, 0, [item.abs_error_steps_min for item in errors], color="#9ecae1")
    ax.scatter([item.abs_error_steps_min for item in errors], y, color="#1f4e79", s=40)
    ax.set_yticks(y, [item.participant_id for item in errors])
    ax.set_xlabel("絕對誤差（steps/min）")
    ax.set_title("P2 每位受試者的步頻誤差")
    ax.axvline(row.mae_steps_min, color="#c44e52", linestyle="--", linewidth=1)
    ax.text(row.mae_steps_min, len(errors) - 0.4, " MAE", color="#c44e52", va="top")
    ax.set_xlim(left=0)
    _save(fig, path)


def _render_calibration_bins(report: ReportData, path: Path) -> None:
    bins = report.reliability.bins
    x = np.arange(len(bins))
    medians = [item.abs_error_median_steps_min for item in bins]
    lows = [item.abs_error_median_steps_min - item.abs_error_q1_steps_min for item in bins]
    highs = [item.abs_error_q3_steps_min - item.abs_error_median_steps_min for item in bins]
    fig, ax = _new_fig()
    ax.errorbar(
        x,
        medians,
        yerr=[lows, highs],
        fmt="o",
        color="#1f4e79",
        ecolor="#9ecae1",
        capsize=4,
    )
    ax.set_xticks(x, [f"bin {item.bin_index}\nn={item.n}" for item in bins])
    ax.set_xlabel("Predicted sigma 分箱")
    ax.set_ylabel("絕對誤差中位數與 IQR（steps/min）")
    ax.set_title("Reliability calibration bins")
    _save(fig, path)


def _render_reliability_ranking(report: ReportData, path: Path) -> None:
    points = report.reliability.points
    if not points:
        raise StageError("visuals", "reliability ranking needs per-prediction rows")
    sigma = np.asarray([item.sigma_hat_steps_min for item in points], dtype=float)
    errors = np.asarray([item.abs_error_steps_min for item in points], dtype=float)
    sigma_rank = _percentile_ranks(sigma)
    error_rank = _percentile_ranks(errors)
    models = sorted({item.model for item in points})
    colors = {
        model: color
        for model, color in zip(
            models,
            plt.cm.tab10(np.linspace(0, 1, max(len(models), 1))),
            strict=False,
        )
    }
    fig, ax = _new_fig()
    for model in models:
        mask = np.asarray([item.model == model for item in points])
        ax.scatter(
            sigma_rank[mask],
            error_rank[mask],
            s=14,
            alpha=0.55,
            color=colors[model],
            label=model,
        )
    ax.plot([0, 1], [0, 1], color="#7f7f7f", linestyle="--", linewidth=1)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Sigma-hat 排名百分位（低→高）")
    ax.set_ylabel("絕對誤差排名百分位（低→高）")
    ax.set_title(
        f"Reliability ranking（overall ρ={report.reliability.overall_spearman:.3f}、"
        f"within ρ={report.reliability.within_subject_spearman:.3f}）"
    )
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    _save(fig, path)


def _percentile_ranks(values: np.ndarray) -> np.ndarray:
    if values.size < 2:
        return np.zeros(values.size, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    sorted_values = values[order]
    start = 0
    while start < values.size:
        end = start + 1
        while end < values.size and sorted_values[end] == sorted_values[start]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2
        start = end
    return ranks / (values.size - 1)


def _render_coverage_curve(report: ReportData, path: Path) -> None:
    points = sorted(report.coverage.points, key=lambda item: item.coverage)
    fig, ax = _new_fig()
    ax.plot(
        [item.coverage for item in points],
        [item.p2_mae_steps_min for item in points],
        color="#1f4e79",
        marker="o",
        linewidth=1.6,
    )
    for item in points:
        label = item.kind.replace("_", " ")
        ax.annotate(
            f"{label}\n{item.n_clips}",
            (item.coverage, item.p2_mae_steps_min),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=7,
        )
    ax.axvline(report.coverage.target, color="#c44e52", linestyle="--", linewidth=1)
    ax.text(report.coverage.target, ax.get_ylim()[1], " target", color="#c44e52", va="top")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("P2 MAE（steps/min）")
    ax.set_title("Coverage 與誤差的取捨")
    ax.set_xlim(0.1, 1.05)
    _save(fig, path)


def _render_agreement_scatter(report: ReportData, path: Path) -> None:
    if report.agreement is None:
        return
    points = report.agreement.points
    fig, ax = _new_fig()
    normal = [item for item in points if not item.common_mode_risk]
    risky = [item for item in points if item.common_mode_risk]
    ax.scatter(
        [item.cadence_range_steps_min for item in normal],
        [item.max_abs_error_steps_min for item in normal],
        color="#4c78a8",
        s=28,
        alpha=0.7,
        label="heuristic risk = false",
    )
    ax.scatter(
        [item.cadence_range_steps_min for item in risky],
        [item.max_abs_error_steps_min for item in risky],
        color="#e39f3b",
        s=34,
        alpha=0.9,
        label="heuristic risk = true",
    )
    failures = [item for item in points if item.common_mode_failure]
    if failures:
        ax.scatter(
            [item.cadence_range_steps_min for item in failures],
            [item.max_abs_error_steps_min for item in failures],
            marker="*",
            color="#c44e52",
            s=180,
            label="common-mode failure",
        )
    ax.set_xlabel("三個模型的 cadence range（steps/min）")
    ax.set_ylabel("最大絕對誤差（steps/min）")
    ax.set_title(
        "Agreement vs error（n="
        f"{report.agreement.n_clips}；ρ={report.agreement.overall_spearman:.2f}）"
    )
    ax.legend(frameon=False, fontsize=8)
    _save(fig, path)


def _render_transport_dumbbell(report: ReportData, path: Path) -> None:
    participants = sorted(
        report.transport.participants,
        key=lambda item: item.delta_mae_steps_min,
    )
    fig, ax = _new_fig()
    y = np.arange(len(participants))
    for index, item in enumerate(participants):
        ax.plot(
            [item.same_camera_mae_steps_min, item.cross_camera_mae_steps_min],
            [index, index],
            color="#b0b0b0",
            linewidth=2,
            zorder=1,
        )
    ax.scatter(
        [item.same_camera_mae_steps_min for item in participants],
        y - 0.13,
        color="#4c78a8",
        s=36,
        label="same camera",
        zorder=3,
    )
    ax.scatter(
        [item.cross_camera_mae_steps_min for item in participants],
        y + 0.13,
        color="#e39f3b",
        s=36,
        label="cross camera",
        zorder=3,
    )
    ax.set_yticks(y, [item.participant_id for item in participants])
    ax.set_xlabel("MAE（steps/min）")
    ax.set_title("Transport：same-camera vs cross-camera（participant-level）")
    ax.legend(frameon=False)
    ax.set_xlim(left=0)
    _save(fig, path)


def _render_readiness_matrix(report: ReportData, path: Path) -> None:
    headers = ("Dataset", "Pose models", "Source RGB", "Reference", "Full scheme")
    rows = [
        (
            item.dataset,
            item.models,
            item.source_rgb,
            item.reference,
            item.full_scheme_testable,
        )
        for item in report.readiness
    ]
    wrapped = [tuple(_wrap(cell, 34) for cell in row) for row in rows]
    fig, ax = _new_fig()
    ax.axis("off")
    table = ax.table(
        cellText=wrapped,
        colLabels=headers,
        cellLoc="left",
        colLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1.0, 2.4)
    for (row, _column), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if row == 0:
            cell.set_facecolor("#1f4e79")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#f4f7fa")
    ax.set_title("Dataset readiness：能否測完整 scheme", pad=18)
    if report.readiness:
        source = report.readiness[0]
        fig.text(
            0.5,
            0.02,
            f"Source: {source.source} {source.source_anchor} · sha256 {source.source_sha256[:12]}…",
            ha="center",
            fontsize=7,
            color="#555555",
        )
    _save(fig, path)


def _render_cover_camera_view(path: Path) -> None:
    fig, ax = _new_fig()
    ax.set_axis_off()
    panels = (
        (0.05, "Sagittal view", "camera 在側面；看 stride、step length"),
        (0.52, "Frontal view", "camera 在正面；看 step width、lateral sway"),
    )
    for x, title, detail in panels:
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.22),
                0.43,
                0.58,
                boxstyle="round,pad=0.012,rounding_size=0.02",
                linewidth=1,
                edgecolor="#4c78a8",
                facecolor="#eef3f8",
                transform=ax.transAxes,
            )
        )
        ax.text(
            x + 0.02,
            0.74,
            title,
            fontsize=13,
            weight="bold",
            color="#1f4e79",
            transform=ax.transAxes,
        )
        ax.text(
            x + 0.02,
            0.28,
            detail,
            fontsize=9.5,
            color="#333333",
            transform=ax.transAxes,
        )
        ax.plot(
            [x + 0.06, x + 0.37],
            [0.42, 0.42],
            color="#7f7f7f",
            linewidth=2,
            transform=ax.transAxes,
        )
        ax.add_patch(
            FancyArrowPatch(
                (x + 0.06, 0.47),
                (x + 0.37, 0.47),
                arrowstyle="-|>",
                mutation_scale=12,
                color="#1f4e79",
                transform=ax.transAxes,
            )
        )
        ax.text(
            x + 0.21,
            0.50,
            "walking direction",
            fontsize=8,
            ha="center",
            transform=ax.transAxes,
        )
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.15, 0.60),
                0.10,
                0.07,
                boxstyle="round,pad=0.004,rounding_size=0.01",
                linewidth=1,
                edgecolor="#c44e52",
                facecolor="white",
                transform=ax.transAxes,
            )
        )
        ax.text(
            x + 0.20,
            0.575,
            "camera",
            fontsize=8,
            ha="center",
            color="#c44e52",
            transform=ax.transAxes,
        )
    ax.set_title("相機視角示意圖（abstract，無人物）", pad=10)
    _save(fig, path, tight=False)


def _render_pipeline_diagram(path: Path) -> None:
    stages = (
        ("1 Ingest", "recording metadata、consent、view、fps"),
        ("2 Decode", "timestamp mapping；不假設固定 frame timing"),
        ("3 Pose", "per-frame keypoints、confidence、model version"),
        ("4 Track", "stable person tracks；ambiguous track 要 flag"),
        ("5 Calibrate", "pixel→metre，或宣告 normalized units"),
        ("6 Segment", "gait events／cycles；記錄方法與參數"),
        ("7 Measure", "spatiotemporal／kinematic 參數與單位"),
        ("8 Quality", "confidence、occlusion、coverage、fps、calibration flags"),
        ("9 Report", "人類可讀摘要；不得隱藏 quality flags"),
    )
    fig, ax = _new_fig()
    ax.set_axis_off()
    y = 0.855
    height = 0.075
    for index, (title, detail) in enumerate(stages):
        box = FancyBboxPatch(
            (0.08, y),
            0.84,
            height,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            linewidth=1,
            edgecolor="#4c78a8",
            facecolor="#eef3f8" if index % 2 == 0 else "white",
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(0.11, y + height / 2, title, fontsize=10.5, weight="bold", va="center")
        ax.text(0.31, y + height / 2, detail, fontsize=9, va="center", color="#333333")
        if index < len(stages) - 1:
            ax.annotate(
                "",
                xy=(0.5, y - 0.006),
                xytext=(0.5, y + 0.002),
                arrowprops={"arrowstyle": "-|>", "color": "#7f7f7f", "lw": 1},
                xycoords=ax.transAxes,
            )
        y -= height + 0.021
    ax.set_title("九階段分析管線與 typed stage boundary", pad=10)
    _save(fig, path)


def synthetic_skeleton_fixture(phase_index: int) -> np.ndarray:
    """Return a deterministic 14-joint synthetic pose for one gait phase.

    The coordinates are normalized image coordinates from a hand-built fixture,
    not a real participant skeleton. They exist only to illustrate the pose
    schema and gait phases.
    """

    if phase_index not in (0, 1, 2):
        raise StageError("visuals", "synthetic skeleton phase must be 0, 1, or 2")
    swing = (0.0, 1.0, -0.7)[phase_index]
    return np.array(
        [
            [0.50, 0.94],
            [0.50, 0.70],
            [0.42, 0.66],
            [0.38, 0.50],
            [0.34 + 0.03 * swing, 0.36],
            [0.58, 0.66],
            [0.62, 0.50],
            [0.66 - 0.03 * swing, 0.36],
            [0.46, 0.46],
            [0.44 + 0.04 * swing, 0.26],
            [0.42 + 0.08 * swing, 0.06],
            [0.54, 0.46],
            [0.58 - 0.04 * swing, 0.26],
            [0.62 - 0.08 * swing, 0.06],
        ]
    )


def _render_synthetic_skeleton(path: Path) -> None:
    _style()
    fig, axes = plt.subplots(1, 3, figsize=FIGURE_SIZE, dpi=DPI)
    phases = ("heel strike", "midstance", "toe-off")
    bones = (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (1, 5),
        (5, 6),
        (6, 7),
        (1, 8),
        (8, 9),
        (9, 10),
        (1, 11),
        (8, 11),
        (11, 12),
        (12, 13),
    )
    for index, (ax, phase) in enumerate(zip(axes, phases, strict=True)):
        joints = synthetic_skeleton_fixture(index)
        for start, end in bones:
            ax.plot(
                [joints[start, 0], joints[end, 0]],
                [joints[start, 1], joints[end, 1]],
                color="#1f4e79",
                linewidth=3,
                solid_capstyle="round",
            )
        ax.scatter(joints[:, 0], joints[:, 1], color="#c44e52", s=20, zorder=3)
        ax.set_xlim(0.2, 0.8)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(phase, fontsize=11)
    fig.suptitle("Synthetic pose phases（illustrative，非參與者資料）", fontsize=14)
    fig.subplots_adjust(top=0.84)
    _save(fig, path)


def _render_checklist(report: ReportData, path: Path) -> None:
    colors = {"report": "#2e7d32", "caution": "#b26a00", "stop": "#b3261e"}
    rows = [(item.item, item.action, item.grade) for item in report.checklist]
    fig, ax = _new_fig(height=5.8)
    ax.axis("off")
    table = ax.table(
        cellText=[tuple(_wrap(cell, 38) for cell in row) for row in rows],
        colLabels=("Condition", "Action", "Grade"),
        cellLoc="left",
        colLoc="left",
        loc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 2.6)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d0d0")
        if row == 0:
            cell.set_facecolor("#1f4e79")
            cell.set_text_props(color="white", weight="bold")
        else:
            action = rows[row - 1][1]
            if column == 1:
                cell.set_text_props(color=colors.get(action, "#333333"), weight="bold")
    ax.set_title(f"Trust checklist：{len(report.checklist)} 個條件與 action", pad=18)
    _save(fig, path)


def _render_provenance(report: ReportData, path: Path) -> None:
    provenance = report.provenance
    lines = [
        f"report run_id     {provenance.run_id}",
        f"code commit       {provenance.code_commit}",
        f"config sha256     {provenance.config_sha256[:24]}…",
        f"uv.lock sha256    {provenance.uv_lock_sha256[:24]}…",
        f"generated         {provenance.generated_at_utc}",
        "",
        "canonical artefacts",
    ]
    for ref in provenance.artifacts:
        lines.append(f"  {ref.artifact:<18} {str(ref.sha256)[:20]}…")
    _text_panel(
        path,
        title="Provenance：report run 與 canonical artefacts",
        body="\n".join(lines),
        footer="路徑已遮蔽；完整 hash 見彙總報告資料與 provenance 紀錄。",
        mono=True,
        small=True,
    )


def _render_three_act_map(path: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 6.0)
    ax.axis("off")
    acts = (
        (0.35, "第一幕｜初步做法與發現", "三個模型與融合\n排名與不確定性\n可靠度排序"),
        (4.30, "第二幕｜診斷", "覆蓋率不足\n共同失效\n跨相機邊界"),
        (8.25, "第三幕｜調整後的做法與結果", "受試者層級校準\n80% 區間與寬度\n權重探索"),
    )
    width = 3.4
    for x, title, body in acts:
        ax.add_patch(
            FancyBboxPatch(
                (x, 2.25),
                width,
                2.75,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor="#eef4fa",
                edgecolor="#1f4e79",
                linewidth=1.4,
            )
        )
        ax.text(
            x + width / 2,
            4.62,
            title,
            ha="center",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color="#1f4e79",
        )
        ax.text(
            x + width / 2,
            3.35,
            body,
            ha="center",
            va="center",
            fontsize=10,
            color="#222222",
            linespacing=1.6,
        )
    for start in (3.82, 7.77):
        ax.add_patch(
            FancyArrowPatch(
                (start, 3.62),
                (start + 0.40, 3.62),
                arrowstyle="-|>",
                mutation_scale=18,
                linewidth=1.4,
                color="#1f4e79",
            )
        )
    ax.text(
        6.0,
        1.22,
        "每一幕的判定規則事先寫好；結果不如預期也照實報告。",
        ha="center",
        va="center",
        fontsize=10,
        color="#444444",
    )
    ax.set_title("三幕研究設計：從初步發現到可信邊界", fontsize=15, pad=6)
    fig.text(
        0.01,
        0.02,
        "Illustrative（非參與者資料）；僅描述研究流程，不含個別參與者影像或 pose dump。",
        fontsize=8,
        color="#666666",
    )
    _save(fig, path)


def _render_calibration_loo_diagram(path: Path, n_participants: int) -> None:
    _style()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 6.0)
    ax.axis("off")
    gap = 0.18
    box_width = min(0.85, (11.0 - gap * (n_participants - 1)) / n_participants)
    start_x = 0.5
    held_out = min(3, n_participants - 1)
    for index in range(n_participants):
        x = start_x + index * (box_width + gap)
        is_held_out = index == held_out
        ax.add_patch(
            FancyBboxPatch(
                (x, 4.0),
                box_width,
                0.82,
                boxstyle="round,pad=0.02,rounding_size=0.08",
                facecolor="#ffffff" if is_held_out else "#eef4fa",
                edgecolor="#1f4e79",
                linewidth=2.4 if is_held_out else 1.0,
                hatch="///" if is_held_out else None,
            )
        )
        ax.text(
            x + box_width / 2,
            4.41,
            str(index + 1),
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold" if is_held_out else "normal",
            color="#1f4e79",
        )
    held_x = start_x + held_out * (box_width + gap) + box_width / 2
    ax.annotate(
        "留出（held out）",
        xy=(held_x, 4.86),
        xytext=(held_x, 5.35),
        ha="center",
        fontsize=9.5,
        color="#c44e52",
        arrowprops={"arrowstyle": "-", "color": "#c44e52", "linewidth": 1.0},
    )
    ax.text(
        0.5,
        5.72,
        f"{n_participants} 位受試者輪流當考官：每個人當一次留出者。",
        ha="left",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#1f4e79",
    )
    last_x = start_x + (n_participants - 1) * (box_width + gap) + box_width
    ax.annotate(
        "",
        xy=(start_x, 3.55),
        xytext=(last_x, 3.55),
        arrowprops={"arrowstyle": "<->", "color": "#7f7f7f", "linewidth": 1.2},
    )
    ax.text(
        6.0,
        3.12,
        "其餘受試者的留一殘差 → 決定區間寬度",
        ha="center",
        va="center",
        fontsize=10.5,
        color="#444444",
    )
    ax.add_patch(
        FancyArrowPatch(
            (6.0, 2.78),
            (6.0, 2.18),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.4,
            color="#1f4e79",
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (1.5, 1.10),
            9.0,
            1.02,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor="#ffffff",
            edgecolor="#1f4e79",
            linewidth=1.3,
        )
    )
    ax.text(
        6.0,
        1.61,
        "套用到留出者：點估計 ± 寬度 → 檢查是否覆蓋參考步頻",
        ha="center",
        va="center",
        fontsize=11,
        color="#1f4e79",
    )
    fig.text(
        0.01,
        0.02,
        "Illustrative（非參與者資料）；示意留一受試者 split conformal 校準，不含真實個體骨架。",
        fontsize=8,
        color="#666666",
    )
    _save(fig, path)


def _render_calibration_intervals_80(report: ReportData, path: Path) -> None:
    target = report.calibration.primary.target(0.8)
    rows = sorted(target.intervals, key=lambda item: item.estimated_cadence_steps_min)
    y = np.arange(len(rows))
    fig, ax = _new_fig()
    for index, row in enumerate(rows):
        ax.hlines(
            index,
            row.low_steps_min,
            row.high_steps_min,
            color="#9ecae1" if row.covered else "#bdbdbd",
            linewidth=4.0,
            zorder=1,
        )
        ax.scatter(
            row.estimated_cadence_steps_min,
            index,
            marker="o" if row.covered else "s",
            facecolor="#1f4e79" if row.covered else "white",
            edgecolor="#1f4e79",
            s=52,
            zorder=3,
        )
        ax.scatter(
            row.reference_cadence_steps_min,
            index,
            marker="D",
            color="#c44e52",
            s=34,
            zorder=4,
        )
        ax.text(
            row.high_steps_min + 0.15,
            index,
            "命中" if row.covered else "未命中",
            va="center",
            fontsize=8,
            color="#2e7d32" if row.covered else "#b26a00",
        )
    ax.set_yticks(y, [row.participant_id for row in rows])
    ax.set_xlabel("步頻（steps/min）")
    ax.set_ylabel("受試者")
    ax.set_title(
        "80% 區間："
        f"{target.hits}/{target.n_participants} 命中；平均寬度 "
        f"{target.mean_width_steps_min:.2f} steps/min"
    )
    lows = [row.low_steps_min for row in rows] + [row.reference_cadence_steps_min for row in rows]
    highs = [row.high_steps_min for row in rows] + [row.reference_cadence_steps_min for row in rows]
    ax.set_xlim(min(lows) - 0.5, max(highs) + 2.2)
    handles = (
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor="#1f4e79",
            markeredgecolor="#1f4e79",
            label="點估計（命中）",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="#1f4e79",
            label="點估計（未命中）",
        ),
        Line2D(
            [0],
            [0],
            marker="D",
            linestyle="none",
            color="#c44e52",
            label="Xsens 參考值",
        ),
    )
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.5,
        0.02,
        (
            f"n={target.n_participants}；橫線為 80% 區間，菱形為參考值；"
            "命中／未命中以文字標示，不只靠顏色。"
        ),
        ha="center",
        fontsize=8,
        color="#666666",
    )
    _save(fig, path, tight=False, left=0.10, right=0.97, top=0.88, bottom=0.24)


def _render_calibration_per_participant(report: ReportData, path: Path) -> None:
    target = report.calibration.primary.target(0.8)
    rows = sorted(target.intervals, key=lambda item: item.abs_error_steps_min)
    y = np.arange(len(rows))
    _style()
    fig, (left, right) = plt.subplots(1, 2, figsize=FIGURE_SIZE, dpi=DPI, sharey=True)
    errors = [row.abs_error_steps_min for row in rows]
    widths = [row.width_steps_min for row in rows]
    left.barh(y, errors, color="#9ecae1", height=0.62)
    right.barh(y, widths, color="#c6dbef", height=0.62)
    for index, row in enumerate(rows):
        left.text(
            row.abs_error_steps_min + 0.04,
            index,
            f"{row.abs_error_steps_min:.2f}",
            va="center",
            fontsize=8,
            color="#1f4e79",
        )
        right.text(
            row.width_steps_min + 0.04,
            index,
            f"{row.width_steps_min:.2f}",
            va="center",
            fontsize=8,
            color="#1f4e79",
        )
    left.set_yticks(
        y,
        [f"{row.participant_id}（{'命中' if row.covered else '未命中'}）" for row in rows],
    )
    left.set_xlabel("絕對步頻誤差（steps/min）")
    right.set_xlabel("80% 區間寬度（steps/min）")
    left.set_title("逐人誤差（依誤差排序）", fontsize=12)
    right.set_title("逐人區間寬度", fontsize=12)
    left.set_xlim(left=0.0)
    right.set_xlim(left=0.0)
    fig.suptitle(
        f"80% 逐人結果：{target.hits}/{target.n_participants} 命中",
        fontsize=14,
        y=0.98,
    )
    fig.text(
        0.5,
        0.02,
        (f"n={target.n_participants}；單位 steps/min；命中／未命中以文字標在受試者標籤上。"),
        ha="center",
        fontsize=8,
        color="#666666",
    )
    _save(fig, path, tight=False, left=0.19, right=0.97, top=0.86, bottom=0.18)


def _render_calibration_tradeoff(report: ReportData, path: Path) -> None:
    targets = [report.calibration.primary.target(level) for level in (0.8, 0.9)]
    widths = [target.mean_width_steps_min for target in targets]
    coverage = [target.coverage * 100.0 for target in targets]
    width_low = [target.mean_width_steps_min - target.width_ci_low for target in targets]
    width_high = [target.width_ci_high - target.mean_width_steps_min for target in targets]
    coverage_low = [target.coverage * 100.0 - target.coverage_ci_low * 100.0 for target in targets]
    coverage_high = [
        target.coverage_ci_high * 100.0 - target.coverage * 100.0 for target in targets
    ]
    fig, ax = _new_fig()
    ax.errorbar(
        widths,
        coverage,
        xerr=[width_low, width_high],
        yerr=[coverage_low, coverage_high],
        fmt="none",
        ecolor="#bdbdbd",
        capsize=4,
        zorder=1,
    )
    markers = ("o", "s")
    colors = ("#1f4e79", "#b26a00")
    label_anchors = ((0.03, 0.58), (0.03, 0.97))
    for target, width, cov, marker, color, anchor in zip(
        targets, widths, coverage, markers, colors, label_anchors, strict=True
    ):
        ax.scatter(width, cov, marker=marker, s=70, color=color, zorder=3)
        ax.annotate(
            f"{int(round(target.coverage_target * 100))}%｜"
            f"{target.hits}/{target.n_participants} 命中\n"
            f"平均寬度 {target.mean_width_steps_min:.2f}",
            xy=(width, cov),
            xytext=anchor,
            textcoords="axes fraction",
            fontsize=9,
            color=color,
            ha="left",
            va="top",
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.8},
        )
    for level in (80.0, 90.0):
        ax.axhline(level, color="#7f7f7f", linestyle="--", linewidth=0.9)
        ax.text(
            max(widths) * 1.50,
            level + 1.0,
            f"目標 {int(level)}%",
            va="bottom",
            ha="right",
            fontsize=8,
            color="#666666",
        )
    ax.set_xlabel("平均區間寬度（steps/min）")
    ax.set_ylabel("受試者覆蓋率（%）")
    ax.set_xlim(left=0.0, right=max(widths) * 1.55)
    ax.set_ylim(0.0, 105.0)
    ax.set_title("80% 與 90% 的覆蓋率／寬度取捨")
    fig.text(
        0.5,
        0.02,
        (
            f"n={targets[0].n_participants}；橫軸誤差線為寬度 bootstrap 95% CI；"
            "縱軸為覆蓋率 Clopper–Pearson 95% CI；80% 與 90% 分開報告，不互相取代。"
        ),
        ha="center",
        fontsize=8,
        color="#666666",
    )
    _save(fig, path, tight=False, left=0.10, right=0.97, top=0.88, bottom=0.18)


def _render_weight_simplex_grid(report: ReportData, path: Path) -> None:
    points = report.weights.surface
    sqrt3 = math.sqrt(3.0)
    x = np.asarray([point.detectron + 0.5 * point.openpose for point in points])
    y = np.asarray([0.5 * sqrt3 * point.openpose for point in points])
    errors = np.asarray([point.mean_abs_error_steps_min for point in points])
    fig, ax = _new_fig()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot(
        [0.0, 1.0, 0.5, 0.0],
        [0.0, 0.0, 0.5 * sqrt3, 0.0],
        color="#1f4e79",
        linewidth=1.4,
    )
    scatter = ax.scatter(
        x,
        y,
        c=errors,
        cmap="viridis_r",
        s=18,
        edgecolors="none",
        zorder=2,
    )
    selected = report.weights.full_sample_weights
    selected_x = selected.detectron + 0.5 * selected.openpose
    selected_y = 0.5 * sqrt3 * selected.openpose
    ax.scatter(
        selected_x,
        selected_y,
        marker="*",
        s=260,
        facecolor="white",
        edgecolor="#c44e52",
        linewidth=1.6,
        zorder=4,
    )
    best = points[int(np.argmin(errors))]
    best_x = best.detectron + 0.5 * best.openpose
    best_y = 0.5 * sqrt3 * best.openpose
    # Drawn after the star so the ring stays visible when best == selected.
    ax.scatter(
        best_x,
        best_y,
        marker="o",
        s=340,
        facecolor="none",
        edgecolor="#222222",
        linewidth=1.4,
        zorder=5,
    )
    ax.text(-0.03, -0.05, "AlphaPose 1.0", ha="right", va="top", fontsize=9)
    ax.text(1.03, -0.05, "Detectron 1.0", ha="left", va="top", fontsize=9)
    ax.text(
        0.53,
        0.5 * sqrt3,
        "OpenPose 1.0",
        ha="left",
        va="center",
        fontsize=9,
    )
    ax.set_xlim(-0.12, 1.18)
    ax.set_ylim(-0.10, 0.98)
    ax.set_title(
        "三模型權重單純形：格子搜尋誤差"
        f"（{report.weights.grid_step_percent}% 格子，n={len(points)}）",
        pad=14,
    )
    colorbar = fig.colorbar(scatter, ax=ax, fraction=0.04, pad=0.03)
    colorbar.set_label("平均絕對誤差（steps/min）")
    ax.legend(
        handles=(
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="none",
                markerfacecolor="white",
                markeredgecolor="#c44e52",
                markersize=12,
                label="全樣本選中權重",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor="none",
                markeredgecolor="#222222",
                markersize=7,
                label="表面最小點",
            ),
        ),
        loc="upper right",
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.5,
        0.02,
        (
            "顏色只輔助；"
            f"星號＝AlphaPose {selected.alphapose:.2f}／Detectron "
            f"{selected.detectron:.2f}／OpenPose {selected.openpose:.2f}；"
            "全樣本表面只用於描述，不作樣本外評估。"
        ),
        ha="center",
        fontsize=8,
        color="#666666",
    )
    _save(fig, path, tight=False, left=0.08, right=0.84, top=0.88, bottom=0.14)


def _render_weight_oof_comparison(report: ReportData, path: Path) -> None:
    rows = sorted(report.weights.oof, key=lambda item: item.detectron_abs_error_steps_min)
    y = np.arange(len(rows))
    series = (
        (
            "Detectron（未配適）",
            [row.detectron_abs_error_steps_min for row in rows],
            "o",
            "#1f4e79",
        ),
        (
            "格子搜尋（嵌套留一）",
            [row.grid_abs_error_steps_min for row in rows],
            "s",
            "#2e7d32",
        ),
        (
            "基因演算法（嵌套留一）",
            [row.genetic_abs_error_steps_min for row in rows],
            "^",
            "#b26a00",
        ),
    )
    fig, ax = _new_fig()
    minimum = [
        min(
            row.detectron_abs_error_steps_min,
            row.grid_abs_error_steps_min,
            row.genetic_abs_error_steps_min,
        )
        for row in rows
    ]
    maximum = [
        max(
            row.detectron_abs_error_steps_min,
            row.grid_abs_error_steps_min,
            row.genetic_abs_error_steps_min,
        )
        for row in rows
    ]
    for index, (low, high) in enumerate(zip(minimum, maximum, strict=True)):
        ax.hlines(index, low, high, color="#e0e0e0", linewidth=3.0, zorder=1)
    for label, values, marker, color in series:
        ax.scatter(
            values,
            y,
            marker=marker,
            s=44,
            color=color,
            label=label,
            zorder=3,
        )
        ax.axvline(float(np.mean(values)), color=color, linestyle=":", linewidth=1.0)
    ax.set_yticks(y, [row.participant_id for row in rows])
    ax.set_xlabel("樣本外絕對步頻誤差（steps/min）")
    ax.set_ylabel("受試者（依 Detectron 誤差排序）")
    ax.set_title("逐人樣本外誤差：Detectron、格子搜尋、基因演算法")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    fig.text(
        0.5,
        0.02,
        (
            f"n={len(rows)}；點線為各方法平均；Detectron 使用全部 "
            f"{report.dataset.n_complete_case_clips} 段，grid／GA 為嵌套留一。"
        ),
        ha="center",
        fontsize=8,
        color="#666666",
    )
    _save(fig, path, tight=False, left=0.17, right=0.97, top=0.88, bottom=0.28)


def _render_trust_boundary(path: Path) -> None:
    _style()
    fig, ax = plt.subplots(figsize=FIGURE_SIZE, dpi=DPI)
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, 6.0)
    ax.axis("off")
    columns = (
        (0.35, "點估計", "單位與參考值\n校準狀態\n品質 flags"),
        (4.30, "區間", "participant-level 校準\n80% 命中與寬度\n90% 取捨"),
        (8.25, "可行動的報告", "條件式陳述\n限制與不確定性\n下一步"),
    )
    width = 3.4
    for x, title, body in columns:
        ax.add_patch(
            FancyBboxPatch(
                (x, 3.05),
                width,
                2.1,
                boxstyle="round,pad=0.04,rounding_size=0.12",
                facecolor="#eef4fa",
                edgecolor="#1f4e79",
                linewidth=1.3,
            )
        )
        ax.text(
            x + width / 2,
            4.72,
            title,
            ha="center",
            va="center",
            fontsize=11.5,
            fontweight="bold",
            color="#1f4e79",
        )
        ax.text(
            x + width / 2,
            3.82,
            body,
            ha="center",
            va="center",
            fontsize=9.5,
            color="#222222",
            linespacing=1.5,
        )
    for start in (3.82, 7.77):
        ax.add_patch(
            FancyArrowPatch(
                (start, 4.10),
                (start + 0.40, 4.10),
                arrowstyle="-|>",
                mutation_scale=18,
                linewidth=1.4,
                color="#1f4e79",
            )
        )
    ax.add_patch(
        FancyArrowPatch(
            (6.0, 2.95),
            (6.0, 2.25),
            arrowstyle="-|>",
            mutation_scale=18,
            linewidth=1.4,
            color="#c44e52",
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (2.1, 1.15),
            7.8,
            1.02,
            boxstyle="round,pad=0.04,rounding_size=0.10",
            facecolor="#fdf0f0",
            edgecolor="#c44e52",
            linewidth=1.5,
        )
    )
    ax.text(
        6.0,
        1.66,
        "停止報告（fail closed）：缺檔、無法校準、超出驗證場域、claim 超過證據",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#8b1e1e",
    )
    ax.text(
        6.0,
        0.58,
        "邊界是條件式的：先檢查資料、模型、場域與 provenance，再決定是否報告。",
        ha="center",
        va="center",
        fontsize=9.5,
        color="#444444",
    )
    ax.set_title("可信邊界：點估計 → 區間 → 停止報告", fontsize=15, pad=6)
    fig.text(
        0.01,
        0.02,
        "Illustrative（非參與者資料）；描述決策邊界，不是已驗證的臨床規則。",
        fontsize=8,
        color="#666666",
    )
    _save(fig, path)


def _render_disabled_panel(path: Path, *, title: str, detail: str) -> None:
    _text_panel(
        path,
        title=title,
        body=detail,
        footer="Panel disabled by report config；不顯示任何替代測量。",
    )


def _text_panel(
    path: Path,
    *,
    title: str,
    body: str,
    footer: str,
    mono: bool = False,
    small: bool = False,
) -> None:
    fig, ax = _new_fig()
    ax.set_axis_off()
    ax.set_title(title, pad=14)
    ax.add_patch(
        FancyBboxPatch(
            (0.03, 0.10),
            0.94,
            0.80,
            boxstyle="round,pad=0.008,rounding_size=0.01",
            linewidth=1,
            edgecolor="#d0d0d0",
            facecolor="#f7f9fb",
            transform=ax.transAxes,
        )
    )
    ax.text(
        0.06,
        0.85,
        body,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9 if small else 13,
        family="monospace" if mono else "sans-serif",
        color="#1a1a1a",
        linespacing=1.35 if small else 1.6,
    )
    ax.text(
        0.06,
        0.04,
        footer,
        transform=ax.transAxes,
        va="bottom",
        ha="left",
        fontsize=10,
        color="#555555",
    )
    _save(fig, path)


def _wrap(value: str, width: int) -> str:
    return "\n".join(textwrap.wrap(str(value), width=width)) or str(value)


def _gate(gates: Sequence[GateRow], code: str) -> GateRow:
    for gate in gates:
        if gate.gate == code:
            return gate
    raise StageError("visuals", f"report has no gate {code}")


def _method(rows: Sequence[MethodRow], method: str) -> MethodRow:
    for row in rows:
        if row.method == method:
            return row
    raise StageError("visuals", f"report has no method {method}")


def _mae_alt(report: ReportData) -> str:
    ordered = sorted(report.methods, key=lambda row: row.mae_steps_min)
    best = ordered[0]
    worst = ordered[-1]
    p2 = _method(report.methods, "P2")
    return (
        f"Dot plot of subject-level MAE with 95% confidence intervals for "
        f"{len(report.methods)} methods over {best.n_participants} participants. "
        f"Lowest is {best.method} at {best.mae_steps_min:.2f}; P2 is "
        f"{p2.mae_steps_min:.2f}; highest is {worst.method} at "
        f"{worst.mae_steps_min:.2f} steps/min. Oracle is an upper-bound reference, "
        "not a deployable model."
    )


def _model_disagreement_alt(report: ReportData) -> str:
    clip = report.representative_clip
    if clip is None:
        return "Representative clip panel is disabled."
    parts = ", ".join(
        f"{model} {value:.2f}"
        for model, value in zip(clip.models, clip.cadence_steps_min, strict=True)
    )
    return (
        f"Bar chart for representative clip {clip.clip_key}: {parts}, against a "
        f"reference of {clip.reference_cadence_steps_min:.2f} steps/min. The "
        f"cross-model cadence range is {clip.cadence_range_steps_min:.2f} steps/min."
    )


def _model_disagreement_takeaway(report: ReportData) -> str:
    clip = report.representative_clip
    if clip is None:
        return "Representative clip panel is disabled."
    return (
        f"同一 clip 的模型 range {clip.cadence_range_steps_min:.2f} steps/min；"
        "agreement 是 warning signal，不是 correctness proof。"
    )


def _mae_takeaway(report: ReportData) -> str:
    best = min(report.methods, key=lambda row: row.mae_steps_min)
    p2 = _method(report.methods, "P2")
    return (
        f"{best.method} MAE {best.mae_steps_min:.2f}；P2 {p2.mae_steps_min:.2f}；"
        "Oracle 是上限參考，不是可用模型。"
    )


def _subject_alt(report: ReportData) -> str:
    row = _method(report.methods, "P2")
    worst = max(row.subject_errors, key=lambda item: item.abs_error_steps_min)
    return (
        f"Per-subject absolute cadence error for P2 across {len(row.subject_errors)} "
        f"participants; worst is {worst.participant_id} at "
        f"{worst.abs_error_steps_min:.2f} steps/min."
    )


def _subject_takeaway(report: ReportData) -> str:
    row = _method(report.methods, "P2")
    worst = max(row.subject_errors, key=lambda item: item.abs_error_steps_min)
    return f"最差受試者 {worst.participant_id} 誤差 {worst.abs_error_steps_min:.2f} steps/min。"


def _calibration_alt(report: ReportData) -> str:
    bins = list(report.reliability.bins)
    medians = [item.abs_error_median_steps_min for item in bins]
    worst = max(bins, key=lambda item: item.abs_error_median_steps_min)
    return (
        f"Calibration bins for {sum(item.n for item in bins)} predictions across "
        f"{len(bins)} sigma bins; median absolute cadence error ranges from "
        f"{min(medians):.2f} to {max(medians):.2f} steps/min, and the highest "
        f"median is bin {worst.bin_index} at {worst.abs_error_median_steps_min:.2f} "
        "steps/min."
    )


def _calibration_takeaway(report: ReportData) -> str:
    bins = sorted(report.reliability.bins, key=lambda item: item.bin_index)
    medians = [item.abs_error_median_steps_min for item in bins]
    largest_sigma = max(bins, key=lambda item: item.sigma_median_steps_min)
    lower_bins = [
        item.abs_error_median_steps_min for item in bins if item is not largest_sigma
    ] or medians
    return (
        f"其餘 {len(lower_bins)} 個 bin 的中位誤差介於 "
        f"{min(lower_bins):.2f}–{max(lower_bins):.2f}；最大 sigma bin 的中位誤差為 "
        f"{largest_sigma.abs_error_median_steps_min:.2f} steps/min。"
        "分箱僅描述，不證明單調校準。"
    )


def _coverage_alt(report: ReportData) -> str:
    points = sorted(report.coverage.points, key=lambda item: item.coverage)
    first = points[0]
    last = points[-1]
    return (
        f"Coverage curve from {first.coverage:.0%} coverage with P2 MAE "
        f"{first.p2_mae_steps_min:.2f} to {last.coverage:.0%} coverage with "
        f"{last.p2_mae_steps_min:.2f} steps/min; the "
        f"{report.coverage.target:.0%} target is marked."
    )


def _coverage_takeaway(report: ReportData) -> str:
    return (
        f"實際 coverage {report.coverage.actual_coverage:.0%}，"
        f"retained {report.coverage.retained_clips} clips；"
        f"不要用 primary MAE 代替 {report.coverage.target:.0%} MAE。"
    )


def _agreement_alt(report: ReportData) -> str:
    if report.agreement is None:
        return "Agreement panel is disabled."
    return (
        f"Agreement scatter over {report.agreement.n_clips} complete-case clips; "
        f"overall Spearman rho is {report.agreement.overall_spearman:.2f}, with "
        f"{report.agreement.n_common_mode_cases} common-mode cases and "
        f"{report.agreement.n_heuristic_flags_complete_case} heuristic flags among "
        "complete cases."
    )


def _transport_alt(report: ReportData) -> str:
    deltas = [item.delta_mae_steps_min for item in report.transport.participants]
    return (
        f"Transport dumbbell for {len(deltas)} participants comparing same-camera "
        f"and cross-camera MAE; median delta is {float(np.median(deltas)):.2f} "
        "steps/min."
    )


def _transport_takeaway(report: ReportData) -> str:
    return (
        f"同相機 {report.transport.t1_status}；跨相機覆蓋 "
        f"{report.transport.t2_status}；描述性 {report.transport.t3_status}；"
        "只描述，不做 efficacy 宣稱。"
    )


def _readiness_alt(report: ReportData) -> str:
    parts = ", ".join(
        f"{item.dataset} full scheme {item.full_scheme_testable}" for item in report.readiness
    )
    source = report.readiness[0].source if report.readiness else "the transport protocol"
    return (
        f"Dataset readiness matrix over {len(report.readiness)} datasets: {parts}. "
        "Cells state pose-model count, RGB availability, reference standard, and "
        f"whether the full four-layer scheme is testable; source is {source}."
    )


def _readiness_takeaway(report: ReportData) -> str:
    testable = [
        item.dataset
        for item in report.readiness
        if item.full_scheme_testable.lower().startswith("yes")
        and "not yet" not in item.answers.lower()
    ]
    future = [
        item.dataset
        for item in report.readiness
        if item.full_scheme_testable.lower().startswith("yes") and "not yet" in item.answers.lower()
    ]
    if testable:
        text = f"只有 {', '.join(testable)} 目前能測完整 scheme。"
        if future:
            text += f"{', '.join(future)} 仍需 adapter，尚未執行。"
        return text + "其餘資料集只能做受限 appendix。"
    return "沒有資料集能測完整 scheme；只能做受限 appendix。"


def _checklist_alt(report: ReportData) -> str:
    actions = ", ".join(f"{item.action}" for item in report.checklist)
    return (
        f"Trust checklist with {len(report.checklist)} conditions and actions "
        f"({actions}); each row links a condition to a reporting action and grade."
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as handle:
        header = handle.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n":
        raise StageError("visuals", f"not a PNG file: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def _display_path(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path)
