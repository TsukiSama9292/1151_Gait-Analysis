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
import struct
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from .errors import StageError  # noqa: E402
from .manifest import RunManifest  # noqa: E402
from .report import (  # noqa: E402
    CONTENT_SECTIONS,
    SECTION_ORDER,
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
_CSV_COLUMNS = (
    "clip_key",
    "participant_id",
    "model",
    "camera",
    "frame",
    "timestamp_s",
    "left_ankle_x_px",
    "left_ankle_y_px",
    "left_ankle_z_px",
    "confidence",
)
_CSV_ROWS = (
    "P0001|top|front|1, P0001, AlphaPose, top, 0, 0.000, 812.4, 640.1, 0.0, 0.94",
    "P0001|top|front|1, P0001, AlphaPose, top, 1, 0.033, 813.1, 641.0, 0.0, 0.93",
    "P0001|top|front|1, P0001, AlphaPose, top, 2, 0.067, 814.0, 642.2, 0.0, 0.95",
    "P0001|top|front|1, P0001, AlphaPose, top, 3, 0.100, 815.2, 643.0, 0.0, 0.92",
    "P0001|top|front|1, P0001, AlphaPose, top, 4, 0.133, 816.1, 644.1, 0.0, 0.94",
)
_MANIFEST_EXAMPLES = {
    "run_id": '"<timestamp>-<uuid>"',
    "created_at_utc": '"<ISO-8601>"',
    "finished_at_utc": '"<ISO-8601 or null>"',
    "git_commit": '"<40 hex>"',
    "git_dirty": "false",
    "uv_lock_sha256": '"<64 hex>"',
    "config": '{"...": "..."}',
    "config_sha256": '"<64 hex>"',
    "seed": "0",
    "python_version": '"3.12.x"',
    "machine": '{"system": "...", "machine": "..."}',
    "packages": '{"numpy": "<version>"}',
    "inputs": '[{"path": "<redacted>", "sha256": "<64 hex>", "bytes": 0}]',
    "outputs": '[{"path": "<redacted>", "sha256": "<64 hex>", "bytes": 0}]',
    "notes": "{}",
    "schema_version": "2",
}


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
) -> VisualRegistry:
    """Render every deck visual and return the validated registry."""

    if report.provenance.artifact_role != "canonical":
        raise StageError("visuals", "visuals require a canonical report run")
    if report.provenance.git_dirty:
        raise StageError("visuals", "cannot build visuals from a dirty report run")
    if visuals_git_dirty:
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
    _render_bland_altman(report, out_dir / "bland_altman_p2.png")
    builder.add(
        asset_id="bland_altman",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "bland_altman_p2.png",
        source="results/deck_numbers.json#methods[P2]",
        alt_text=_bland_altman_alt(report),
        caption="P2 Bland–Altman：估計值減參考值對平均值（steps/min）",
        n=len(_method(report.methods, "P2").subject_errors),
        units="steps/min",
        takeaway=_bland_altman_takeaway(report),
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
    _render_stress_family(report, out_dir / "stress_family.png")
    stress_shown = min(8, len(report.stress.conditions))
    builder.add(
        asset_id="stress_family_plot",
        section="three_acts",
        asset_type="data_chart",
        path=out_dir / "stress_family.png",
        source="results/deck_numbers.json#stress.conditions",
        alt_text=_stress_alt(report),
        caption=(
            f"P2 最差的 {stress_shown} 個 stress 條件"
            f"（共 {report.stress.n_conditions} 個；steps/min）"
        ),
        n=stress_shown,
        units="steps/min",
        takeaway=(
            f"最佳方法在 {report.stress.n_ranking_changes} 個條件改變；"
            f"P2 mean rank {report.stress.p2_mean_rank:.2f}。"
        ),
    )
    if report.window is not None:
        _render_window_curve(report, out_dir / "window_curve.png")
        builder.add(
            asset_id="window_curve",
            section="three_acts",
            asset_type="data_chart",
            path=out_dir / "window_curve.png",
            source="results/deck_numbers.json#window.conditions",
            alt_text=_window_alt(report),
            caption="時間窗長度與 worst-model MAE（steps/min）",
            n=report.window.n_conditions,
            units="steps/min",
            takeaway=_window_takeaway(report),
        )
    else:
        _render_disabled_panel(
            out_dir / "window_curve.png",
            title="Window sweep：panel disabled",
            detail="Window sweep 不可用，因此沒有時間窗曲線。",
        )
        builder.add(
            asset_id="window_curve",
            section="three_acts",
            asset_type="data_structure",
            path=out_dir / "window_curve.png",
            source="report panel config",
            alt_text=(
                "Window curve panel is disabled because the window sweep is "
                "unavailable; no duration or position comparison is shown."
            ),
            caption="Window curve panel disabled（沒有時間窗資料）",
            takeaway="沒有 window sweep 時不宣稱安全時間窗。",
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
    if report.camera is not None:
        _render_camera_stratified(report, out_dir / "camera_stratified.png")
        builder.add(
            asset_id="camera_stratified",
            section="three_acts",
            asset_type="data_chart",
            path=out_dir / "camera_stratified.png",
            source="results/deck_numbers.json#camera.cells",
            alt_text=_camera_alt(report),
            caption="Camera × direction 的 P2／B3／B5 MAE（steps/min）",
            n=report.camera.n_clips,
            units="steps/min",
            takeaway=_camera_takeaway(report),
        )
    else:
        _render_disabled_panel(
            out_dir / "camera_stratified.png",
            title="Camera stratified：panel disabled",
            detail="Camera breakdown 不可用，因此沒有 camera × direction 圖。",
        )
        builder.add(
            asset_id="camera_stratified",
            section="three_acts",
            asset_type="data_structure",
            path=out_dir / "camera_stratified.png",
            source="report panel config",
            alt_text=(
                "Camera stratified panel is disabled because the camera breakdown "
                "is unavailable; no camera or direction comparison is shown."
            ),
            caption="Camera stratified panel disabled（沒有 camera 分層資料）",
            takeaway="沒有 camera breakdown 時不做跨視角比較。",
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

    _render_four_layer(out_dir / "four_layer_evidence.png")
    builder.add(
        asset_id="four_layer_diagram",
        section="purpose",
        asset_type="data_structure",
        path=out_dir / "four_layer_evidence.png",
        source="src/gait_analysis/visuals.py#_render_four_layer",
        alt_text=(
            "Four-layer evidence diagram: signal quality, model agreement, "
            "selective prediction, and external transport each answer a different "
            "research question."
        ),
        caption="L1–L4 四層證據與對應研究問題",
    )
    _render_folder_tree(out_dir / "folder_tree.png")
    builder.add(
        asset_id="folder_tree",
        section="methods",
        asset_type="data_structure",
        path=out_dir / "folder_tree.png",
        source="src/gait_analysis/visuals.py#_render_folder_tree",
        alt_text=(
            "Folder tree showing data/raw as immutable and git-ignored, derived "
            "and external data, results artefacts, source library, scripts, and tests."
        ),
        caption="Repository 與資料夾結構（不包含 participant row）",
    )
    _render_csv_header(out_dir / "csv_header.png")
    builder.add(
        asset_id="csv_schema",
        section="methods",
        asset_type="data_structure",
        path=out_dir / "csv_header.png",
        source="src/gait_analysis/visuals.py#_CSV_COLUMNS",
        alt_text=_csv_alt(),
        caption="Pose CSV 表頭與 synthetic rows（illustrative，非參與者資料）",
        synthetic=True,
        takeaway="時間戳與 confidence 是必要欄位；數值為 synthetic。",
    )
    _render_json_schema(out_dir / "json_schema.png")
    builder.add(
        asset_id="manifest_schema",
        section="methods",
        asset_type="data_structure",
        path=out_dir / "json_schema.png",
        source="src/gait_analysis/manifest.py#RunManifest",
        alt_text=(
            "JSON manifest schema example with run id, created and finished "
            "timestamps, git commit, config hash, seed, package versions, input "
            "hashes, and output hashes; values are redacted."
        ),
        caption="Run manifest schema 範例（值已 redact）",
    )
    _render_pipeline_diagram(out_dir / "pipeline_diagram.png")
    builder.add(
        asset_id="pipeline_diagram",
        section="methods",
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
    _render_transport_harness(out_dir / "transport_harness.png")
    builder.add(
        asset_id="transport_harness",
        section="methods",
        asset_type="data_structure",
        path=out_dir / "transport_harness.png",
        source="src/gait_analysis/visuals.py#_render_transport_harness",
        alt_text=(
            "External transport harness diagram: dataset adapter supplies at least "
            "two pose models and reference cadence, the evaluator runs a frozen "
            "participant-level split without tuning, and insufficient models fail "
            "closed as not testable."
        ),
        caption="External transport harness：input contract 與 fail-closed 路徑",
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
        section="conclusion",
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
    if payload["visuals_git_dirty"] is not False:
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
    missing = [section for section in CONTENT_SECTIONS if section not in sections]
    if missing:
        raise StageError("visuals", f"content sections without a visual: {', '.join(missing)}")
    if expected_visual_ids is not None:
        missing_ids = sorted(set(expected_visual_ids) - seen_ids)
        if missing_ids:
            raise StageError(
                "visuals",
                f"report references unknown visual assets: {', '.join(missing_ids)}",
            )
    if expected_visual_sections is not None:
        by_id = {str(asset["id"]): asset for asset in assets}
        for visual_id, allowed_sections in expected_visual_sections.items():
            asset = by_id.get(visual_id)
            if asset is None:
                continue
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
) -> None:
    """Validate a registry against the visual ids that a typed report references."""

    expected_ids, expected_sections = report_visual_expectations(report)
    validate_visual_registry(
        payload,
        repo_root=repo_root,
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


def _save(fig: Any, path: Path, *, tight: bool = True) -> None:
    if tight:
        fig.tight_layout()
    else:
        fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.04)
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
        f" G1 {threshold:g}（P2, 100% coverage）",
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


def _render_bland_altman(report: ReportData, path: Path) -> None:
    row = _method(report.methods, "P2")
    means = [
        (item.estimated_cadence_steps_min + item.reference_cadence_steps_min) / 2
        for item in row.subject_errors
    ]
    diffs = [
        item.estimated_cadence_steps_min - item.reference_cadence_steps_min
        for item in row.subject_errors
    ]
    bias = float(np.mean(diffs))
    fig, ax = _new_fig()
    ax.scatter(means, diffs, color="#1f4e79", s=48, zorder=3)
    ax.axhline(bias, color="#c44e52", linewidth=1.2, label=f"bias {bias:.2f}")
    if len(diffs) > 1:
        sd = float(np.std(diffs, ddof=1))
        for bound, label in (
            (bias + 1.96 * sd, "+1.96 SD"),
            (bias - 1.96 * sd, "−1.96 SD"),
        ):
            ax.axhline(bound, color="#7f7f7f", linestyle="--", linewidth=1)
            ax.text(max(means), bound, label, va="bottom", ha="right", fontsize=8)
    else:
        ax.text(
            max(means),
            bias,
            " LoA not estimable (n=1)",
            va="bottom",
            ha="right",
            fontsize=8,
            color="#7f7f7f",
        )
    ax.set_xlabel("(估計 + 參考) / 2（steps/min）")
    ax.set_ylabel("估計 − 參考（steps/min）")
    ax.set_title("P2 Bland–Altman")
    ax.legend(loc="upper right", frameon=False)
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


def _render_stress_family(report: ReportData, path: Path) -> None:
    conditions = sorted(
        report.stress.conditions,
        key=lambda item: item.p2_mae_steps_min,
        reverse=True,
    )[:8]
    families = sorted({item.family for item in conditions})
    colors = {
        family: color
        for family, color in zip(
            families,
            plt.cm.tab10(np.linspace(0, 1, max(len(families), 1))),
            strict=False,
        )
    }
    fig, ax = _new_fig()
    y = np.arange(len(conditions))[::-1]
    for index, item in enumerate(conditions):
        ax.hlines(
            y[index],
            0,
            item.p2_mae_steps_min,
            color=colors[item.family],
            linewidth=2,
        )
        ax.scatter(
            item.p2_mae_steps_min,
            y[index],
            color=colors[item.family],
            s=48,
            zorder=3,
        )
        ax.text(
            item.p2_mae_steps_min + 0.05,
            y[index],
            f"{item.p2_mae_steps_min:.2f}",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(y, [f"{item.condition_id}\n{item.family}" for item in conditions])
    ax.set_xlabel("P2 MAE（steps/min）")
    ax.set_title(
        f"P2 最差的 {len(conditions)} 個 stress 條件（共 {report.stress.n_conditions} 個）"
    )
    handles = [
        plt.Line2D([0], [0], color=colors[family], linewidth=2, label=family) for family in families
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=7, frameon=False)
    ax.set_xlim(left=0)
    _save(fig, path)


def _render_window_curve(report: ReportData, path: Path) -> None:
    if report.window is None:
        return
    fig, ax = _new_fig()
    colors = {"centered": "#1f4e79", "shifted": "#e39f3b"}
    for condition in report.window.conditions:
        checks = sorted(condition.checks, key=lambda item: item.duration_s)
        ax.plot(
            [item.duration_s for item in checks],
            [item.worst_model_mae_steps_min for item in checks],
            marker="o",
            color=colors.get(condition.position, "#4c78a8"),
            label=condition.position,
        )
        for item in checks:
            if item.coverage_complete:
                ax.scatter(
                    [item.duration_s],
                    [item.worst_model_mae_steps_min],
                    s=90,
                    facecolors="none",
                    edgecolors="#c44e52",
                    linewidths=1.4,
                )
    tolerances = sorted(
        {condition.tolerance_mae_max_steps_min for condition in report.window.conditions}
    )
    x_min = min(item.duration_s for item in report.window.conditions[0].checks)
    for tolerance in tolerances:
        ax.axhline(tolerance, color="#c44e52", linestyle="--", linewidth=1)
        ax.text(
            x_min,
            tolerance,
            f" window tolerance {tolerance:g}",
            color="#c44e52",
            va="bottom",
        )
    ax.set_xlabel("Window duration（s）")
    ax.set_ylabel("Worst-model MAE（steps/min）")
    ax.set_title("時間窗長度與 worst-model MAE（紅圈＝coverage complete）")
    ax.legend(frameon=False)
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


def _render_camera_stratified(report: ReportData, path: Path) -> None:
    camera = report.camera
    if camera is None:
        raise StageError("visuals", "report has no camera summary")
    cells = list(camera.cells)
    if not cells:
        raise StageError("visuals", "report has no camera cells")
    preferred = ("P2", "B3", "B5")
    methods = [
        method
        for method in preferred
        if any(_camera_method(cell, method) is not None for cell in cells)
    ]
    if not methods:
        raise StageError("visuals", "camera cells have no P2/B3/B5 rows")
    x = np.arange(len(cells))
    width = 0.8 / len(methods)
    fig, ax = _new_fig()
    for offset, method in enumerate(methods):
        values = []
        label = method
        for cell in cells:
            row = _camera_method(cell, method)
            if row is None or row.mae_steps_min is None:
                values.append(np.nan)
            else:
                values.append(row.mae_steps_min)
                label = f"{method} {row.label}"
        ax.bar(
            x + (offset - (len(methods) - 1) / 2) * width,
            values,
            width=width,
            label=label,
        )
    ax.set_xticks(
        x,
        [f"{cell.camera}\n{cell.direction}\nn={cell.n_clips}" for cell in cells],
    )
    ax.set_ylabel("MAE（steps/min）")
    ax.set_title("Camera × direction 的 P2／B3／B5 MAE")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylim(bottom=0)
    _save(fig, path)


def _camera_method(cell: Any, method: str) -> Any | None:
    for row in cell.methods:
        if row.method == method:
            return row
    return None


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


def _render_four_layer(path: Path) -> None:
    fig, ax = _new_fig()
    ax.set_axis_off()
    layers = (
        ("L1", "訊號品質", "frame rate、遮擋、missingness、event 偵測"),
        ("L2", "模型一致", "三個模型的分歧是 warning，不是 proof"),
        ("L3", "選擇性預測", "ESS abstention、coverage、false-confidence"),
        ("L4", "外部 transport", "cross-camera 與外部資料集的適用邊界"),
    )
    y = 0.78
    for index, (code, title, detail) in enumerate(layers):
        box = FancyBboxPatch(
            (0.08, y),
            0.84,
            0.16,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            linewidth=1,
            edgecolor="#4c78a8",
            facecolor="#eef3f8" if index % 2 == 0 else "white",
            transform=ax.transAxes,
        )
        ax.add_patch(box)
        ax.text(0.11, y + 0.08, code, fontsize=14, weight="bold", color="#1f4e79")
        ax.text(0.18, y + 0.10, title, fontsize=12, weight="bold", color="#1f4e79")
        ax.text(0.18, y + 0.035, detail, fontsize=9.5, color="#333333")
        if index < len(layers) - 1:
            arrow = FancyArrowPatch(
                (0.5, y),
                (0.5, y - 0.025),
                arrowstyle="-|>",
                mutation_scale=12,
                color="#7f7f7f",
                transform=ax.transAxes,
            )
            ax.add_patch(arrow)
        y -= 0.215
    ax.set_title("四層證據：每一層回答不同的問題", pad=10)
    _save(fig, path)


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


def _render_transport_harness(path: Path) -> None:
    boxes = (
        (
            0.03,
            0.58,
            0.27,
            0.24,
            "Dataset adapter",
            "RGB clips、reference cadence、至少兩個 pose models",
        ),
        (
            0.36,
            0.58,
            0.27,
            0.24,
            "Frozen split",
            "participant-level；test set 先凍結、不調參",
        ),
        (
            0.69,
            0.58,
            0.28,
            0.24,
            "Evaluator",
            "與 TOAGA 相同的 metrics、gates 與 quality flags",
        ),
        (
            0.36,
            0.16,
            0.27,
            0.22,
            "Fail closed",
            "缺 model、reference 或 split → not testable",
        ),
        (
            0.69,
            0.16,
            0.28,
            0.22,
            "Outcome",
            "testable 或 not_estimable；不做 efficacy 宣稱",
        ),
    )
    fig, ax = _new_fig()
    ax.set_axis_off()
    for x, y, width, height, title, detail in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0.012,rounding_size=0.02",
                linewidth=1,
                edgecolor="#4c78a8",
                facecolor="#eef3f8",
                transform=ax.transAxes,
            )
        )
        ax.text(x + 0.015, y + height - 0.055, title, fontsize=11, weight="bold")
        ax.text(
            x + 0.015,
            y + 0.045,
            _wrap(detail, 32),
            fontsize=8.5,
            va="bottom",
            color="#333333",
        )
    arrows = (
        ((0.30, 0.70), (0.36, 0.70)),
        ((0.63, 0.70), (0.69, 0.70)),
        ((0.495, 0.58), (0.495, 0.38)),
        ((0.63, 0.27), (0.69, 0.27)),
        ((0.495, 0.16), (0.69, 0.16)),
    )
    for start, end in arrows:
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=12,
                color="#7f7f7f",
                transform=ax.transAxes,
            )
        )
    ax.set_title("External transport harness：input contract 與 fail-closed 路徑", pad=10)
    _save(fig, path)


def _render_folder_tree(path: Path) -> None:
    text = "\n".join(
        [
            "data/",
            "  raw/                 immutable, git-ignored",
            "  derived/             regenerable pose / metrics",
            "  external/            Health&Gait, future datasets",
            "results/",
            "  *.json               canonical artefacts + manifests",
            "  deck_numbers.json    single deck number source",
            "src/gait_analysis/    typed pipeline stages",
            "scripts/               thin runners",
            "tests/                 synthetic fixtures + golden values",
        ]
    )
    _text_panel(
        path,
        title="Repository 與資料結構",
        body=text,
        footer="Participant rows、影片與 pose dumps 不進 repo。",
        mono=True,
    )


def _render_csv_header(path: Path) -> None:
    header_lines = [
        "  " + ", ".join(_CSV_COLUMNS[:5]) + ",",
        "  " + ", ".join(_CSV_COLUMNS[5:]),
    ]
    text = "\n".join(
        [
            "columns",
            *header_lines,
            "",
            "synthetic rows",
            *_CSV_ROWS,
        ]
    )
    _text_panel(
        path,
        title="Pose CSV 表頭與 synthetic rows",
        body=text,
        footer="Illustrative only；participant ID、座標與 confidence 均為 synthetic。",
        mono=True,
        small=True,
    )


def _manifest_schema_lines() -> list[str]:
    """Render one example value per real ``RunManifest`` field."""

    field_names = [field.name for field in dataclass_fields(RunManifest)]
    missing = [name for name in field_names if name not in _MANIFEST_EXAMPLES]
    if missing:
        raise StageError("visuals", f"manifest schema is missing fields: {', '.join(missing)}")
    lines = ["{"]
    for index, name in enumerate(field_names):
        comma = "," if index < len(field_names) - 1 else ""
        lines.append(f'  "{name}": {_MANIFEST_EXAMPLES[name]}{comma}')
    lines.append("}")
    return lines


def _render_json_schema(path: Path) -> None:
    text = "\n".join(_manifest_schema_lines())
    _text_panel(
        path,
        title="Run manifest schema 範例",
        body=text,
        footer="值已 redact；manifest 讓每個結果可追溯到 commit、config 與 input hash。",
        mono=True,
        small=True,
    )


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
        footer="路徑已 redact；完整 hash 見 deck_numbers.json 與 manifest。",
        mono=True,
        small=True,
    )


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
        fontsize=11 if small else 13,
        family="monospace" if mono else "sans-serif",
        color="#1a1a1a",
        linespacing=1.6,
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


def _bland_altman_alt(report: ReportData) -> str:
    row = _method(report.methods, "P2")
    diffs = [
        item.estimated_cadence_steps_min - item.reference_cadence_steps_min
        for item in row.subject_errors
    ]
    bias = float(np.mean(diffs))
    if len(diffs) < 2:
        return (
            f"Bland-Altman plot for P2 over {len(diffs)} participant; mean "
            f"difference is {bias:.2f} steps/min and limits of agreement are not "
            "estimable with fewer than two participants."
        )
    return (
        f"Bland-Altman plot for P2 over {len(diffs)} participants; mean difference "
        f"is {bias:.2f} steps/min with participant-level limits of agreement."
    )


def _bland_altman_takeaway(report: ReportData) -> str:
    row = _method(report.methods, "P2")
    diffs = [
        item.estimated_cadence_steps_min - item.reference_cadence_steps_min
        for item in row.subject_errors
    ]
    return f"平均偏差 {float(np.mean(diffs)):.2f} steps/min；個別差異仍大。"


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


def _stress_alt(report: ReportData) -> str:
    shown = sorted(
        report.stress.conditions,
        key=lambda item: item.p2_mae_steps_min,
        reverse=True,
    )[:8]
    return (
        f"Dot plot of the {len(shown)} worst P2 stress conditions out of "
        f"{report.stress.n_conditions}; P2 MAE ranges from "
        f"{shown[-1].p2_mae_steps_min:.2f} to {shown[0].p2_mae_steps_min:.2f} "
        f"steps/min in this subset, and the top method changes "
        f"{report.stress.n_ranking_changes} times across all conditions."
    )


def _window_alt(report: ReportData) -> str:
    if report.window is None:
        return "Window sweep is disabled."
    checks = [item for condition in report.window.conditions for item in condition.checks]
    complete = [item for item in checks if item.coverage_complete]
    satisfying = [item for item in checks if item.satisfies]
    if satisfying:
        first = min(satisfying, key=lambda item: item.duration_s)
        return (
            f"Window curve over {len(checks)} duration and position checks; the "
            f"shortest coverage-complete and tolerance-satisfying window is "
            f"{first.duration_s:.1f} s with worst-model MAE "
            f"{first.worst_model_mae_steps_min:.2f} steps/min."
        )
    if complete:
        first = min(complete, key=lambda item: item.duration_s)
        return (
            f"Window curve over {len(checks)} duration and position checks; the "
            f"shortest coverage-complete window is {first.duration_s:.1f} s with "
            f"worst-model MAE {first.worst_model_mae_steps_min:.2f} steps/min, "
            "above the configured window tolerance."
        )
    return f"Window curve over {len(checks)} checks; no window is coverage complete."


def _window_takeaway(report: ReportData) -> str:
    if report.window is None:
        return "Window sweep disabled."
    if report.window.selected_duration_s is not None:
        return f"選定 {report.window.selected_duration_s:.1f} s；仍需保留 quality flags。"
    if report.window.first_satisfying_duration_s is not None:
        return (
            f"最短同時滿足 coverage 與 tolerance 的窗口為 "
            f"{report.window.first_satisfying_duration_s:.1f} s。"
        )
    complete = report.window.first_complete_coverage_duration_s
    if complete is not None:
        mae = report.window.first_complete_coverage_worst_model_mae_steps_min
        mae_text = f"{mae:.2f}" if mae is not None else "not available"
        return (
            f"最短 coverage-complete 窗口為 {complete:.1f} s，但 worst-model MAE "
            f"{mae_text} steps/min，未達 tolerance；沒有安全短窗口。"
        )
    return "沒有 coverage-complete 窗口；不能宣稱最短安全時間窗。"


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
        f"T1 {report.transport.t1_status}；T2 {report.transport.t2_status}；"
        f"T3 {report.transport.t3_status}；只描述，不做 efficacy 宣稱。"
    )


def _camera_alt(report: ReportData) -> str:
    camera = report.camera
    if camera is None:
        return "Camera stratified panel is disabled."
    rows = []
    for cell in camera.cells:
        row = _camera_method(cell, "P2")
        if row is not None and row.mae_steps_min is not None:
            rows.append((cell, row.mae_steps_min))
    if not rows:
        return f"Camera stratified panel over {camera.n_clips} clips."
    low_cell, low = min(rows, key=lambda item: item[1])
    high_cell, high = max(rows, key=lambda item: item[1])
    return (
        f"Grouped bars of P2, B3, and B5 MAE across {len(camera.cells)} camera and "
        f"direction cells covering {camera.n_clips} clips. P2 MAE ranges from "
        f"{low:.2f} in {low_cell.camera}/{low_cell.direction} to {high:.2f} "
        f"steps/min in {high_cell.camera}/{high_cell.direction}."
    )


def _camera_takeaway(report: ReportData) -> str:
    camera = report.camera
    if camera is None:
        return "Camera stratified panel is disabled."
    rows = []
    for cell in camera.cells:
        row = _camera_method(cell, "P2")
        if row is not None and row.mae_steps_min is not None:
            rows.append((cell, row.mae_steps_min))
    if not rows:
        return "Camera cells 沒有可比較的 P2 MAE。"
    high_cell, high = max(rows, key=lambda item: item[1])
    return (
        f"P2 最高 MAE 在 {high_cell.camera}/{high_cell.direction} "
        f"（{high:.2f} steps/min）；camera 分層只描述，不做跨視角合併。"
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


def _csv_alt() -> str:
    return (
        f"CSV schema figure with {len(_CSV_COLUMNS)} columns and "
        f"{len(_CSV_ROWS)} synthetic rows. The header names clip key, participant "
        "id, model, camera, frame, timestamp, left-ankle x/y/z coordinates, and "
        "confidence; every value is illustrative and not a real participant row."
    )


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
