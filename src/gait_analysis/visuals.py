"""證據圖表與 ``visual_assets`` 登記冊。

簡報建置器只能使用 ``visual_assets.json`` 列出的圖片。每張視覺都記錄
章節、資料來源、授權、SHA256、替代文字、caption 與是否為合成示意。資料
圖表直接由 :class:`~gait_analysis.report.ReportData` 繪製，數值與
``deck_numbers.json`` 一致；示意圖由版型或決定性合成骨架產生。

視覺樣式只從 :mod:`gait_analysis.visual_theme` 取得；本模組不讀取參與者
影片、影格、姿勢原始檔或任何識別資訊。
"""

from __future__ import annotations

import hashlib
import math
import struct
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import (  # noqa: E402
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Rectangle,
)

from .canonical_chain import ChainOutputs  # noqa: E402
from .errors import StageError  # noqa: E402
from .report import (  # noqa: E402
    CALIBRATION_STATUS_LABELS,
    CONTENT_SECTIONS,
    METHOD_DISPLAY_NAMES,
    SECTION_ORDER,
    TRANSPORT_STATUS_LABELS,
    WEIGHT_DECISION_LABELS,
    GateRow,
    MethodRow,
    ReportData,
    display_label,
)
from .visual_theme import (  # noqa: E402
    CAMERA_COLORS,
    CHART_TYPE,
    OUTCOME_COLORS,
    PAIR_CHART_TYPE,
    PALETTE,
    PANEL_CHART_TYPE,
    QUALITY_COLORS,
    READINESS_COLORS,
    SIDE_COLORS,
    SPACING,
    chart_rc,
    figure_source,
    model_color,
    model_marker,
    register_colormaps,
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
    "count_label",
    "units",
    "takeaway",
    "width_px",
    "height_px",
    "contains_identifiable_media",
)


def _method_label(code: str) -> str:
    return display_label(METHOD_DISPLAY_NAMES, code, kind="method")


FIGURE_SIZE = (SPACING["figure_width_in"], SPACING["figure_height_in"])
DPI = int(SPACING["dpi"])
MIN_WIDTH_PX = 1200
MIN_HEIGHT_PX = 600
MIN_BYTES = 10_000
MIN_ALT_LENGTH = 20

_MODEL_LABELS: Mapping[str, str] = {
    "alphapose": "AlphaPose",
    "detectron": "Detectron",
    "openpose": "OpenPose",
}
_COVERAGE_KIND_LABELS: Mapping[str, str] = {
    "all_clips": "全部影片",
    "gate_primary_set": "達標主分析集",
    "ranked": "依信心分數排序",
}
_GRADE_LABELS: Mapping[str, str] = {
    "Strong": "強",
    "Moderate": "中等",
    "Weak": "弱",
    "Not validated": "尚未驗證",
}
_CHECKLIST_ACTION_LABELS: Mapping[str, str] = {
    "report": "可報告（附品質旗標）",
    "caution": "謹慎（加註限制）",
    "stop": "停止報告",
}
_CHECKLIST_ITEM_LABELS: Mapping[str, str] = {
    "影片長度／步態週期數": "影片長度／步態週期數",
    "缺失率與長段缺漏": "缺失率與長段缺漏",
    "時間窗位置": "時間窗位置",
    "模型選擇": "模型選擇",
    "跨模型一致": "跨模型一致",
    "相機視角與場域": "相機視角與場域",
}
_ARTIFACT_LABELS: Mapping[str, str] = {
    "internal": "核心誤差結果",
    "reliability": "可靠度分析",
    "fusion": "融合結果",
    "stress_pose": "姿勢壓力測試",
    "transport": "跨相機移轉",
    "calibration": "校準區間",
    "weights": "權重探索",
    "window_sweep": "視窗長度掃描",
    "camera_stratified": "相機分層",
    "agreement": "模型一致度",
}
_STRESS_FAMILY_ORDER: tuple[str, ...] = (
    "reference",
    "window",
    "channel_shift",
    "filter",
    "peak",
    "resampling",
    "dropped_frames",
    "jitter",
    "missing",
)
_STRESS_FAMILY_LABELS: Mapping[str, str] = {
    "reference": "基準",
    "window": "視窗位移",
    "channel_shift": "通道位移",
    "filter": "濾波",
    "peak": "峰值偵測",
    "resampling": "重取樣",
    "dropped_frames": "掉格",
    "jitter": "時間抖動",
    "missing": "缺值",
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
    count_label: str | None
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
    dirty_check_ignored_paths: tuple[str, ...] = ()


def _validate_ignored_paths(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        raise StageError(
            "visuals",
            "visual registry dirty_check_ignored_paths must be a list of paths",
        )
    validated: list[str] = []
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise StageError(
                "visuals",
                "visual registry dirty_check_ignored_paths must be a list of paths",
            )
        pure = PurePosixPath(item)
        if pure.is_absolute() or ".." in pure.parts or "\\" in item or pure.as_posix() != item:
            raise StageError(
                "visuals",
                "visual registry dirty_check_ignored_paths must contain repo-relative paths",
            )
        validated.append(item)
    return tuple(validated)


def registry_from_payload(payload: Mapping[str, Any]) -> VisualRegistry:
    """Decode the validated visual registry into typed assets."""

    assets = tuple(
        VisualAsset(
            id=str(row["id"]),
            section=str(row["section"]),
            type=str(row["type"]),
            source=str(row["source"]),
            license=str(row["license"]),
            sha256=str(row["sha256"]),
            alt_text=str(row["alt_text"]),
            synthetic=bool(row["synthetic"]),
            path=str(row["path"]),
            caption=str(row["caption"]),
            n=row["n"] if isinstance(row.get("n"), int) else None,
            count_label=str(row["count_label"]) if row.get("count_label") else None,
            units=str(row["units"]) if row.get("units") else None,
            takeaway=str(row["takeaway"]) if row.get("takeaway") else None,
            width_px=int(row["width_px"]),
            height_px=int(row["height_px"]),
            contains_identifiable_media=bool(row["contains_identifiable_media"]),
        )
        for row in payload["assets"]
    )
    ignored_paths = _validate_ignored_paths(payload.get("dirty_check_ignored_paths", []))
    return VisualRegistry(
        visuals_git_commit=str(payload["visuals_git_commit"]),
        visuals_git_dirty=bool(payload["visuals_git_dirty"]),
        uv_lock_sha256=str(payload["uv_lock_sha256"]),
        source_report_run_id=str(payload["source_report_run_id"]),
        source_report_git_commit=str(payload["source_report_git_commit"]),
        generated_at_utc=str(payload["generated_at_utc"]),
        source_report_sha256=str(payload["source_report_sha256"]),
        source_report_path=str(payload["source_report_path"]),
        assets=assets,
        dirty_check_ignored_paths=ignored_paths,
    )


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
        count_label: str | None = None,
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
                count_label=count_label,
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
    dirty_check_ignored_paths: Sequence[str] = (),
) -> VisualRegistry:
    """渲染全部簡報視覺並回傳通過驗證的登記冊。"""

    if report.provenance.artifact_role != "canonical":
        raise StageError("visuals", "visuals require a canonical report run")
    if report.provenance.git_dirty and not allow_dirty:
        raise StageError("visuals", "cannot build visuals from a dirty report run")
    if visuals_git_dirty and not allow_dirty:
        raise StageError(
            "visuals",
            "a dirty visual build cannot be canonical; commit or stash changes, or "
            "pass --allow-dirty for local reproduction (manifest will record git_dirty=true)",
        )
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
        section="accuracy",
        asset_type="data_chart",
        path=out_dir / "mae_dot_ci.png",
        source="results/deck_numbers.json#methods",
        alt_text=_mae_alt(report),
        caption="各方法步頻誤差的平均絕對誤差與 95% 信賴區間（步／分鐘）",
        n=report.methods[0].n_participants,
        count_label="參與者數",
        units="steps/min",
        takeaway=_mae_takeaway(report),
    )
    if report.representative_clip is not None:
        _render_model_disagreement(report, out_dir / "model_disagreement.png")
        builder.add(
            asset_id="model_disagreement",
            section="why_trust",
            asset_type="data_chart",
            path=out_dir / "model_disagreement.png",
            source="results/deck_numbers.json#representative_clip",
            alt_text=_model_disagreement_alt(report),
            caption="同一段步態影片：三個姿勢估計模型的步頻比較（步／分鐘）",
            n=len(report.representative_clip.models),
            count_label="模型數",
            units="steps/min",
            takeaway=_model_disagreement_takeaway(report),
        )
    else:
        _render_disabled_panel(
            out_dir / "model_disagreement.png",
            title="代表片段：面板停用",
            detail="模型一致度面板不可用，因此沒有模型分歧圖。",
        )
        builder.add(
            asset_id="model_disagreement",
            section="why_trust",
            asset_type="data_structure",
            path=out_dir / "model_disagreement.png",
            source="report panel config",
            alt_text="模型一致度面板不可用，因此不顯示代表片段的模型步頻比較圖。",
            caption="代表片段面板停用（沒有模型分歧資料）",
            units="模型比較（無量測單位）",
            takeaway="沒有模型一致度面板時，不展示模型分歧。",
        )
    _render_subject_errors(report, out_dir / "subject_errors_p2.png")
    builder.add(
        asset_id="per_subject_errors",
        section="accuracy",
        asset_type="data_chart",
        path=out_dir / "subject_errors_p2.png",
        source="results/deck_numbers.json#methods[P2]",
        alt_text=_subject_alt(report),
        caption="本研究方法：逐位參與者的步頻誤差（步／分鐘）",
        n=len(_method(report.methods, "P2").subject_errors),
        count_label="參與者數",
        units="steps/min",
        takeaway=_subject_takeaway(report),
    )
    _render_calibration_bins(report, out_dir / "calibration_bins.png")
    builder.add(
        asset_id="calibration_bins",
        section="reliability",
        asset_type="data_chart",
        path=out_dir / "calibration_bins.png",
        source="results/deck_numbers.json#reliability.bins",
        alt_text=_calibration_alt(report),
        caption="依信心分數分箱的步頻誤差中位數與四分位距（步／分鐘）",
        n=sum(bin_row.n for bin_row in report.reliability.bins),
        count_label="預測筆數",
        units="steps/min",
        takeaway=_calibration_takeaway(report),
    )
    _render_reliability_ranking(report, out_dir / "reliability_ranking.png")
    builder.add(
        asset_id="reliability_ranking",
        section="reliability",
        asset_type="data_chart",
        path=out_dir / "reliability_ranking.png",
        source="results/deck_numbers.json#reliability.points",
        alt_text=_reliability_alt(report),
        caption="信心分數與步頻誤差的排名百分位對照",
        n=len(report.reliability.points),
        count_label="對照點數",
        units="排名百分位",
        takeaway=_reliability_takeaway(report),
    )
    _render_coverage_curve(report, out_dir / "coverage_curve.png")
    builder.add(
        asset_id="coverage_curve",
        section="limitations",
        asset_type="data_chart",
        path=out_dir / "coverage_curve.png",
        source="results/deck_numbers.json#coverage.points",
        alt_text=_coverage_alt(report),
        caption="覆蓋率與本研究方法步頻誤差的取捨（步／分鐘）",
        n=report.coverage.curve_universe_clips,
        count_label="片段數",
        units="steps/min",
        takeaway=_coverage_takeaway(report),
    )
    _render_stress_window_summary(report, out_dir / "stress_window_summary.png")
    window_conditions = report.window.n_conditions if report.window is not None else 0
    builder.add(
        asset_id="stress_window_summary",
        section="robustness",
        asset_type="data_chart",
        path=out_dir / "stress_window_summary.png",
        source="results/deck_numbers.json#stress；results/deck_numbers.json#window",
        alt_text=_stress_window_alt(report),
        caption="壓力與視窗檢查：誤差範圍與安全視窗（步／分鐘）",
        n=report.stress.n_conditions + window_conditions,
        count_label="條件數",
        units="steps/min",
        takeaway=_stress_window_takeaway(report),
    )
    _render_transport_dumbbell(report, out_dir / "transport_dumbbell.png")
    builder.add(
        asset_id="transport_dumbbell",
        section="robustness",
        asset_type="data_chart",
        path=out_dir / "transport_dumbbell.png",
        source="results/deck_numbers.json#transport.participants",
        alt_text=_transport_alt(report),
        caption="同相機與跨相機的參與者層級誤差比較（啞鈴圖）",
        n=len(report.transport.participants),
        count_label="參與者數",
        units="steps/min",
        takeaway=_transport_takeaway(report),
    )
    _render_readiness_matrix(report, out_dir / "readiness_matrix.png")
    builder.add(
        asset_id="dataset_readiness_matrix",
        section="data",
        asset_type="data_chart",
        path=out_dir / "readiness_matrix.png",
        source="docs/external-transport-protocol.md#7-dataset-readiness-matrix",
        alt_text=_readiness_alt(report),
        caption="資料集就緒矩陣：哪些資料集能檢驗完整分析設計",
        n=len(report.readiness),
        count_label="資料集數",
        units="個資料集",
        takeaway=_readiness_takeaway(report),
    )
    _render_before_after_comparison(report, out_dir / "before_after_comparison.png")
    builder.add(
        asset_id="before_after_comparison",
        section="before_after",
        asset_type="data_structure",
        path=out_dir / "before_after_comparison.png",
        source="results/deck_numbers.json#methods；docs/proposal-2026-11-18/",
        alt_text=(
            "提案與期末階段對照示意（非參與者資料）：左欄為 2026-11-18 提案，"
            "右欄為 2026-12-05 進入校準與最終報告的期末階段，依研究問題、資料、方法與結果四列對照；"
            "提案聚焦可靠度加權融合與光流補位，期末階段轉為可信邊界與停止報告條件。"
        ),
        caption="提案與期末階段對照示意：研究問題、資料、方法與結果",
        synthetic=True,
        units="研究設計（無量測單位）",
        takeaway="同樣的資料與模型，結論從「誰比較準」變成「什麼時候不能報」。",
    )
    _render_three_act_map(out_dir / "three_act_map.png")
    builder.add(
        asset_id="three_act_map",
        section="timeline",
        asset_type="data_structure",
        path=out_dir / "three_act_map.png",
        source="src/gait_analysis/visuals.py#_render_three_act_map",
        alt_text=(
            "研究流程示意圖（非參與者資料）：三幕依序為初步做法與發現、"
            "檢視問題與轉向、調整後的做法與結果；前期追求模型排名，後期界定可信邊界與停止條件。"
        ),
        caption="研究設計流程示意：三幕與判定規則",
        synthetic=True,
        units="研究流程（無量測單位）",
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
            "決策邊界示意圖（非參與者資料）：點估計需要單位、參考值、"
            "校準狀態與品質旗標；區間需要參與者層級校準；資料或場域不足時停止報告。"
        ),
        caption="可信邊界示意：點估計→區間→可行動的報告",
        synthetic=True,
        units="決策邊界（無量測單位）",
        takeaway="當資料、校準或場域不足時，停止報告比給出一個漂亮數字更誠實。",
    )
    _render_positioning_comparison(out_dir / "positioning_comparison.png")
    builder.add(
        asset_id="positioning_comparison",
        section="positioning",
        asset_type="data_structure",
        path=out_dir / "positioning_comparison.png",
        source="src/gait_analysis/visuals.py#_render_positioning_comparison",
        alt_text=(
            "研究定位對照示意（非參與者資料）：左欄列出既有影像步態研究已建立的方向，"
            "包含姿勢模型信心分數、跨模型比較與不確定性量化；右欄列出本研究的不同，"
            "包含組合誤差訊號、以共形預測建立停止報告條件、"
            "把可靠度加權與選擇性輸出放進同一評估框架，以及保留負面結果。"
        ),
        caption="研究定位對照示意：既有基礎與本研究的不同",
        synthetic=True,
        units="研究定位（無量測單位）",
        takeaway="信心分數與跨模型比較不是本研究提出；差異在組合訊號、停止報告條件與共同評估框架。",
    )
    primary_80 = report.calibration.primary.target(0.8)
    _render_calibration_loo_diagram(
        out_dir / "calibration_loo_diagram.png", primary_80.n_participants
    )
    builder.add(
        asset_id="calibration_loo_diagram",
        section="questions",
        asset_type="data_structure",
        path=out_dir / "calibration_loo_diagram.png",
        source="src/gait_analysis/visuals.py#_render_calibration_loo_diagram",
        alt_text=(
            "四個研究問題與留一參與者校準示意圖（非參與者資料）："
            "四個問題依序為哪個模型比較準、信心分數能不能預測誤差、"
            "換條件與換相機是否仍成立、不確定性怎麼變成可檢查的區間；"
            f"下方為 {primary_80.n_participants} 位參與者輪流被留出，"
            "其餘參與者提供留一殘差，用來決定 80% 區間寬度，"
            "再套用到留出者並檢查是否覆蓋參考步頻。"
        ),
        caption=(f"四問題與留一參與者校準設計：{primary_80.n_participants} 人輪流留出（示意）"),
        synthetic=True,
        units="校準設計（無量測單位）",
        takeaway="每個人當一次留出者；區間寬度只由其他人的殘差決定。",
    )
    _render_calibration_intervals_80(report, out_dir / "calibration_intervals_80.png")
    builder.add(
        asset_id="calibration_intervals_80",
        section="calibration",
        asset_type="data_chart",
        path=out_dir / "calibration_intervals_80.png",
        source=(
            "results/deck_numbers.json#calibration.primary.targets[coverage_target=0.8].intervals"
        ),
        alt_text=_intervals_80_alt(report),
        caption=(
            f"80% 校準區間：{primary_80.hits}/{primary_80.n_participants} 命中"
            f"（平均寬度 {primary_80.mean_width_steps_min:.2f} 步／分鐘）"
        ),
        n=primary_80.n_participants,
        count_label="參與者數",
        units="steps/min",
        takeaway=(
            f"80% 區間 {primary_80.hits}/{primary_80.n_participants} 命中，"
            f"平均寬度 {primary_80.mean_width_steps_min:.2f} 步／分鐘；"
            f"判定為「{CALIBRATION_STATUS_LABELS[primary_80.decision.status]}」。"
        ),
    )
    _render_calibration_per_participant(report, out_dir / "calibration_per_participant.png")
    builder.add(
        asset_id="calibration_per_participant",
        section="backup_thresholds",
        asset_type="data_chart",
        path=out_dir / "calibration_per_participant.png",
        source=(
            "results/deck_numbers.json#calibration.primary.targets[coverage_target=0.8].intervals"
        ),
        alt_text=_per_participant_calibration_alt(report),
        caption="80% 逐位參與者誤差與區間寬度（依誤差排序）",
        n=primary_80.n_participants,
        count_label="參與者數",
        units="steps/min",
        takeaway=_per_participant_calibration_takeaway(report),
    )
    _render_calibration_tradeoff(report, out_dir / "calibration_tradeoff_80_90.png")
    primary_90 = report.calibration.primary.target(0.9)
    builder.add(
        asset_id="calibration_tradeoff_80_90",
        section="calibration",
        asset_type="data_chart",
        path=out_dir / "calibration_tradeoff_80_90.png",
        source="results/deck_numbers.json#calibration.primary.targets",
        alt_text=_calibration_tradeoff_alt(report),
        caption="80% 與 90% 覆蓋率與區間寬度取捨",
        n=primary_80.n_participants,
        count_label="參與者數",
        units="steps/min、%",
        takeaway=(
            f"80% 目標 {primary_80.hits}/{primary_80.n_participants} 命中、平均寬度 "
            f"{primary_80.mean_width_steps_min:.2f} 步／分鐘；90% 目標 {primary_90.hits}/"
            f"{primary_90.n_participants} 命中、平均寬度 "
            f"{primary_90.mean_width_steps_min:.2f} 步／分鐘；兩者一起看。"
        ),
    )
    _render_weight_simplex_grid(report, out_dir / "weight_simplex_grid.png")
    selected = report.weights.full_sample_weights
    builder.add(
        asset_id="weight_simplex_grid",
        section="weights",
        asset_type="data_chart",
        path=out_dir / "weight_simplex_grid.png",
        source="results/deck_numbers.json#weights.surface",
        alt_text=_weight_simplex_alt(report),
        caption=(f"三模型權重網格：{len(report.weights.surface)} 點誤差表面（全樣本描述）"),
        n=len(report.weights.surface),
        count_label="網格點數",
        units="steps/min",
        takeaway=(
            f"全樣本選中 AlphaPose {selected.alphapose:.2f}／Detectron "
            f"{selected.detectron:.2f}／OpenPose {selected.openpose:.2f}；"
            "只用於描述，不作樣本外評估。"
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
        section="weights",
        asset_type="data_chart",
        path=out_dir / "weight_oof_comparison.png",
        source="results/deck_numbers.json#weights.oof",
        alt_text=_weight_oof_alt(report),
        caption="逐位參與者樣本外誤差比較（步／分鐘）",
        n=len(oof),
        count_label="參與者數",
        units="steps/min",
        takeaway=(
            f"平均樣本外誤差：Detectron {detectron_mean:.2f}、格子搜尋 {grid_mean:.2f}、"
            f"基因演算法 {genetic_mean:.2f} 步／分鐘；比較判定為「{weight_decision}」，"
            "只作探索性次要分析。"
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
            "相機視角抽象示意，無人物：左側為側面（矢狀面），量步長與步幅；"
            "右側為正面（冠狀面），量步寬與左右搖擺；圖中只有相機方塊、行走方向箭頭與地面線。"
        ),
        caption="相機視角示意：側面（矢狀面）與正面（冠狀面）",
        synthetic=True,
        units="相機視角（無量測單位）",
        takeaway="側面看步長與步幅，正面看步寬與左右搖擺；不同視角不能混成同一個數字。",
    )

    _render_methods_evolution(report, out_dir / "methods_evolution.png")
    builder.add(
        asset_id="methods_evolution",
        section="methods",
        asset_type="data_structure",
        path=out_dir / "methods_evolution.png",
        source="src/gait_analysis/visuals.py#_render_methods_evolution",
        alt_text=_methods_evolution_alt(report),
        caption="方法演進示意：四層設計與九階段管線",
        synthetic=True,
        units="方法層次（無量測單位）",
        takeaway=_methods_evolution_takeaway(report),
    )
    _render_synthetic_skeleton(out_dir / "synthetic_skeleton.png")
    builder.add(
        asset_id="synthetic_skeleton",
        section="older_adults",
        asset_type="synthetic_pose",
        path=out_dir / "synthetic_skeleton.png",
        source="src/gait_analysis/visuals.py#synthetic_skeleton_fixture",
        alt_text=(
            "合成骨架示意圖（非參與者資料）：三個動作相位為腳跟著地、"
            "支撐中期與腳尖離地；左腳、右腳與軀幹使用不同顏色與文字圖例。"
        ),
        caption="合成骨架動作相位示意：腳跟著地、支撐中期、腳尖離地",
        synthetic=True,
        units="合成示意（無量測單位）",
        takeaway="同一個動作、不同姿勢模型可能給出不同步頻。",
    )
    _render_checklist(report, out_dir / "trust_checklist.png")
    builder.add(
        asset_id="trust_checklist",
        section="checklist",
        asset_type="data_structure",
        path=out_dir / "trust_checklist.png",
        source="results/deck_numbers.json#checklist",
        alt_text=_checklist_alt(report),
        caption=f"可信使用檢查表：{len(report.checklist)} 個條件、報告動作與證據等級",
        units="檢查表（無量測單位）",
        takeaway="報告數字必須同時帶品質旗標、不確定性與適用邊界。",
    )
    _render_provenance(report, out_dir / "provenance_manifest.png")
    builder.add(
        asset_id="provenance_manifest",
        section="references",
        asset_type="data_structure",
        path=out_dir / "provenance_manifest.png",
        source="results/deck_numbers.json#provenance",
        alt_text=_provenance_alt(report),
        caption="報告執行紀錄與核心產物雜湊（路徑已遮蔽）",
        units="報告溯源（無量測單位）",
        takeaway="每個結果都能回溯到程式提交、設定、模型與輸入雜湊。",
    )
    _render_glossary_panel(out_dir / "glossary_panel.png")
    builder.add(
        asset_id="glossary_panel",
        section="backup_glossary",
        asset_type="data_structure",
        path=out_dir / "glossary_panel.png",
        source="src/gait_analysis/visuals.py#_render_glossary_panel",
        alt_text=(
            "名詞釋義示意（非參與者資料）：列出五個名詞的解釋。"
            "步頻是每分鐘步數（步／分鐘）；平均絕對誤差是預測值與參考值差距的平均"
            "（步／分鐘）；共形預測用過去誤差分布決定區間寬度，讓新個體有指定命中率；"
            "共同失效是多個模型在同一片段一起出錯；跨相機外推只換視角、不換場域，"
            "不是外部驗證。"
        ),
        caption="名詞釋義示意：步頻、誤差、共形預測與邊界",
        synthetic=True,
        units="名詞釋義（無量測單位）",
        takeaway="被問到名詞時用這頁回答，答完回到主線。",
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
        dirty_check_ignored_paths=tuple(dirty_check_ignored_paths),
    )
    payload = visual_registry_to_payload(registry)
    expected_visual_ids, expected_visual_sections = report_visual_expectations(report)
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


# ---------------------------------------------------------------------------
# 樣式、輸出與顯示文字輔助
# ---------------------------------------------------------------------------


def _style(type_map: Mapping[str, float] = CHART_TYPE) -> None:
    register_colormaps()
    rc = chart_rc()
    rc.update(
        {
            "font.size": type_map["tick_pt"],
            "axes.titlesize": type_map["panel_title_pt"],
            "axes.labelsize": type_map["axis_label_pt"],
            "xtick.labelsize": type_map["tick_pt"],
            "ytick.labelsize": type_map["tick_pt"],
            "legend.fontsize": type_map["legend_pt"],
        }
    )
    plt.rcParams.update(rc)


def _new_fig(
    height: float = FIGURE_SIZE[1],
    *,
    width: float = FIGURE_SIZE[0],
    type_map: Mapping[str, float] = CHART_TYPE,
) -> tuple[Any, Any]:
    _style(type_map)
    fig, ax = plt.subplots(figsize=(width, height), dpi=DPI)
    fig.patch.set_facecolor(PALETTE["canvas"])
    ax.set_facecolor(PALETTE["surface"])
    return fig, ax


def _new_grid(
    nrows: int,
    ncols: int,
    *,
    height: float = FIGURE_SIZE[1],
    width: float = FIGURE_SIZE[0],
    sharey: bool = False,
    type_map: Mapping[str, float] = CHART_TYPE,
) -> tuple[Any, Any]:
    _style(type_map)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(width, height),
        dpi=DPI,
        sharey=sharey,
    )
    fig.patch.set_facecolor(PALETTE["canvas"])
    for ax in np.ravel(axes):
        ax.set_facecolor(PALETTE["surface"])
    return fig, axes


def _save(
    fig: Any,
    path: Path,
    *,
    left: float = 0.06,
    right: float = 0.985,
    top: float = 0.88,
    bottom: float = 0.11,
    adjust: bool = True,
    type_map: Mapping[str, float] = CHART_TYPE,
    source: str | None = None,
) -> None:
    fig.text(
        0.5,
        SPACING["source_footer_y"],
        f"來源：{source if source is not None else figure_source(path)}",
        ha="center",
        va="bottom",
        fontsize=type_map["footer_pt"],
        color=PALETTE["ink_muted"],
    )
    if adjust:
        fig.subplots_adjust(
            left=left,
            right=right,
            top=top,
            bottom=max(bottom, 0.075),
        )
    fig.savefig(path, dpi=DPI, metadata={"Software": "gait-analysis visuals"})
    plt.close(fig)


def _participant_label(participant_id: str) -> str:
    digits = "".join(ch for ch in participant_id if ch.isdigit())
    if not digits:
        return "參與者"
    return f"參與者 {int(digits):02d}"


def _model_display(name: str) -> str:
    lowered = name.strip().replace("_", "").lower()
    for key, value in _MODEL_LABELS.items():
        if key == lowered:
            return value
    return name.strip()


def _signed(value: float) -> str:
    if abs(value) < 0.005:
        return "0.00"
    return f"{value:+.2f}"


def _fig_title(
    fig: Any,
    text: str,
    *,
    x: float = 0.04,
    y: float = 0.972,
    type_map: Mapping[str, float] = CHART_TYPE,
) -> None:
    fig.suptitle(
        text,
        x=x,
        y=y,
        ha="left",
        va="top",
        fontsize=type_map["figure_title_pt"],
        fontweight="bold",
        color=PALETTE["ink"],
    )


def _round_box(
    ax: Any,
    x: float,
    y: float,
    width: float,
    height: float,
    *,
    face: str,
    edge: str,
    linewidth: float = 1.3,
    hatch: str | None = None,
    zorder: int = 1,
) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.008,rounding_size=0.07",
            facecolor=face,
            edgecolor=edge,
            linewidth=linewidth,
            hatch=hatch,
            zorder=zorder,
        )
    )


def _diagram_axes(
    height: float = 6.6,
    *,
    type_map: Mapping[str, float] = CHART_TYPE,
) -> tuple[Any, Any]:
    fig, ax = _new_fig(type_map=type_map)
    ax.set_xlim(0.0, 12.0)
    ax.set_ylim(0.0, height)
    ax.axis("off")
    return fig, ax


# ---------------------------------------------------------------------------
# 資料圖表
# ---------------------------------------------------------------------------


def _render_mae_dot(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    rows = sorted(report.methods, key=lambda row: row.mae_steps_min)
    fig, ax = _new_fig(type_map=ct)
    y = np.arange(len(rows), dtype=float)
    for index, row in enumerate(rows):
        if row.ci_low_steps_min is not None and row.ci_high_steps_min is not None:
            ax.hlines(
                index,
                row.ci_low_steps_min,
                row.ci_high_steps_min,
                color=PALETTE["primary_mid"],
                linewidth=2.4,
                alpha=0.85,
                zorder=1,
            )
    for index, row in enumerate(rows):
        is_ours = row.method == "P2"
        if row.is_oracle:
            ax.scatter(
                row.mae_steps_min,
                index,
                s=95,
                facecolors=PALETTE["surface"],
                edgecolors=PALETTE["ink_muted"],
                linewidths=1.8,
                zorder=3,
            )
        else:
            color = PALETTE["accent"] if is_ours else PALETTE["primary"]
            ax.scatter(row.mae_steps_min, index, s=95, color=color, zorder=3)
        label_x = row.mae_steps_min + 0.42
        if row.ci_high_steps_min is not None:
            label_x = max(label_x, row.ci_high_steps_min + 0.35)
        ax.text(
            label_x,
            index,
            f"{row.mae_steps_min:.2f}",
            va="center",
            ha="left",
            fontsize=ct["tick_pt"],
            fontweight="bold" if is_ours else "normal",
            color=PALETTE["accent"] if is_ours else PALETTE["ink"],
        )
    ax.set_yticks(y, [_method_label(row.method) for row in rows])
    for label in ax.get_yticklabels():
        if label.get_text() == METHOD_DISPLAY_NAMES["P2"]:
            label.set_color(PALETTE["accent"])
            label.set_fontweight("bold")
    threshold = _gate(report.gates, "G1").threshold
    ax.axvline(threshold, color=PALETTE["accent"], linestyle="--", linewidth=1.4, zorder=0)
    ax.text(
        threshold + 0.3,
        len(rows) - 0.05,
        f"整體精度門檻 {threshold:.2f} 步／分鐘",
        color=PALETTE["accent"],
        va="top",
        ha="left",
        fontsize=ct["annotation_pt"],
        fontweight="bold",
    )
    ours = _method(report.methods, "P2")
    ax.text(
        0.99,
        0.02,
        f"{ours.n_participants} 位參與者、{ours.n_clips} 個片段",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=ct["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    ax.set_xlim(0.0, 19.2)
    ax.set_ylim(-0.65, len(rows) + 0.15)
    ax.set_xlabel("平均絕對誤差（步／分鐘）")
    ax.set_title(
        "各方法步頻誤差的平均絕對誤差與 95% 信賴區間",
        loc="left",
        pad=14,
    )
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    _save(fig, path, left=0.31, right=0.985, top=0.875, bottom=0.19, type_map=ct)


def _render_model_disagreement(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    rep = report.representative_clip
    if rep is None:
        raise StageError("visuals", "model disagreement needs a representative clip")
    fig, ax = _new_fig(type_map=ct)
    count = len(rep.models)
    for index, (model, value) in enumerate(zip(rep.models, rep.cadence_steps_min, strict=True)):
        y = count - 1 - index
        ax.barh(
            y,
            value,
            height=0.46,
            color=model_color(model),
            alpha=0.92,
            zorder=2,
        )
        ax.text(
            value + 3.0,
            y,
            f"{value:.2f} 步／分鐘",
            va="center",
            ha="left",
            fontsize=ct["tick_pt"],
            fontweight="bold",
            color=PALETTE["ink"],
        )
    reference = rep.reference_cadence_steps_min
    ax.axvline(reference, color=PALETTE["accent"], linestyle="--", linewidth=1.6, zorder=3)
    ax.text(
        reference + 1.8,
        count - 0.22,
        f"Xsens 參考值 {reference:.2f} 步／分鐘",
        color=PALETTE["accent"],
        va="top",
        ha="left",
        fontsize=ct["annotation_pt"],
        fontweight="bold",
    )
    ax.text(
        292.0,
        -0.55,
        f"模型間差距 {rep.cadence_range_steps_min:.2f} 步／分鐘",
        color=PALETTE["ink_muted"],
        va="center",
        ha="right",
        fontsize=ct["annotation_pt"],
    )
    ax.set_yticks(
        np.arange(count, dtype=float),
        [_model_display(model) for model in reversed(rep.models)],
    )
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.0, 300.0)
    ax.set_ylim(-0.78, count - 0.15)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_xlabel("步頻（步／分鐘）")
    ax.set_title(
        "同一段步態影片：三個姿勢估計模型的步頻比較",
        loc="left",
        pad=14,
    )
    _save(fig, path, type_map=ct, left=0.145, right=0.985, top=0.875, bottom=0.19)


def _render_subject_errors(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    method = _method(report.methods, "P2")
    rows = sorted(method.subject_errors, key=lambda row: row.abs_error_steps_min)
    if not rows:
        raise StageError("visuals", "subject error chart needs participant rows")
    fig, ax = _new_fig(type_map=ct)
    y = np.arange(len(rows), dtype=float)
    mean_error = sum(row.abs_error_steps_min for row in rows) / len(rows)
    worst = rows[-1]
    for index, row in enumerate(rows):
        is_worst = row is worst
        color = PALETTE["accent"] if is_worst else PALETTE["primary"]
        ax.hlines(index, 0.0, row.abs_error_steps_min, color=color, linewidth=2.0, alpha=0.5)
        ax.scatter(row.abs_error_steps_min, index, color=color, s=70, zorder=3)
        ax.text(
            row.abs_error_steps_min + 0.09,
            index,
            f"{row.abs_error_steps_min:.2f}",
            va="center",
            ha="left",
            fontsize=ct["tick_pt"],
            fontweight="bold" if is_worst else "normal",
            color=color if is_worst else PALETTE["ink"],
        )
    ax.axvline(mean_error, color=PALETTE["ink_muted"], linestyle="--", linewidth=1.2)
    ax.text(
        mean_error + 0.06,
        len(rows) + 0.15,
        f"平均 {mean_error:.2f} 步／分鐘",
        color=PALETTE["ink_muted"],
        va="top",
        ha="left",
        fontsize=ct["annotation_pt"],
    )
    ax.set_yticks(y, [_participant_label(row.participant_id) for row in rows])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.09, 3.6)
    ax.set_ylim(-0.65, len(rows) + 0.3)
    ax.set_xlabel("絕對誤差（步／分鐘）")
    ax.set_title("本研究方法：逐位參與者的步頻誤差", loc="left", pad=14)
    _save(fig, path, type_map=ct, left=0.15, right=0.975, top=0.875, bottom=0.19)


def _render_calibration_bins(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    bins = report.reliability.bins
    if not bins:
        raise StageError("visuals", "calibration bins chart needs reliability bins")
    x = np.arange(len(bins), dtype=float)
    medians = np.asarray([item.abs_error_median_steps_min for item in bins], dtype=float)
    q1 = np.asarray([item.abs_error_q1_steps_min for item in bins], dtype=float)
    q3 = np.asarray([item.abs_error_q3_steps_min for item in bins], dtype=float)
    upper = float(max(np.max(q3), np.max(medians))) + 4.0
    fig, ax = _new_fig(type_map=ct)
    ax.errorbar(
        x,
        medians,
        yerr=[medians - q1, q3 - medians],
        fmt="o-",
        color=PALETTE["primary"],
        ecolor=PALETTE["primary_mid"],
        elinewidth=2.2,
        capsize=7,
        markersize=8,
        linewidth=1.5,
        zorder=3,
    )
    for index in range(len(bins)):
        is_tail = index == len(bins) - 1
        ax.text(
            x[index],
            q3[index] + 0.9,
            f"{medians[index]:.2f}",
            ha="center",
            va="bottom",
            fontsize=ct["tick_pt"],
            fontweight="bold" if is_tail else "normal",
            color=PALETTE["accent"] if is_tail else PALETTE["ink"],
        )
    ax.set_xticks(x, [f"第 {item.bin_index + 1} 箱\n樣本 {item.n}" for item in bins])
    ax.set_xlabel("信心分數分箱（由低到高）")
    ax.set_ylabel("步頻絕對誤差（步／分鐘）")
    ax.set_title("依信心分數分箱的步頻誤差中位數與四分位距", loc="left", pad=14)
    ax.set_ylim(0.0, upper)
    ax.set_yticks(np.arange(0.0, upper + 0.1, 5.0))
    tail = bins[-1]
    ax.text(
        0.02,
        0.96,
        f"最高信心箱誤差中位數 {tail.abs_error_median_steps_min:.2f} 步／分鐘",
        transform=ax.transAxes,
        ha="left",
        va="top",
        color=PALETTE["accent"],
        fontsize=ct["annotation_pt"],
        fontweight="bold",
    )
    _save(fig, path, type_map=ct, left=0.10, right=0.98, top=0.875, bottom=0.245)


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


def _render_reliability_ranking(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    reliability = report.reliability
    points = reliability.points
    if not points:
        raise StageError("visuals", "reliability ranking needs per-prediction rows")
    sigma = np.asarray([item.sigma_hat_steps_min for item in points], dtype=float)
    errors = np.asarray([item.abs_error_steps_min for item in points], dtype=float)
    sigma_rank = _percentile_ranks(sigma) * 100.0
    error_rank = _percentile_ranks(errors) * 100.0
    models = sorted({item.model for item in points}, key=_model_display)
    fig, ax = _new_fig(type_map=ct)
    for model in models:
        mask = np.asarray([item.model == model for item in points])
        ax.scatter(
            sigma_rank[mask],
            error_rank[mask],
            s=24,
            alpha=0.62,
            color=model_color(model),
            marker=model_marker(model),
            linewidths=0,
            label=_model_display(model),
        )
    ax.plot([0, 100], [0, 100], color=PALETTE["line"], linestyle="--", linewidth=1.2, zorder=0)
    ax.text(
        4.0,
        96.0,
        "對角線：排名完全一致",
        ha="left",
        va="top",
        fontsize=ct["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    ax.text(
        96.0,
        4.0,
        f"整體排序相關係數 {reliability.overall_spearman:.2f}（95% 信賴區間 "
        f"{reliability.overall_ci_low:.2f}–{reliability.overall_ci_high:.2f}）\n"
        f"參與者內排序相關係數 {reliability.within_subject_spearman:.2f}",
        ha="right",
        va="bottom",
        fontsize=ct["annotation_pt"],
        color=PALETTE["ink"],
        linespacing=1.5,
        bbox={
            "facecolor": PALETTE["surface"],
            "edgecolor": "none",
            "alpha": 0.88,
            "pad": 2.0,
        },
        zorder=6,
    )
    ax.set_xlim(-2.0, 102.0)
    ax.set_ylim(-2.0, 102.0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("信心分數的排名百分位（0–100）")
    ax.set_ylabel("實際誤差的排名百分位（0–100）")
    _fig_title(fig, "信心分數與步頻誤差的排名百分位對照", type_map=ct)
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=max(len(models), 1),
        frameon=False,
        fontsize=ct["legend_pt"],
        markerscale=1.8,
        handletextpad=0.3,
        columnspacing=1.8,
        borderaxespad=0.0,
    )
    _save(fig, path, type_map=ct, left=0.10, right=0.98, top=0.78, bottom=0.19)


def _render_coverage_curve(report: ReportData, path: Path) -> None:
    coverage = report.coverage
    points = sorted(coverage.points, key=lambda item: item.coverage)
    if not points:
        raise StageError("visuals", "coverage curve needs coverage points")
    fig, ax = _new_fig()
    xs = [item.coverage * 100.0 for item in points]
    ys = [item.p2_mae_steps_min for item in points]
    ax.plot(
        xs,
        ys,
        color=PALETTE["primary"],
        marker="o",
        markersize=7,
        linewidth=2.0,
        zorder=3,
    )
    placements: tuple[tuple[tuple[int, int], str, str], ...] = (
        ((-2, 10), "left", "bottom"),
        ((0, 12), "center", "bottom"),
        ((0, -24), "center", "top"),
        ((-4, 12), "right", "bottom"),
        ((0, 10), "left", "bottom"),
        ((0, -14), "center", "top"),
        ((-6, -12), "right", "top"),
    )
    for index, item in enumerate(points):
        is_primary = item.kind == "gate_primary_set"
        is_all = item.kind == "all_clips"
        text = (
            f"{display_label(_COVERAGE_KIND_LABELS, item.kind, kind='coverage kind')}\n"
            f"保留 {item.n_clips} 個片段\n"
            f"誤差 {item.p2_mae_steps_min:.2f}"
        )
        placement_index = min(index, len(placements) - 1)
        xytext, ha, va = placements[placement_index]
        if is_all:
            xytext, ha, va = (-6, -12), "right", "top"
        elif is_primary:
            xytext, ha, va = (0, -14), "center", "top"
        ax.annotate(
            text,
            (xs[index], ys[index]),
            textcoords="offset points",
            xytext=xytext,
            ha=ha,
            va=va,
            fontsize=CHART_TYPE["annotation_soft_pt"],
            color=PALETTE["primary"] if is_primary else PALETTE["ink_muted"],
            fontweight="bold" if is_primary else "normal",
            linespacing=1.35,
            bbox={
                "facecolor": PALETTE["surface"],
                "edgecolor": "none",
                "alpha": 0.88,
                "pad": 1.2,
            },
            zorder=5,
        )
    target_x = coverage.target * 100.0
    ax.axvline(target_x, color=PALETTE["accent"], linestyle="--", linewidth=1.4)
    ax.text(
        target_x + 1.2,
        2.64,
        f"目標覆蓋率 {coverage.target:.0%}",
        ha="left",
        va="top",
        color=PALETTE["accent"],
        fontsize=CHART_TYPE["annotation_pt"],
        fontweight="bold",
    )
    actual_x = coverage.actual_coverage * 100.0
    ax.axvline(actual_x, color=PALETTE["ink_muted"], linestyle=":", linewidth=1.3)
    ax.text(
        actual_x - 1.2,
        2.64,
        f"實際覆蓋率 {coverage.actual_coverage:.0%}",
        ha="right",
        va="top",
        color=PALETTE["ink_muted"],
        fontsize=CHART_TYPE["annotation_pt"],
    )
    ax.set_xlabel("覆蓋率（保留片段比例，%）")
    ax.set_ylabel("本研究方法平均絕對誤差（步／分鐘）")
    ax.set_title("覆蓋率與誤差的取捨：目標未達，且誤差未隨覆蓋率單調改善", loc="left", pad=14)
    ax.set_xlim(14.0, 106.0)
    ax.set_ylim(0.25, 2.72)
    ax.set_xticks([20, 30, 40, 50, 60, 70, 80, 90, 100])
    ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
    ax.grid(axis="x", visible=False)
    _save(fig, path, left=0.11, right=0.98, top=0.865, bottom=0.15)


def _render_transport_dumbbell(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    transport = report.transport
    participants = sorted(transport.participants, key=lambda item: item.delta_mae_steps_min)
    if not participants:
        raise StageError("visuals", "transport dumbbell needs participant rows")
    fig, ax = _new_fig(type_map=ct)
    y = np.arange(len(participants), dtype=float)
    for index, item in enumerate(participants):
        ax.plot(
            [item.same_camera_mae_steps_min, item.cross_camera_mae_steps_min],
            [index - 0.14, index + 0.14],
            color=PALETTE["line"],
            linewidth=1.8,
            zorder=1,
        )
    ax.scatter(
        [item.same_camera_mae_steps_min for item in participants],
        y - 0.14,
        color=CAMERA_COLORS["same"],
        marker="o",
        s=58,
        zorder=3,
    )
    ax.scatter(
        [item.cross_camera_mae_steps_min for item in participants],
        y + 0.14,
        color=CAMERA_COLORS["cross"],
        marker="s",
        s=58,
        zorder=3,
    )
    for index, item in enumerate(participants):
        ax.text(
            4.02,
            index,
            f"同 {item.same_camera_mae_steps_min:.2f} → 跨 "
            f"{item.cross_camera_mae_steps_min:.2f}（{_signed(item.delta_mae_steps_min)}）",
            va="center",
            ha="left",
            fontsize=ct["annotation_soft_pt"],
            color=PALETTE["ink_muted"],
        )
    ax.text(
        4.02,
        len(participants) - 0.25,
        "同相機 → 跨相機（差距）",
        va="bottom",
        ha="left",
        fontsize=ct["annotation_pt"],
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.set_yticks(y, [_participant_label(item.participant_id) for item in participants])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.0, 6.5)
    ax.set_ylim(-0.65, len(participants) - 0.05)
    ax.set_xlabel("參與者層級平均絕對誤差（步／分鐘）")
    _fig_title(fig, "跨相機移轉不被支持：同相機與跨相機誤差比較", type_map=ct)
    status = display_label(
        TRANSPORT_STATUS_LABELS, transport.overall_status, kind="transport status"
    )
    fig.text(
        0.03,
        0.895,
        f"整體判定：{status}；排序相關係數 "
        f"{transport.t1_spearman:.2f}（門檻 {transport.t1_threshold:.2f}）；"
        f"中位差 {transport.t3_median_delta_mae:.2f} 步／分鐘",
        ha="left",
        va="top",
        fontsize=ct["annotation_soft_pt"],
        color=PALETTE["ink_muted"],
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=CAMERA_COLORS["same"],
            markeredgecolor=CAMERA_COLORS["same"],
            markersize=9,
            label="同相機（圓形）",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markerfacecolor=CAMERA_COLORS["cross"],
            markeredgecolor=CAMERA_COLORS["cross"],
            markersize=9,
            label="跨相機（方形）",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.03, 0.842),
        ncol=2,
        frameon=False,
        fontsize=ct["legend_small_pt"],
        handletextpad=0.3,
        columnspacing=1.2,
        borderaxespad=0.0,
    )
    _save(fig, path, type_map=ct, left=0.145, right=0.985, top=0.755, bottom=0.205)


def _readiness_cells(row: Any) -> tuple[str, str, str, str, str]:
    dataset = row.dataset
    if dataset == "TOAGA":
        return (
            "TOAGA\n高齡者步態公開資料集",
            "3 個模型：\nAlphaPose、Detectron、\nOpenPose",
            "有（Videos.zip）",
            "Xsens",
            "可以（透過跨相機\n移轉設計）",
        )
    if dataset == "Health&Gait":
        return (
            "Health & Gait\n高齡者步態公開資料集",
            "1 個模型：\nAlphaPose",
            "沒有，\n只有輪廓影像",
            "OptoGait",
            "不可以（有效樣本數\n僅 1，無法估計）",
        )
    if dataset == "Future external":
        return (
            "未來外部資料集",
            "至少 2 個模型，\n或彩色影像＋姿勢模型",
            "未提供模型時\n必須提供",
            "每個片段\n皆須具備",
            "待執行（需先接上\n轉接器）",
        )
    return (
        str(dataset),
        str(row.models),
        str(row.source_rgb),
        str(row.reference),
        str(row.full_scheme_testable),
    )


def _render_readiness_matrix(report: ReportData, path: Path) -> None:
    fig, ax = _diagram_axes()
    _fig_title(fig, "資料集就緒矩陣：哪些資料集能檢驗完整分析設計")
    headers = ("資料集", "姿勢估計模型", "原始彩色影像", "參考標準", "完整方案可測")
    col_x = (0.45, 2.85, 5.55, 7.35, 8.85)
    header_y = 5.85
    ax.add_patch(
        Rectangle(
            (0.35, 5.62),
            11.3,
            0.56,
            facecolor=PALETTE["surface_alt"],
            edgecolor="none",
            zorder=0,
        )
    )
    for x_pos, label in zip(col_x, headers, strict=True):
        ax.text(
            x_pos,
            header_y,
            label,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["tick_large_pt"],
            fontweight="bold",
            color=PALETTE["ink"],
        )
    row_tops = (5.48, 3.93, 2.38)
    row_height = 1.40
    status_styles = {
        "可以": (READINESS_COLORS["ready"], "bold"),
        "不可以": (READINESS_COLORS["blocked"], "bold"),
        "待執行": (READINESS_COLORS["pending"], "bold"),
    }
    for row_index, row in enumerate(report.readiness):
        top = row_tops[min(row_index, len(row_tops) - 1)]
        center = top - row_height / 2
        ax.axhline(top, xmin=0.03, xmax=0.97, color=PALETTE["line"], linewidth=0.9)
        cells = _readiness_cells(row)
        for col_index, (x_pos, text) in enumerate(zip(col_x, cells, strict=True)):
            if col_index == 0:
                ax.text(
                    x_pos,
                    center,
                    text,
                    ha="left",
                    va="center",
                    fontsize=CHART_TYPE["tick_pt"],
                    fontweight="bold",
                    color=PALETTE["ink"],
                    linespacing=1.4,
                )
            elif col_index == 4:
                prefix = text.split("（", 1)[0]
                color, weight = status_styles.get(
                    prefix,
                    (PALETTE["ink"], "bold"),
                )
                ax.text(
                    x_pos,
                    center,
                    text,
                    ha="left",
                    va="center",
                    fontsize=CHART_TYPE["body_medium_pt"],
                    fontweight=weight,
                    color=color,
                    linespacing=1.4,
                )
            else:
                ax.text(
                    x_pos,
                    center,
                    text,
                    ha="left",
                    va="center",
                    fontsize=CHART_TYPE["body_medium_pt"],
                    color=PALETTE["ink_muted"],
                    linespacing=1.4,
                )
    ax.axhline(2.38, xmin=0.03, xmax=0.97, color=PALETTE["line"], linewidth=0.9)
    ax.text(
        0.45,
        0.72,
        "Xsens：動作捕捉參考系統；OptoGait：光學步態量測系統；Videos.zip：公開彩色影片檔。",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    _save(fig, path, left=0.02, right=0.98, top=0.88, bottom=0.06)


def _render_before_after_comparison(report: ReportData, path: Path) -> None:
    fig, ax = _diagram_axes()
    _fig_title(fig, "提案與期末階段對照：研究問題、資料、方法與結果")
    p2 = _method(report.methods, "P2")
    best_model = _method(report.methods, "B3")
    target_80 = report.calibration.primary.target(0.8)
    dataset = report.dataset
    headers = (
        (2.75, "提案：2026-11-18", PALETTE["ink_muted"]),
        (6.55, "期末階段：2026-12-05", PALETTE["primary"]),
    )
    for x, label, color in headers:
        ax.text(
            x,
            5.55,
            label,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["panel_title_pt"],
            fontweight="bold",
            color=color,
        )
    rows = (
        (
            "研究問題",
            "可靠度加權融合\n能不能改善步頻？",
            "什麼時候可以相信\n這個步頻、什麼時候\n停止報告？",
        ),
        (
            "資料",
            "TOAGA 與 Health & Gait\n外部前導（僅單模型）",
            f"TOAGA {dataset.n_participants} 位參與者、"
            f"{dataset.n_complete_case_clips} 個完整三元組；\n"
            "Health & Gait 僅作單模型可攜性提醒",
        ),
        (
            "方法",
            "可靠度加權融合＋光流補位",
            "精度基準、可靠度、壓力測試、跨相機外推；\n不執行光流補位",
        ),
        (
            "結果",
            "待三週驗證",
            f"融合未勝最佳單模型（{p2.mae_steps_min:.2f} 對\n"
            f"{best_model.mae_steps_min:.2f} 步／分鐘）；"
            "跨相機外推不被支持；\n"
            f"80% 區間 {target_80.hits}/{target_80.n_participants} 命中、平均寬度\n"
            f"{target_80.mean_width_steps_min:.2f} 步／分鐘",
        ),
    )
    centers = (4.72, 3.52, 2.32, 1.12)
    for index, (label, proposal, closing) in enumerate(rows):
        center = centers[index]
        if index:
            rule_y = center + 0.60
            ax.plot([0.35, 11.65], [rule_y, rule_y], color=PALETTE["line_soft"], linewidth=0.9)
        ax.text(
            0.40,
            center,
            label,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["panel_title_pt"],
            fontweight="bold",
            color=PALETTE["ink"],
        )
        ax.text(
            2.75,
            center,
            proposal,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["body_pt"],
            color=PALETTE["ink_muted"],
            linespacing=1.45,
        )
        ax.text(
            6.55,
            center,
            closing,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["body_pt"],
            color=PALETTE["ink"],
            linespacing=1.45,
        )
    ax.plot([6.15, 6.15], [0.55, 5.35], color=PALETTE["line"], linewidth=1.0)
    _save(fig, path, left=0.02, right=0.98, top=0.88, bottom=0.06)


def _render_three_act_map(path: Path) -> None:
    fig, ax = _diagram_axes()
    _fig_title(fig, "三幕研究設計：從初步發現到可信邊界")
    acts = (
        (
            2.1,
            "2026-11-18",
            "第一幕｜初步做法與發現",
            "三個姿勢模型與融合排名\n可靠度加權假設\n平均誤差與不確定性",
        ),
        (
            6.0,
            "2026-12-02",
            "第二幕｜檢視與轉向",
            "覆蓋率不足與共同失效\n跨相機邊界\n舊提案線封存、不再當結果",
        ),
        (
            9.9,
            "2026-12-05",
            "第三幕｜調整後的做法與結果",
            "參與者層級校準\n80% 區間與寬度取捨\n權重探索（次要分析）",
        ),
    )
    line_y = 4.62
    ax.plot([0.6, 11.4], [line_y, line_y], color=PALETTE["line"], linewidth=1.6, zorder=1)
    ax.add_patch(
        FancyArrowPatch(
            (10.9, line_y),
            (11.55, line_y),
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.6,
            color=PALETTE["ink_muted"],
            zorder=2,
        )
    )
    for index, (center, date, title, body) in enumerate(acts):
        is_pivot = index == 1
        marker_color = PALETTE["accent"] if is_pivot else PALETTE["primary"]
        ax.scatter(center, line_y, s=90, color=marker_color, zorder=3)
        ax.text(
            center,
            5.55,
            date,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["tick_medium_pt"],
            fontweight="bold",
            color=marker_color,
        )
        ax.text(
            center,
            5.08,
            title,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["panel_title_pt"],
            fontweight="bold",
            color=PALETTE["ink"],
        )
        ax.text(
            center,
            3.25,
            body,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["body_strong_pt"],
            color=PALETTE["ink_muted"],
            linespacing=1.75,
        )
    ax.text(
        4.05,
        line_y - 0.34,
        "轉向前",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    ax.text(
        7.95,
        line_y - 0.34,
        "轉向後",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    ax.text(
        6.0,
        0.95,
        "判定規則事先寫好；結果不如預期也照實報告。",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["body_large_pt"],
        color=PALETTE["ink"],
    )
    ax.text(
        6.0,
        0.35,
        "示意圖，非參與者資料",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    _save(fig, path, left=0.02, right=0.98, top=0.88, bottom=0.06)


def _render_trust_boundary(path: Path) -> None:
    fig, ax = _diagram_axes()
    _fig_title(fig, "可信邊界：從點估計到可行動的報告")
    columns = (
        (
            2.0,
            "點估計",
            "需要單位、參考值、校準狀態與品質旗標",
            "步頻（步／分鐘）\n相機視角與缺失覆蓋\n不把低信心當乾淨結果",
        ),
        (
            6.0,
            "區間",
            "需要參與者層級校準與不確定性",
            "80% 與 90% 區間\n命中率與平均寬度一起看\n太寬就明說限制",
        ),
        (
            10.0,
            "可行動的報告",
            "條件式陳述、限制與下一步",
            "說清楚適用場域\n附品質旗標與不確定性\n超出驗證範圍交給人判斷",
        ),
    )
    for center, heading, key, details in columns:
        ax.text(
            center,
            5.05,
            heading,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["panel_title_medium_pt"],
            fontweight="bold",
            color=PALETTE["primary"],
        )
        ax.text(
            center,
            4.48,
            key,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["body_medium_pt"],
            fontweight="bold",
            color=PALETTE["ink"],
        )
        ax.text(
            center,
            3.55,
            details,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["body_pt"],
            color=PALETTE["ink_muted"],
            linespacing=1.65,
        )
    for start, end in ((3.72, 4.28), (7.72, 8.28)):
        ax.add_patch(
            FancyArrowPatch(
                (start, 4.6),
                (end, 4.6),
                arrowstyle="-|>",
                mutation_scale=16,
                linewidth=1.8,
                color=PALETTE["primary_mid"],
            )
        )
    ax.add_patch(
        FancyArrowPatch(
            (6.0, 2.95),
            (6.0, 2.52),
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.8,
            color=PALETTE["accent"],
        )
    )
    ax.text(
        6.18,
        2.73,
        "資料不足時",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["annotation_pt"],
        color=PALETTE["accent"],
        fontweight="bold",
    )
    _round_box(
        ax,
        0.5,
        1.0,
        11.0,
        1.42,
        face=PALETTE["accent_soft"],
        edge=PALETTE["accent"],
        linewidth=1.5,
    )
    ax.text(
        6.0,
        2.0,
        "停止報告（寧可不報）",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["panel_title_medium_pt"],
        fontweight="bold",
        color=PALETTE["accent"],
    )
    ax.text(
        6.0,
        1.38,
        "缺檔、無法校準、超出驗證場域、主張超過證據",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["body_strong_pt"],
        color=PALETTE["ink"],
    )
    ax.text(
        6.0,
        0.45,
        "示意圖，非參與者資料",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    _save(fig, path, left=0.02, right=0.98, top=0.88, bottom=0.06)


def _render_calibration_loo_diagram(path: Path, n_participants: int) -> None:
    if n_participants < 2:
        raise StageError("visuals", "leave-one-participant calibration needs at least two")
    fig, ax = _diagram_axes(height=6.9)
    _fig_title(fig, "四個研究問題與留一參與者校準（示意）")
    questions = (
        ("問題一", "哪個模型\n比較準？"),
        ("問題二", "信心分數能不能\n預測誤差？"),
        ("問題三", "換條件、換相機\n還成立嗎？"),
        ("問題四", "不確定性怎麼變成\n可檢查的區間？"),
    )
    chip_y = 5.24
    chip_height = 1.08
    gap = 0.15
    chip_width = (11.2 - gap * 3) / 4.0
    for index, (label, question) in enumerate(questions):
        x = 0.4 + index * (chip_width + gap)
        is_focus = index == 3
        _round_box(
            ax,
            x,
            chip_y,
            chip_width,
            chip_height,
            face=PALETTE["primary_soft"] if is_focus else PALETTE["surface"],
            edge=PALETTE["primary"] if is_focus else PALETTE["line"],
            linewidth=1.8 if is_focus else 1.0,
        )
        ax.text(
            x + chip_width / 2,
            chip_y + chip_height / 2,
            f"{label}\n{question}",
            ha="center",
            va="center",
            fontsize=CHART_TYPE["annotation_pt"],
            fontweight="bold" if is_focus else "normal",
            color=PALETTE["ink"],
            linespacing=1.3,
        )
    box_y = 4.03
    box_height = 0.78
    box_gap = 0.08
    box_width = (11.2 - box_gap * (n_participants - 1)) / n_participants
    held_out = min(3, n_participants - 1)
    for index in range(n_participants):
        x = 0.4 + index * (box_width + box_gap)
        is_held_out = index == held_out
        _round_box(
            ax,
            x,
            box_y,
            box_width,
            box_height,
            face=PALETTE["surface"] if is_held_out else PALETTE["surface_alt"],
            edge=PALETTE["accent"] if is_held_out else PALETTE["line"],
            linewidth=2.0 if is_held_out else 1.0,
            hatch="///" if is_held_out else None,
        )
        ax.text(
            x + box_width / 2,
            box_y + box_height / 2,
            f"參與者\n{index + 1:02d}",
            ha="center",
            va="center",
            fontsize=CHART_TYPE["annotation_tiny_pt"],
            fontweight="bold" if is_held_out else "normal",
            color=PALETTE["ink"],
            linespacing=1.25,
        )
    held_x = 0.4 + held_out * (box_width + box_gap) + box_width / 2
    ax.text(
        held_x,
        box_y + box_height + 0.24,
        "留出者",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["annotation_pt"],
        fontweight="bold",
        color=PALETTE["accent"],
    )
    ax.text(
        2.15,
        3.45,
        f"{n_participants} 位參與者輪流留出；其餘 {n_participants - 1} 位提供留一殘差。",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["body_medium_pt"],
        color=PALETTE["ink_muted"],
    )
    flow_y = 1.32
    flow_height = 1.55
    boxes = (
        (0.4, 2.8, f"其餘 {n_participants - 1} 位參與者", "提供留一殘差\n（每次少一位）"),
        (3.75, 2.8, "決定區間寬度", "依 80% 目標\n取殘差分位數"),
        (
            7.1,
            4.5,
            "套用到留出者",
            "檢查參考步頻是否落在區間內\n覆蓋＝命中，未覆蓋＝未命中",
        ),
    )
    for x, width, title, body in boxes:
        _round_box(
            ax,
            x,
            flow_y,
            width,
            flow_height,
            face=PALETTE["surface"],
            edge=PALETTE["primary_mid"],
            linewidth=1.5,
        )
        ax.text(
            x + width / 2,
            flow_y + flow_height - 0.45,
            title,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["body_strong_pt"],
            fontweight="bold",
            color=PALETTE["primary"],
        )
        ax.text(
            x + width / 2,
            flow_y + 0.52,
            body,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["annotation_medium_pt"],
            color=PALETTE["ink"],
            linespacing=1.45,
        )
    for start, end in ((3.24, 3.7), (6.59, 7.05)):
        ax.add_patch(
            FancyArrowPatch(
                (start, flow_y + flow_height / 2),
                (end, flow_y + flow_height / 2),
                arrowstyle="-|>",
                mutation_scale=15,
                linewidth=1.6,
                color=PALETTE["primary_mid"],
            )
        )
    ax.add_patch(
        FancyArrowPatch(
            (1.8, 3.95),
            (1.8, flow_y + flow_height + 0.12),
            arrowstyle="-|>",
            mutation_scale=14,
            linewidth=1.4,
            color=PALETTE["primary_mid"],
        )
    )
    ax.text(
        6.0,
        0.5,
        "示意圖，非參與者資料；區間寬度只由留出者以外的殘差決定。",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["annotation_medium_pt"],
        color=PALETTE["ink_muted"],
    )
    _save(fig, path, left=0.02, right=0.98, top=0.88, bottom=0.06)


def _render_calibration_intervals_80(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    target = report.calibration.primary.target(0.8)
    rows = sorted(target.intervals, key=lambda item: item.estimated_cadence_steps_min)
    if not rows:
        raise StageError("visuals", "calibration interval chart needs intervals")
    fig, ax = _new_fig(type_map=ct)
    for index, item in enumerate(rows):
        color = OUTCOME_COLORS["hit"] if item.covered else OUTCOME_COLORS["miss"]
        ax.plot(
            [item.low_steps_min, item.high_steps_min],
            [index, index],
            color=color,
            linewidth=4.4,
            solid_capstyle="round",
            zorder=1,
        )
        ax.plot(
            [item.reference_cadence_steps_min, item.reference_cadence_steps_min],
            [index - 0.26, index + 0.26],
            color=PALETTE["ink"],
            linewidth=1.8,
            zorder=2,
        )
        ax.scatter(
            item.estimated_cadence_steps_min,
            index,
            marker="o" if item.covered else "s",
            s=72,
            facecolors=PALETTE["surface"],
            edgecolors=color,
            linewidths=2.0,
            zorder=3,
        )
        outcome = "命中" if item.covered else "未命中"
        ax.text(
            121.5,
            index,
            f"{outcome}（寬度 {item.width_steps_min:.2f}）",
            va="center",
            ha="left",
            fontsize=ct["annotation_pt"],
            fontweight="bold",
            color=color,
        )
    ax.text(
        121.5,
        len(rows) - 0.2,
        "結果（區間寬度）",
        va="bottom",
        ha="left",
        fontsize=ct["annotation_pt"],
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.set_yticks(
        np.arange(len(rows), dtype=float),
        [_participant_label(item.participant_id) for item in rows],
    )
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(74.0, 142.0)
    ax.set_ylim(-0.65, len(rows) - 0.05)
    ax.set_xticks([80, 90, 100, 110, 120])
    ax.set_xlabel("步頻（步／分鐘）")
    handles = [
        Line2D([0], [0], color=OUTCOME_COLORS["hit"], linewidth=4.0, label="命中"),
        Line2D([0], [0], color=OUTCOME_COLORS["miss"], linewidth=4.0, label="未命中"),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=PALETTE["surface"],
            markeredgecolor=PALETTE["ink_muted"],
            markersize=9,
            label="點估計",
        ),
        Line2D(
            [0],
            [0],
            marker="|",
            linestyle="none",
            color=PALETTE["ink"],
            markersize=12,
            markeredgewidth=2.0,
            label="參考步頻",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.0, 1.012),
        ncol=4,
        frameon=False,
        fontsize=ct["legend_small_pt"],
        handletextpad=0.4,
        columnspacing=1.4,
        borderaxespad=0.0,
    )
    title = (
        f"80% 校準：{target.hits}/{target.n_participants} 命中、"
        f"平均寬度 {target.mean_width_steps_min:.2f} 步／分鐘"
    )
    _fig_title(fig, title, type_map=ct)
    _save(fig, path, type_map=ct, left=0.145, right=0.985, top=0.815, bottom=0.20)


def _render_calibration_per_participant(report: ReportData, path: Path) -> None:
    target = report.calibration.primary.target(0.8)
    rows = sorted(target.intervals, key=lambda item: item.abs_error_steps_min)
    if not rows:
        raise StageError("visuals", "per-participant calibration chart needs intervals")
    fig, axes = _new_grid(1, 2, sharey=True)
    fig.subplots_adjust(wspace=0.35)
    left_ax, right_ax = axes
    y = np.arange(len(rows), dtype=float)
    colors = [OUTCOME_COLORS["hit"] if item.covered else OUTCOME_COLORS["miss"] for item in rows]
    left_ax.barh(
        y, [item.abs_error_steps_min for item in rows], height=0.55, color=colors, alpha=0.9
    )
    right_ax.barh(
        y,
        [item.width_steps_min for item in rows],
        height=0.55,
        color=colors,
        alpha=0.65,
    )
    for index, item in enumerate(rows):
        left_ax.text(
            item.abs_error_steps_min + 0.07,
            index,
            f"{item.abs_error_steps_min:.2f}",
            va="center",
            ha="left",
            fontsize=CHART_TYPE["annotation_pt"],
            color=PALETTE["ink"],
        )
        right_ax.text(
            item.width_steps_min + 0.10,
            index,
            f"{item.width_steps_min:.2f}",
            va="center",
            ha="left",
            fontsize=CHART_TYPE["annotation_pt"],
            color=PALETTE["ink"],
        )
    left_ax.set_yticks(
        y,
        [
            f"{_participant_label(item.participant_id)}（{'命中' if item.covered else '未命中'}）"
            for item in rows
        ],
    )
    left_ax.tick_params(axis="y", length=0, labelsize=CHART_TYPE["tick_soft_pt"])
    left_ax.grid(axis="y", visible=False)
    right_ax.grid(axis="y", visible=False)
    left_ax.set_xlim(0.0, 3.7)
    right_ax.set_xlim(0.0, 7.2)
    left_ax.set_xlabel("絕對誤差（步／分鐘）")
    right_ax.set_xlabel("區間寬度（步／分鐘）")
    left_ax.set_title(
        "絕對誤差（依誤差排序）", loc="left", pad=12, fontsize=CHART_TYPE["panel_title_pt"]
    )
    right_ax.set_title(
        "區間寬度（依誤差排序）", loc="left", pad=12, fontsize=CHART_TYPE["panel_title_pt"]
    )
    _fig_title(
        fig,
        f"80% 逐位參與者誤差與區間寬度（命中 {target.hits}／{target.n_participants}）",
    )
    _save(fig, path, left=0.225, right=0.985, top=0.845, bottom=0.145)


def _render_calibration_tradeoff(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    primary = report.calibration.primary
    target_80 = primary.target(0.8)
    target_90 = primary.target(0.9)
    fig, ax = _new_fig(type_map=ct)
    limit_80 = target_80.decision.max_mean_width_steps_min
    limit_90 = target_90.decision.max_mean_width_steps_min
    for level in (0.8, 0.9):
        ax.axvline(level, color=PALETTE["line_soft"], linestyle=":", linewidth=1.3, zorder=0)
        ax.text(
            level,
            9.24,
            f"{int(level * 100)}% 目標",
            ha="center",
            va="top",
            fontsize=ct["annotation_small_pt"],
            color=PALETTE["ink_muted"],
            zorder=4,
        )
    limit_rows = (
        (limit_80, target_80, "80% 寬度上限"),
        (limit_90, target_90, "90% 寬度上限"),
    )
    limit_colors = {0.8: PALETTE["primary"], 0.9: PALETTE["ink_muted"]}
    for limit, target, label in limit_rows:
        color = limit_colors[target.coverage_target]
        ax.axhline(limit, color=color, linestyle="--", linewidth=1.4, zorder=1)
        ax.text(
            0.405,
            limit + 0.08,
            f"{label} {limit:.2f}",
            color=color,
            va="bottom",
            ha="left",
            fontsize=ct["annotation_small_pt"],
            fontweight="bold",
            bbox={
                "facecolor": PALETTE["surface"],
                "edgecolor": "none",
                "alpha": 0.88,
                "pad": 0.6,
            },
            zorder=6,
        )
    placements = (
        (target_80, PALETTE["primary"], "o", (0.56, 6.85)),
        (target_90, PALETTE["ink"], "s", (0.985, 7.35)),
    )
    for target, color, marker, text_xy in placements:
        xerr = [
            [target.coverage - target.coverage_ci_low],
            [target.coverage_ci_high - target.coverage],
        ]
        yerr = [
            [target.mean_width_steps_min - target.width_ci_low],
            [target.width_ci_high - target.mean_width_steps_min],
        ]
        ax.errorbar(
            target.coverage,
            target.mean_width_steps_min,
            xerr=xerr,
            yerr=yerr,
            fmt=marker,
            color=color,
            markersize=9,
            ecolor=color,
            elinewidth=1.8,
            capsize=5,
            zorder=3,
        )
        percent = int(round(target.coverage_target * 100))
        ax.annotate(
            f"{percent}%：{target.hits}/{target.n_participants} 命中\n"
            f"{target.mean_width_steps_min:.2f} 步／分鐘",
            xy=(target.coverage, target.mean_width_steps_min),
            xytext=text_xy,
            ha="right" if target is target_90 else "center",
            va="bottom",
            fontsize=ct["annotation_small_pt"],
            color=color,
            fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": color, "linewidth": 1.0},
            bbox={
                "facecolor": PALETTE["surface"],
                "edgecolor": "none",
                "alpha": 0.82,
                "pad": 1.0,
            },
            zorder=5,
        )
    label_80 = CALIBRATION_STATUS_LABELS.get(target_80.decision.status, target_80.decision.status)
    label_90 = CALIBRATION_STATUS_LABELS.get(target_90.decision.status, target_90.decision.status)
    ax.text(
        0.02,
        0.045,
        f"80% 判定：{label_80}\n"
        f"平均寬度 {target_80.mean_width_steps_min:.2f} "
        f"{'高於' if target_80.mean_width_steps_min > limit_80 else '未高於'}上限 "
        f"{limit_80:.2f}\n覆蓋率 {target_80.coverage * 100:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=ct["annotation_small_pt"],
        fontweight="bold",
        color=PALETTE["ink"],
        linespacing=1.35,
    )
    ax.text(
        0.54,
        0.045,
        f"90% 判定：{label_90}\n"
        f"平均寬度 {target_90.mean_width_steps_min:.2f} "
        f"{'高於' if target_90.mean_width_steps_min > limit_90 else '低於'}上限 "
        f"{limit_90:.2f}\n覆蓋率 {target_90.coverage * 100:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=ct["annotation_small_pt"],
        fontweight="bold",
        color=PALETTE["ink"],
        linespacing=1.35,
    )
    ax.set_xlim(0.4, 1.05)
    ax.set_ylim(0.0, 9.4)
    ax.set_xticks(
        [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        ["40%", "50%", "60%", "70%", "80%", "90%", "100%"],
    )
    ax.set_yticks([0, 2, 4, 6, 8])
    ax.set_xlabel("實際覆蓋率（誤差線為 95% 信賴區間）")
    ax.set_ylabel("平均區間寬度（步／分鐘）")
    ax.set_title("80% 與 90% 的覆蓋率與區間寬度取捨", loc="left", pad=14)
    _save(fig, path, type_map=ct, left=0.14, right=0.965, top=0.865, bottom=0.21)


def _render_weight_simplex_grid(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    weights = report.weights
    surface = weights.surface
    if not surface:
        raise StageError("visuals", "weight simplex grid needs surface points")
    height = math.sqrt(3.0) / 2.0

    def ternary(alphapose: float, detectron: float, openpose: float) -> tuple[float, float]:
        return detectron + 0.5 * openpose, height * openpose

    points = [ternary(item.alphapose, item.detectron, item.openpose) for item in surface]
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    errors = [item.mean_abs_error_steps_min for item in surface]
    fig, ax = _new_fig(type_map=ct)
    fig.subplots_adjust(left=0.05, right=0.80, top=0.745, bottom=0.07)
    ax.plot(
        [0.0, 1.0, 0.5, 0.0],
        [0.0, 0.0, height, 0.0],
        color=PALETTE["line"],
        linewidth=1.6,
        zorder=1,
    )
    scatter = ax.scatter(
        xs,
        ys,
        c=errors,
        cmap="gait_blue",
        s=34,
        edgecolors=PALETTE["surface"],
        linewidths=0.3,
        zorder=2,
    )
    colorbar = fig.colorbar(scatter, ax=ax, fraction=0.045, pad=0.02)
    colorbar.set_label("平均絕對誤差（步／分鐘）", fontsize=ct["annotation_medium_pt"])
    colorbar.ax.tick_params(labelsize=ct["tick_small_pt"])
    colorbar.outline.set_edgecolor(PALETTE["line"])
    selected = weights.full_sample_weights
    selected_xy = ternary(selected.alphapose, selected.detectron, selected.openpose)
    selected_error = min(
        surface,
        key=lambda item: (
            abs(item.alphapose - selected.alphapose)
            + abs(item.detectron - selected.detectron)
            + abs(item.openpose - selected.openpose)
        ),
    ).mean_abs_error_steps_min
    best = min(surface, key=lambda item: item.mean_abs_error_steps_min)
    same_as_best = (
        math.isclose(best.alphapose, selected.alphapose, abs_tol=1e-9)
        and math.isclose(best.detectron, selected.detectron, abs_tol=1e-9)
        and math.isclose(best.openpose, selected.openpose, abs_tol=1e-9)
    )
    ax.scatter(
        [selected_xy[0]],
        [selected_xy[1]],
        marker="*",
        s=280,
        color=PALETTE["accent"],
        edgecolors=PALETTE["surface"],
        linewidths=1.2,
        zorder=4,
    )
    selection_label = (
        f"紅色星號：全樣本選中 AlphaPose {selected.alphapose:.1f}、Detectron "
        f"{selected.detectron:.1f}、OpenPose {selected.openpose:.1f}\n"
        f"表面誤差 {selected_error:.2f} 步／分鐘"
    )
    if same_as_best:
        selection_label += "（亦為表面最低點）"
    else:
        best_xy = ternary(best.alphapose, best.detectron, best.openpose)
        ax.scatter(
            [best_xy[0]],
            [best_xy[1]],
            marker="o",
            s=240,
            facecolors="none",
            edgecolors=PALETTE["ink"],
            linewidths=1.6,
            zorder=4,
        )
        selection_label += f"；表面最低點 {best.mean_abs_error_steps_min:.2f} 步／分鐘"
    fig.text(
        0.04,
        0.895,
        selection_label,
        ha="left",
        va="top",
        fontsize=ct["annotation_medium_pt"],
        color=PALETTE["ink"],
        linespacing=1.3,
    )
    ax.text(
        0.0,
        -0.055,
        "AlphaPose 1.0",
        ha="center",
        va="top",
        fontsize=ct["annotation_medium_pt"],
        color=PALETTE["ink"],
    )
    ax.text(
        1.0,
        -0.055,
        "Detectron 1.0",
        ha="center",
        va="top",
        fontsize=ct["annotation_medium_pt"],
        color=PALETTE["ink"],
    )
    ax.text(
        0.5,
        height + 0.03,
        "OpenPose 1.0",
        ha="center",
        va="bottom",
        fontsize=ct["annotation_medium_pt"],
        color=PALETTE["ink"],
    )
    ax.set_xlim(-0.28, 1.28)
    ax.set_ylim(-0.16, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    _fig_title(fig, f"三模型權重搜尋：{len(surface)} 點格子搜尋誤差表面", type_map=ct)
    _save(fig, path, type_map=ct, adjust=False)


def _render_weight_oof_comparison(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    oof = sorted(report.weights.oof, key=lambda item: item.detectron_abs_error_steps_min)
    if not oof:
        raise StageError("visuals", "weight OOF comparison needs per-participant rows")
    fig, ax = _new_fig(type_map=ct)
    y = np.arange(len(oof), dtype=float)
    for index, item in enumerate(oof):
        values = (
            item.detectron_abs_error_steps_min,
            item.grid_abs_error_steps_min,
            item.genetic_abs_error_steps_min,
        )
        ax.plot(
            [min(values), max(values)],
            [index, index],
            color=PALETTE["line_soft"],
            linewidth=2.2,
            zorder=1,
        )
    ax.scatter(
        [item.detectron_abs_error_steps_min for item in oof],
        y + 0.13,
        marker=model_marker("Detectron"),
        color=model_color("Detectron"),
        s=62,
        zorder=3,
    )
    ax.scatter(
        [item.grid_abs_error_steps_min for item in oof],
        y,
        marker="o",
        color=PALETTE["primary"],
        s=66,
        zorder=3,
    )
    ax.scatter(
        [item.genetic_abs_error_steps_min for item in oof],
        y - 0.13,
        marker="^",
        color=PALETTE["ink_muted"],
        s=68,
        zorder=3,
    )
    for index, item in enumerate(oof):
        ax.text(
            3.72,
            index,
            f"{item.detectron_abs_error_steps_min:.2f} ／ "
            f"{item.grid_abs_error_steps_min:.2f} ／ "
            f"{item.genetic_abs_error_steps_min:.2f}",
            va="center",
            ha="left",
            fontsize=ct["annotation_soft_pt"],
            color=PALETTE["ink_muted"],
        )
    ax.text(
        3.72,
        len(oof) - 0.08,
        "Detectron／格子／基因",
        va="bottom",
        ha="left",
        fontsize=ct["annotation_soft_pt"],
        fontweight="bold",
        color=PALETTE["ink"],
    )
    detectron_mean = sum(item.detectron_abs_error_steps_min for item in oof) / len(oof)
    grid_mean = sum(item.grid_abs_error_steps_min for item in oof) / len(oof)
    genetic_mean = sum(item.genetic_abs_error_steps_min for item in oof) / len(oof)
    ax.set_yticks(y, [_participant_label(item.participant_id) for item in oof])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.0, 6.6)
    ax.set_ylim(-0.65, len(oof) + 0.35)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xlabel("樣本外絕對誤差（步／分鐘）")
    _fig_title(fig, "逐位參與者樣本外誤差：三種方法比較", type_map=ct)
    fig.text(
        0.04,
        0.895,
        f"平均：Detectron {detectron_mean:.2f}、格子搜尋 {grid_mean:.2f}、"
        f"基因演算法 {genetic_mean:.2f} 步／分鐘",
        ha="left",
        va="top",
        fontsize=ct["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    handles = [
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="none",
            markerfacecolor=model_color("Detectron"),
            markeredgecolor=model_color("Detectron"),
            markersize=9,
            label="Detectron",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=PALETTE["primary"],
            markeredgecolor=PALETTE["primary"],
            markersize=9,
            label="格子搜尋",
        ),
        Line2D(
            [0],
            [0],
            marker="^",
            linestyle="none",
            markerfacecolor=PALETTE["ink_muted"],
            markeredgecolor=PALETTE["ink_muted"],
            markersize=9,
            label="基因演算法",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="upper left",
        frameon=True,
        facecolor=PALETTE["surface"],
        edgecolor=PALETTE["line_soft"],
        framealpha=0.92,
        fontsize=ct["legend_small_pt"],
        handletextpad=0.3,
        borderaxespad=0.2,
        labelspacing=0.25,
    )
    _save(fig, path, type_map=ct, left=0.145, right=0.985, top=0.825, bottom=0.20)


def _render_cover_camera_view(path: Path) -> None:
    ct = PAIR_CHART_TYPE
    fig, ax = _diagram_axes(height=6.2, type_map=ct)
    _fig_title(fig, "相機視角示意：側面與正面看到不同的步態參數", type_map=ct)
    ax.plot([6.0, 6.0], [0.65, 5.25], color=PALETTE["line_soft"], linewidth=1.0)
    ax.text(
        0.55,
        5.74,
        "側面（矢狀面）",
        ha="left",
        va="center",
        fontsize=ct["panel_title_pt"],
        fontweight="bold",
        color=PALETTE["primary"],
    )
    ax.text(
        6.35,
        5.74,
        "正面（冠狀面）",
        ha="left",
        va="center",
        fontsize=ct["panel_title_pt"],
        fontweight="bold",
        color=PALETTE["primary"],
    )
    # 左面板：側面（矢狀面）視角。
    ax.plot([0.55, 5.55], [1.15, 1.15], color=PALETTE["ink_muted"], linewidth=1.6)
    ax.add_patch(
        Rectangle(
            (0.8, 2.85),
            0.95,
            0.62,
            facecolor=PALETTE["surface_alt"],
            edgecolor=PALETTE["ink"],
            linewidth=1.5,
            zorder=2,
        )
    )
    ax.add_patch(
        Ellipse((1.82, 3.16), 0.22, 0.42, facecolor=PALETTE["ink"], edgecolor=PALETTE["ink"])
    )
    ax.text(
        1.27,
        3.66,
        "相機",
        ha="center",
        va="bottom",
        fontsize=ct["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    for target_x in (2.0, 5.1):
        ax.plot(
            [1.92, target_x],
            [3.25, 1.2],
            color=PALETTE["line"],
            linestyle="--",
            linewidth=1.0,
            zorder=0,
        )
    footprint_x = (2.4, 3.6, 4.8)
    sides = ("left", "right", "left")
    side_labels = ("左", "右", "左")
    for x_pos, side, text in zip(footprint_x, sides, side_labels, strict=True):
        ax.add_patch(
            Ellipse(
                (x_pos, 1.32),
                0.72,
                0.24,
                facecolor=SIDE_COLORS[side],
                edgecolor=PALETTE["surface"],
                linewidth=1.2,
            )
        )
        ax.text(
            x_pos,
            1.55,
            text,
            ha="center",
            va="bottom",
            fontsize=ct["annotation_small_pt"],
            color=PALETTE["ink"],
        )
    ax.add_patch(
        FancyArrowPatch(
            (2.4, 1.98),
            (3.6, 1.98),
            arrowstyle="<->",
            mutation_scale=12,
            linewidth=1.4,
            color=PALETTE["ink"],
        )
    )
    ax.text(
        3.0,
        2.10,
        "步長",
        ha="center",
        va="bottom",
        fontsize=ct["annotation_pt"],
        color=PALETTE["ink"],
    )
    ax.add_patch(
        FancyArrowPatch(
            (2.4, 0.84),
            (4.8, 0.84),
            arrowstyle="<->",
            mutation_scale=12,
            linewidth=1.4,
            color=PALETTE["ink_muted"],
        )
    )
    ax.text(
        3.6,
        0.66,
        "步幅（同側連續著地）",
        ha="center",
        va="top",
        fontsize=ct["annotation_soft_pt"],
        color=PALETTE["ink_muted"],
    )
    ax.add_patch(
        FancyArrowPatch(
            (2.8, 4.5),
            (4.9, 4.5),
            arrowstyle="-|>",
            mutation_scale=16,
            linewidth=1.8,
            color=PALETTE["ink_muted"],
        )
    )
    ax.text(
        3.85,
        4.66,
        "行走方向",
        ha="center",
        va="bottom",
        fontsize=ct["annotation_medium_pt"],
        color=PALETTE["ink"],
    )
    # 右面板：正面（冠狀面）視角。
    ax.plot([6.45, 11.45], [1.5, 1.5], color=PALETTE["ink_muted"], linewidth=1.6)
    ax.add_patch(
        Rectangle(
            (8.55, 4.55),
            0.9,
            0.55,
            facecolor=PALETTE["surface_alt"],
            edgecolor=PALETTE["ink"],
            linewidth=1.5,
            zorder=2,
        )
    )
    ax.add_patch(
        Ellipse((9.0, 4.5), 0.42, 0.18, facecolor=PALETTE["ink"], edgecolor=PALETTE["ink"])
    )
    ax.text(
        9.0,
        5.18,
        "相機",
        ha="center",
        va="bottom",
        fontsize=ct["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    for start_x, end_x in ((8.62, 7.55), (9.38, 10.45)):
        ax.plot(
            [start_x, end_x],
            [4.5, 1.6],
            color=PALETTE["line"],
            linestyle="--",
            linewidth=1.0,
            zorder=0,
        )
    ax.plot(
        [9.0, 9.0],
        [1.5, 4.25],
        color=PALETTE["line"],
        linestyle="--",
        linewidth=1.2,
        zorder=0,
    )
    ax.text(
        9.08,
        1.16,
        "中心線",
        ha="left",
        va="bottom",
        fontsize=ct["annotation_small_pt"],
        color=PALETTE["ink_muted"],
    )
    for x_pos, side, text in ((8.45, "left", "左"), (9.55, "right", "右")):
        ax.add_patch(
            Ellipse(
                (x_pos, 2.25),
                0.52,
                0.95,
                facecolor=SIDE_COLORS[side],
                edgecolor=PALETTE["surface"],
                linewidth=1.4,
            )
        )
        ax.text(
            x_pos,
            2.25,
            text,
            ha="center",
            va="center",
            fontsize=ct["body_medium_pt"],
            fontweight="bold",
            color=PALETTE["surface"],
        )
    ax.add_patch(
        FancyArrowPatch(
            (8.45, 2.95),
            (9.55, 2.95),
            arrowstyle="<->",
            mutation_scale=12,
            linewidth=1.4,
            color=PALETTE["ink"],
        )
    )
    ax.text(
        9.0,
        3.08,
        "步寬",
        ha="center",
        va="bottom",
        fontsize=ct["annotation_pt"],
        color=PALETTE["ink"],
    )
    ax.add_patch(
        FancyArrowPatch(
            (8.5, 3.72),
            (9.5, 3.72),
            arrowstyle="<->",
            mutation_scale=12,
            linewidth=1.4,
            color=PALETTE["ink_muted"],
        )
    )
    ax.text(
        9.0,
        3.86,
        "左右搖擺",
        ha="center",
        va="bottom",
        fontsize=ct["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    ax.text(
        6.95,
        0.95,
        "正面量步寬與左右搖擺",
        ha="left",
        va="center",
        fontsize=ct["annotation_medium_pt"],
        color=PALETTE["ink_muted"],
    )
    ax.text(
        6.0,
        0.1,
        "抽象示意，無人物；側面與正面的參數不可混用。",
        ha="center",
        va="center",
        fontsize=ct["annotation_medium_pt"],
        color=PALETTE["ink_muted"],
    )
    _save(fig, path, left=0.02, right=0.98, top=0.88, bottom=0.06)


def _render_methods_evolution(report: ReportData, path: Path) -> None:
    fig, ax = _diagram_axes(height=6.6)
    _fig_title(fig, "方法演進：四層設計與九階段可重現管線")
    dataset = report.dataset
    stress = report.stress
    window = report.window
    transport = report.transport
    label_x = 0.4
    content_x = 2.25
    content_right = 11.65
    content_w = content_right - content_x
    for rule_y in (5.24, 4.04, 2.72):
        ax.plot(
            [0.35, content_right],
            [rule_y, rule_y],
            color=PALETTE["line_soft"],
            linewidth=1.0,
        )

    layer_labels = (
        (5.8, "第一層\n資料與分析單位"),
        (4.72, "第二層\n可重現管線"),
        (3.3, "第三層\n不確定性"),
        (1.9, "第四層\n邊界檢查"),
    )
    for y, label in layer_labels:
        ax.text(
            label_x,
            y,
            label,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["body_strong_pt"],
            fontweight="bold",
            color=PALETTE["ink"],
            linespacing=1.45,
        )

    _round_box(
        ax,
        content_x,
        5.48,
        content_w,
        0.64,
        face=PALETTE["surface"],
        edge=PALETTE["line"],
        linewidth=1.0,
    )
    ax.text(
        content_x + 0.2,
        5.8,
        f"TOAGA：{dataset.n_participants} 位參與者、"
        f"{dataset.n_complete_case_clips} 個完整案例片段；"
        "每位參與者只落在單一分割，測試集於建模前凍結。",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["body_pt"],
        color=PALETTE["ink"],
    )

    stages = ("讀取", "解碼", "姿勢", "追蹤", "校準", "切段", "測量", "品質", "報告")
    stage_gap = 0.24
    stage_w = (content_w - stage_gap * (len(stages) - 1)) / len(stages)
    for index, stage in enumerate(stages):
        x = content_x + index * (stage_w + stage_gap)
        _round_box(
            ax,
            x,
            4.48,
            stage_w,
            0.5,
            face=PALETTE["primary_soft"] if index in (0, len(stages) - 1) else PALETTE["surface"],
            edge=PALETTE["line"],
            linewidth=1.0,
        )
        ax.text(
            x + stage_w / 2,
            4.73,
            stage,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["body_strong_pt"],
            fontweight="bold",
            color=PALETTE["ink"],
        )
        if index < len(stages) - 1:
            ax.text(
                x + stage_w + stage_gap / 2,
                4.73,
                "→",
                ha="center",
                va="center",
                fontsize=CHART_TYPE["annotation_pt"],
                color=PALETTE["primary_mid"],
            )
    ax.text(
        content_x,
        4.18,
        "每階段有型別邊界與中繼資料清單；失敗回報具名錯誤，不默默補值、不默默跳格。",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["annotation_medium_pt"],
        color=PALETTE["ink_muted"],
    )

    uncertainty = ("可靠度模型", "參與者重抽樣", "信賴區間", "共形預測")
    chip_gap = 0.16
    chip_w = (content_w - chip_gap * (len(uncertainty) - 1)) / len(uncertainty)
    for index, item in enumerate(uncertainty):
        x = content_x + index * (chip_w + chip_gap)
        _round_box(
            ax,
            x,
            3.0,
            chip_w,
            0.62,
            face=PALETTE["surface"],
            edge=PALETTE["line"],
            linewidth=1.0,
        )
        ax.text(
            x + chip_w / 2,
            3.31,
            item,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["annotation_medium_pt"],
            fontweight="bold",
            color=PALETTE["ink"],
        )

    if window is None:
        window_detail = "面板停用"
    elif window.first_satisfying_duration_s is None:
        window_detail = f"{window.n_conditions} 條件\n無安全短視窗"
    else:
        window_detail = (
            f"{window.n_conditions} 條件\n最短達標 {window.first_satisfying_duration_s:.1f} 秒"
        )
    transport_label = display_label(
        TRANSPORT_STATUS_LABELS, transport.overall_status, kind="transport status"
    )
    boundary = (
        ("壓力測試", f"{stress.n_conditions} 條件\n{stress.n_ranking_changes} 個排名改變"),
        ("視窗長度", window_detail),
        ("跨相機外推", f"整體判定\n{transport_label}"),
        ("外部協定", "失敗即停止\n不補值、不跳格"),
    )
    for index, (heading, detail) in enumerate(boundary):
        x = content_x + index * (chip_w + chip_gap)
        _round_box(
            ax,
            x,
            1.45,
            chip_w,
            0.9,
            face=PALETTE["surface"],
            edge=PALETTE["line"],
            linewidth=1.0,
        )
        ax.text(
            x + chip_w / 2,
            2.13,
            heading,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["body_strong_pt"],
            fontweight="bold",
            color=PALETTE["primary"],
        )
        ax.text(
            x + chip_w / 2,
            1.76,
            detail,
            ha="center",
            va="center",
            fontsize=CHART_TYPE["body_soft_pt"],
            color=PALETTE["ink_muted"],
            linespacing=1.3,
        )
    ax.text(
        6.0,
        0.86,
        "示意圖（非參與者資料）；每一層結果都能回溯到程式提交、設定與輸入雜湊。",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["annotation_pt"],
        color=PALETTE["ink_muted"],
    )
    _save(fig, path, left=0.02, right=0.98, top=0.88, bottom=0.06)


def _render_positioning_comparison(path: Path) -> None:
    fig, ax = _diagram_axes()
    _fig_title(fig, "研究定位：既有基礎與本研究的不同")
    left_x = 0.45
    right_x = 6.25
    ax.text(
        left_x,
        5.85,
        "既有影像步態研究已建立",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["panel_title_pt"],
        fontweight="bold",
        color=PALETTE["ink_muted"],
    )
    ax.text(
        right_x,
        5.85,
        "本研究的不同",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["panel_title_pt"],
        fontweight="bold",
        color=PALETTE["primary"],
    )
    ax.plot([left_x, 5.75], [5.5, 5.5], color=PALETTE["line"], linewidth=1.2)
    ax.plot([right_x, 11.55], [5.5, 5.5], color=PALETTE["primary"], linewidth=1.2)

    existing = ("姿勢模型信心分數", "跨模型比較與共識", "不確定性量化")
    for index, item in enumerate(existing):
        y = 4.9 - index * 0.9
        ax.scatter(0.58, y, s=42, color=PALETTE["ink_muted"], zorder=3)
        ax.text(
            0.85,
            y,
            item,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["body_large_pt"],
            color=PALETTE["ink"],
        )
    ax.text(
        left_x,
        2.25,
        "這些概念已存在於影像步態研究；\n本研究不宣稱提出這些概念。",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["annotation_medium_pt"],
        color=PALETTE["ink_muted"],
        linespacing=1.45,
    )

    contributions = (
        "把信心分數、跨模型離散度、缺值率與步態週期性特徵\n組合成可預測步頻誤差的訊號",
        "以共形預測建立停止報告條件，\n把不確定性變成可檢查的區間",
        "把可靠度加權、選擇性輸出與區間承諾\n放進同一個評估框架",
        "負面結果與未執行項目照實保留，\n不宣稱融合或跨相機外推有效",
    )
    for index, item in enumerate(contributions):
        y = 4.95 - index * 1.12
        ax.scatter(right_x + 0.1, y - 0.1, s=42, color=PALETTE["primary"], zorder=3)
        ax.text(
            right_x + 0.38,
            y,
            item,
            ha="left",
            va="top",
            fontsize=CHART_TYPE["body_pt"],
            color=PALETTE["ink"],
            linespacing=1.45,
        )
    ax.text(
        6.0,
        0.72,
        "示意圖（非參與者資料）；定位以既有文獻與方法對照，不宣稱提出新概念。",
        ha="center",
        va="center",
        fontsize=CHART_TYPE["annotation_medium_pt"],
        color=PALETTE["ink_muted"],
    )
    _save(fig, path, left=0.02, right=0.98, top=0.88, bottom=0.06)


def _render_stress_window_summary(report: ReportData, path: Path) -> None:
    ct = PAIR_CHART_TYPE
    stress = report.stress
    window = report.window
    conditions = stress.conditions
    if not conditions:
        raise StageError("visuals", "stress window summary needs stress conditions")
    families = [
        (family, _STRESS_FAMILY_LABELS[family])
        for family in _STRESS_FAMILY_ORDER
        if any(item.family == family for item in conditions)
    ]
    extras = sorted({item.family for item in conditions} - set(_STRESS_FAMILY_LABELS))
    families.extend((family, family) for family in extras)
    fig, axes = _new_grid(1, 2, type_map=ct)
    fig.subplots_adjust(wspace=0.30)
    left, right = axes
    for row_index, (family, _label) in enumerate(families):
        rows = sorted(
            (item for item in conditions if item.family == family),
            key=lambda item: item.p2_mae_steps_min,
        )
        values = [item.p2_mae_steps_min for item in rows]
        left.hlines(
            row_index,
            min(values),
            max(values),
            color=PALETTE["line"],
            linewidth=2.2,
            zorder=1,
        )
        offsets = (
            np.linspace(-0.13, 0.13, len(rows))
            if len(rows) > 1
            else np.zeros(len(rows), dtype=float)
        )
        for offset, item in zip(offsets, rows, strict=True):
            changed = item.top_method_changed
            left.scatter(
                item.p2_mae_steps_min,
                row_index + float(offset),
                marker="D" if changed else "o",
                s=62 if changed else 44,
                color=(PALETTE["accent"] if changed else PALETTE["primary"]),
                edgecolors="none",
                zorder=3,
            )
    left.set_yticks(
        np.arange(len(families), dtype=float),
        [label for _family, label in families],
    )
    left.invert_yaxis()
    left.tick_params(axis="y", length=0)
    left.grid(axis="y", visible=False)
    left.set_xlim(0.4, 5.5)
    left.set_xticks([1, 2, 3, 4, 5])
    left.set_xlabel(
        "平均絕對誤差（步／分鐘）\n"
        f"範圍 {stress.p2_mae_min_steps_min:.2f}–"
        f"{stress.p2_mae_max_steps_min:.2f} 步／分鐘"
    )
    left.set_title(f"壓力測試：{stress.n_conditions} 個條件", loc="left", pad=10)
    left.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=PALETTE["primary"],
                markeredgecolor=PALETTE["primary"],
                markersize=8,
                label="第一名不變",
            ),
            Line2D(
                [0],
                [0],
                marker="D",
                linestyle="none",
                markerfacecolor=PALETTE["accent"],
                markeredgecolor=PALETTE["accent"],
                markersize=8,
                label="第一名改變",
            ),
        ],
        loc="center right",
        frameon=False,
        fontsize=ct["legend_small_pt"],
        handletextpad=0.3,
        borderaxespad=0.2,
    )

    if window is None:
        right.axis("off")
        right.set_title("視窗長度：面板停用", loc="left", pad=10)
        right.text(
            0.5,
            0.5,
            "視窗長度面板停用\n沒有安全視窗結論",
            transform=right.transAxes,
            ha="center",
            va="center",
            fontsize=ct["body_strong_pt"],
            color=PALETTE["ink_muted"],
            linespacing=1.5,
        )
    else:
        if window.first_satisfying_duration_s is None:
            right_title = "視窗長度：無安全短視窗"
        else:
            right_title = f"視窗長度：最短達標 {window.first_satisfying_duration_s:.1f} 秒"
        right.set_title(right_title, loc="left", pad=10)
        positions = (
            ("centered", "置中視窗", PALETTE["primary"], "o"),
            ("shifted", "位移視窗", PALETTE["ink_muted"], "s"),
        )
        centered = None
        for position, _label, color, marker in positions:
            condition = next(
                (item for item in window.conditions if item.position == position),
                None,
            )
            if condition is None:
                continue
            if position == "centered":
                centered = condition
            checks = sorted(condition.checks, key=lambda item: item.duration_s)
            xs = [item.duration_s for item in checks]
            ys = [item.worst_model_mae_steps_min for item in checks]
            right.plot(xs, ys, color=color, linewidth=1.5, alpha=0.75, zorder=1)
            right.scatter(xs, ys, color=color, marker=marker, s=58, zorder=3)
        right.legend(
            handles=[
                Line2D(
                    [0],
                    [0],
                    marker=markers,
                    linestyle="none",
                    markerfacecolor=colors,
                    markeredgecolor=colors,
                    markersize=8,
                    label=text,
                )
                for _pos, text, colors, markers in positions
            ],
            loc="lower center",
            ncol=2,
            frameon=True,
            facecolor=PALETTE["surface"],
            edgecolor="none",
            framealpha=0.92,
            fontsize=ct["legend_small_pt"],
            handletextpad=0.3,
            columnspacing=1.2,
        )
        first = None
        if centered is not None:
            first = next(
                (item for item in centered.checks if item.coverage_complete),
                None,
            )
        tolerance = (
            centered.tolerance_mae_max_steps_min
            if centered is not None
            else window.conditions[0].tolerance_mae_max_steps_min
        )
        right.axhline(
            tolerance,
            color=PALETTE["accent"],
            linestyle="--",
            linewidth=1.4,
            zorder=2,
        )
        right.text(
            10.7,
            tolerance + 0.9,
            f"容許上限 {tolerance:.2f} 步／分鐘",
            ha="right",
            va="bottom",
            fontsize=ct["annotation_pt"],
            fontweight="bold",
            color=PALETTE["accent"],
        )
        right.set_xlim(2.5, 10.8)
        right.set_ylim(-5.0, 49.5)
        right.set_xticks(list(window.durations_s))
        right.set_yticks([0, 10, 20, 30, 40])
        right.set_xlabel("視窗長度（秒）")
        right.set_ylabel("最差模型誤差\n（步／分鐘）")
        if first is not None:
            right.scatter(
                first.duration_s,
                first.worst_model_mae_steps_min,
                s=190,
                facecolors="none",
                edgecolors=PALETTE["accent"],
                linewidths=2.0,
                zorder=4,
            )
            right.annotate(
                f"首個完整覆蓋：{first.duration_s:.1f} 秒\n"
                f"{first.worst_model_mae_steps_min:.2f} 步／分鐘",
                xy=(first.duration_s, first.worst_model_mae_steps_min),
                xytext=(10.5, 42.8),
                textcoords="data",
                ha="right",
                va="top",
                fontsize=ct["annotation_pt"],
                color=PALETTE["ink"],
                linespacing=1.35,
                bbox={
                    "facecolor": PALETTE["surface"],
                    "edgecolor": "none",
                    "alpha": 0.9,
                    "pad": 1.8,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": PALETTE["ink_muted"],
                    "linewidth": 1.3,
                    "shrinkA": 2,
                    "shrinkB": 7,
                },
                zorder=5,
            )
        if window.first_satisfying_duration_s is None:
            right.text(
                2.7,
                47.5,
                f"{window.n_conditions} 項皆未達門檻",
                ha="left",
                va="top",
                fontsize=ct["annotation_pt"],
                color=PALETTE["accent"],
                zorder=5,
            )
        else:
            right.text(
                0.02,
                0.97,
                f"最短達標 {window.first_satisfying_duration_s:.1f} 秒",
                transform=right.transAxes,
                ha="left",
                va="top",
                fontsize=ct["annotation_pt"],
                color=PALETTE["accent"],
                zorder=5,
            )
    _save(fig, path, type_map=ct, left=0.13, right=0.985, top=0.865, bottom=0.27)


def _render_glossary_panel(path: Path) -> None:
    fig, ax = _diagram_axes(height=6.8)
    _fig_title(fig, "名詞釋義：五個常被問到的詞")
    ax.add_patch(
        Rectangle(
            (0.35, 5.48),
            11.3,
            0.56,
            facecolor=PALETTE["surface_alt"],
            edgecolor="none",
            zorder=0,
        )
    )
    ax.text(
        0.5,
        5.76,
        "名詞",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["tick_strong_pt"],
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.text(
        3.2,
        5.76,
        "解釋",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["tick_strong_pt"],
        fontweight="bold",
        color=PALETTE["ink"],
    )
    rows = (
        ("步頻", "每分鐘步數（步／分鐘），是行動能力直觀的時序測量。"),
        ("平均絕對誤差", "預測步頻與參考步頻差距的平均（步／分鐘），越小越好。"),
        ("共形預測", "用過去誤差分布決定區間寬度，讓新個體有指定命中率。"),
        ("共同失效", "多個模型在同一個片段一起出錯；共識看起來安全，其實不是。"),
        ("跨相機外推", "只換相機視角，不換資料集與場域；它不是外部驗證。"),
    )
    for index, (term, description) in enumerate(rows):
        center = 4.98 - index * 0.9
        if index:
            ax.plot(
                [0.45, 11.55],
                [center + 0.45, center + 0.45],
                color=PALETTE["line_soft"],
                linewidth=0.9,
            )
        ax.text(
            0.5,
            center,
            term,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["body_large_pt"],
            fontweight="bold",
            color=PALETTE["primary"],
        )
        ax.text(
            3.2,
            center,
            description,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["body_medium_pt"],
            color=PALETTE["ink"],
        )
    ax.text(
        0.5,
        0.95,
        "備用頁：被問到名詞時使用；回答完回到主線。",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["body_medium_pt"],
        color=PALETTE["ink"],
    )
    ax.text(
        0.5,
        0.48,
        "示意圖，非參與者資料",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["annotation_medium_pt"],
        color=PALETTE["ink_muted"],
    )
    _save(fig, path, left=0.02, right=0.98, top=0.88, bottom=0.06)


def synthetic_skeleton_fixture(phase_index: int) -> np.ndarray:
    """回傳單一步態相位的決定性 14 關節合成姿勢座標。

    座標是手工建構的正規化影像座標，不是真實參與者骨架；只用來說明姿勢
    結構與步態相位。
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
    fig, axes = _new_grid(1, 3)
    phases = ("腳跟著地", "支撐中期", "腳尖離地")
    ink_bones = ((0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7), (1, 8), (8, 11), (1, 11))
    left_bones = ((8, 9), (9, 10))
    right_bones = ((11, 12), (12, 13))
    for index, (ax, phase) in enumerate(zip(np.ravel(axes), phases, strict=True)):
        joints = synthetic_skeleton_fixture(index)
        for start, end in ink_bones:
            ax.plot(
                [joints[start, 0], joints[end, 0]],
                [joints[start, 1], joints[end, 1]],
                color=PALETTE["ink"],
                linewidth=4.0,
                solid_capstyle="round",
                zorder=2,
            )
        for bone_list, side in ((left_bones, "left"), (right_bones, "right")):
            for start, end in bone_list:
                ax.plot(
                    [joints[start, 0], joints[end, 0]],
                    [joints[start, 1], joints[end, 1]],
                    color=SIDE_COLORS[side],
                    linewidth=4.0,
                    solid_capstyle="round",
                    zorder=3,
                )
        ax.scatter(joints[0, 0], joints[0, 1], s=180, color=PALETTE["ink"], zorder=4)
        ink_joints = (1, 2, 3, 4, 5, 6, 7)
        ax.scatter(
            joints[list(ink_joints), 0],
            joints[list(ink_joints), 1],
            s=20,
            color=PALETTE["ink"],
            zorder=5,
        )
        ax.scatter(
            joints[[8, 9, 10], 0],
            joints[[8, 9, 10], 1],
            s=28,
            color=SIDE_COLORS["left"],
            zorder=5,
        )
        ax.scatter(
            joints[[11, 12, 13], 0],
            joints[[11, 12, 13], 1],
            s=28,
            color=SIDE_COLORS["right"],
            zorder=5,
        )
        ax.plot([0.28, 0.72], [0.02, 0.02], color=PALETTE["line"], linewidth=1.2, zorder=0)
        ax.set_xlim(0.24, 0.76)
        ax.set_ylim(-0.04, 1.02)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(
            phase,
            fontsize=CHART_TYPE["panel_title_pt"],
            fontweight="bold",
            color=PALETTE["ink"],
            pad=8,
        )
    _fig_title(fig, "合成骨架動作相位示意（非參與者資料）")
    handles = [
        Line2D([0], [0], color=SIDE_COLORS["left"], linewidth=4.0, label="左腳"),
        Line2D([0], [0], color=SIDE_COLORS["right"], linewidth=4.0, label="右腳"),
        Line2D([0], [0], color=PALETTE["ink"], linewidth=4.0, label="軀幹與手臂"),
    ]
    fig.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        ncol=3,
        frameon=False,
        fontsize=CHART_TYPE["legend_pt"],
        handletextpad=0.4,
        columnspacing=1.6,
    )
    _save(fig, path, left=0.04, right=0.98, top=0.84, bottom=0.06)


def _render_checklist(report: ReportData, path: Path) -> None:
    fig, ax = _diagram_axes(height=6.8)
    _fig_title(fig, f"可信使用檢查表：{len(report.checklist)} 個條件、報告動作與證據等級")
    headers = ("條件", "報告動作", "證據等級")
    col_x = (0.5, 4.55, 8.55)
    ax.add_patch(
        Rectangle(
            (0.35, 5.66),
            11.3,
            0.62,
            facecolor=PALETTE["surface_alt"],
            edgecolor="none",
            zorder=0,
        )
    )
    for x_pos, label in zip(col_x, headers, strict=True):
        ax.text(
            x_pos,
            5.97,
            label,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["tick_strong_pt"],
            fontweight="bold",
            color=PALETTE["ink"],
        )
    action_colors = {
        "report": QUALITY_COLORS["pass"],
        "caution": QUALITY_COLORS["caution"],
        "stop": QUALITY_COLORS["stop"],
    }
    rows = report.checklist
    top = 5.58
    bottom = 0.72
    step = (top - bottom) / max(len(rows), 1)
    for row_index, row in enumerate(rows):
        center = top - step * (row_index + 0.5)
        if row_index:
            separator_y = top - step * row_index
            ax.plot(
                [0.45, 11.55],
                [separator_y, separator_y],
                color=PALETTE["line_soft"],
                linewidth=0.9,
            )
        condition = display_label(_CHECKLIST_ITEM_LABELS, row.item, kind="checklist item")
        action = display_label(_CHECKLIST_ACTION_LABELS, row.action, kind="checklist action")
        grade = display_label(_GRADE_LABELS, row.grade, kind="checklist grade")
        ax.text(
            col_x[0],
            center,
            condition,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["body_large_pt"],
            color=PALETTE["ink"],
        )
        ax.text(
            col_x[1],
            center,
            action,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["body_strong_pt"],
            fontweight="bold",
            color=action_colors.get(row.action, PALETTE["ink"]),
        )
        ax.text(
            col_x[2],
            center,
            grade,
            ha="left",
            va="center",
            fontsize=CHART_TYPE["body_strong_pt"],
            color=PALETTE["ink_muted"],
        )
    ax.text(
        0.5,
        0.36,
        "報告動作分為可報告（附品質旗標）、謹慎（加註限制）與停止報告；證據等級分為強、中等、弱。",
        ha="left",
        va="center",
        fontsize=CHART_TYPE["annotation_medium_pt"],
        color=PALETTE["ink_muted"],
    )
    _save(fig, path, left=0.02, right=0.98, top=0.88, bottom=0.06)


def _render_provenance(report: ReportData, path: Path) -> None:
    ct = PANEL_CHART_TYPE
    fig, _ = _new_fig(
        height=SPACING["provenance_panel_height_in"],
        width=SPACING["provenance_panel_width_in"],
        type_map=ct,
    )
    fig.clf()
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    fig.patch.set_facecolor(PALETTE["canvas"])
    ax.set_facecolor(PALETTE["canvas"])
    _fig_title(fig, "報告執行紀錄與產物雜湊", x=0.07, y=0.968, type_map=ct)

    provenance = report.provenance
    margin = 0.07
    right_edge = 1.0 - margin
    ax.plot(
        [margin, right_edge],
        [0.925, 0.925],
        color=PALETTE["line_soft"],
        linewidth=1.0,
    )
    ax.text(
        margin,
        0.893,
        "報告執行紀錄",
        ha="left",
        va="center",
        fontsize=ct["panel_title_pt"],
        fontweight="bold",
        color=PALETTE["primary"],
    )

    run_prefix, separator, run_suffix = provenance.run_id.partition("-")
    run_lines = (run_prefix, f"{separator}{run_suffix}") if separator else (run_prefix,)
    generated = provenance.generated_at_utc
    try:
        from datetime import datetime

        parsed = datetime.fromisoformat(generated.replace("Z", "+00:00"))
        generated_label = parsed.strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        generated_label = generated
    rows: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("執行編號", run_lines),
        ("程式提交", (f"{provenance.code_commit[:12]}…",)),
        ("設定雜湊", (f"{provenance.config_sha256[:12]}…",)),
        ("套件鎖定雜湊", (f"{provenance.uv_lock_sha256[:12]}…",)),
        ("產生時間", (generated_label,)),
    )
    label_y = 0.846
    for label, values in rows:
        ax.text(
            margin,
            label_y,
            label,
            ha="left",
            va="center",
            fontsize=ct["annotation_pt"],
            color=PALETTE["ink_muted"],
        )
        value_y = label_y - 0.031
        for value in values:
            ax.text(
                margin,
                value_y,
                value,
                ha="left",
                va="center",
                fontsize=ct["body_pt"],
                color=PALETTE["ink"],
            )
            value_y -= 0.030
        label_y -= 0.038 + 0.031 * len(values)

    ax.plot(
        [margin, right_edge],
        [label_y + 0.010, label_y + 0.010],
        color=PALETTE["line_soft"],
        linewidth=1.0,
    )
    section_y = label_y - 0.020
    ax.text(
        margin,
        section_y,
        "核心產物雜湊（前 12 碼）",
        ha="left",
        va="center",
        fontsize=ct["panel_title_pt"],
        fontweight="bold",
        color=PALETTE["primary"],
    )

    artifacts = provenance.artifacts
    column_x = (margin, 0.53)
    columns = 2
    rows_count = max(1, (len(artifacts) + columns - 1) // columns)
    top_y = section_y - 0.052
    bottom_limit = 0.085
    row_step = min(0.060, (top_y - bottom_limit) / max(rows_count, 1))
    for index, ref in enumerate(artifacts):
        column = index // rows_count
        row = index % rows_count
        if column >= columns:
            break
        x = column_x[column]
        y = top_y - row * row_step
        label = _ARTIFACT_LABELS.get(ref.artifact, ref.artifact)
        ax.text(
            x,
            y,
            label,
            ha="left",
            va="center",
            fontsize=ct["annotation_medium_pt"],
            color=PALETTE["ink"],
        )
        ax.text(
            x,
            y - row_step * 0.46,
            f"{str(ref.sha256)[:12]}…",
            ha="left",
            va="center",
            fontsize=ct["annotation_pt"],
            color=PALETTE["ink_muted"],
        )
    ax.text(
        margin,
        0.103,
        "路徑已遮蔽；完整雜湊見彙總\n報告資料與執行紀錄。",
        ha="left",
        va="top",
        fontsize=ct["annotation_pt"],
        color=PALETTE["ink_muted"],
        linespacing=1.18,
    )
    _save(fig, path, adjust=False, type_map=ct)


def _render_disabled_panel(path: Path, *, title: str, detail: str) -> None:
    fig, ax = _new_fig()
    ax.axis("off")
    ax.text(
        0.5,
        0.58,
        title,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=CHART_TYPE["panel_title_large_pt"],
        fontweight="bold",
        color=PALETTE["ink"],
    )
    ax.text(
        0.5,
        0.40,
        _wrap(detail, 30),
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=CHART_TYPE["body_strong_pt"],
        color=PALETTE["ink_muted"],
        linespacing=1.6,
    )
    _save(
        fig,
        path,
        left=0.05,
        right=0.95,
        top=0.9,
        bottom=0.1,
        source="視覺產生器（面板停用，無資料）",
    )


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
    deployable = [row for row in report.methods if not row.is_oracle]
    best = min(deployable, key=lambda row: row.mae_steps_min)
    worst = max(deployable, key=lambda row: row.mae_steps_min)
    ours = _method(report.methods, "P2")
    oracle = max(report.methods, key=lambda row: row.is_oracle)
    return (
        f"水平點圖顯示 {len(report.methods)} 種方法的步頻平均絕對誤差與 95% 信賴區間"
        f"（步／分鐘），樣本為 {ours.n_participants} 位參與者、{ours.n_clips} 個片段。"
        f"可部署方法中最低為 {_method_label(best.method)} "
        f"{best.mae_steps_min:.2f}，本研究方法 {ours.mae_steps_min:.2f}，"
        f"上限參考 {oracle.mae_steps_min:.2f} 不可部署；最高為 "
        f"{_method_label(worst.method)} {worst.mae_steps_min:.2f} "
        "步／分鐘。"
    )


def _mae_takeaway(report: ReportData) -> str:
    deployable = [row for row in report.methods if not row.is_oracle]
    best = min(deployable, key=lambda row: row.mae_steps_min)
    worst = max(deployable, key=lambda row: row.mae_steps_min)
    ours = _method(report.methods, "P2")
    return (
        f"可部署方法中 {_method_label(best.method)} 平均絕對誤差最低"
        f"（{best.mae_steps_min:.2f} 步／分鐘），本研究方法為 {ours.mae_steps_min:.2f} "
        f"步／分鐘，最高為 {_method_label(worst.method)} "
        f"{worst.mae_steps_min:.2f}；平均超過預設門檻 1.20 步／分鐘。"
    )


def _model_disagreement_alt(report: ReportData) -> str:
    clip = report.representative_clip
    if clip is None:
        return "代表片段面板停用，因此沒有模型步頻比較圖。"
    parts = "、".join(
        f"{_model_display(model)}（姿勢估計模型）{value:.2f}"
        for model, value in zip(clip.models, clip.cadence_steps_min, strict=True)
    )
    return (
        f"長條圖顯示同一段步態影片在三個姿勢估計模型的步頻：{parts} 步／分鐘；"
        f"Xsens（動作捕捉參考系統）參考值 "
        f"{clip.reference_cadence_steps_min:.2f} 步／分鐘，模型間差距 "
        f"{clip.cadence_range_steps_min:.2f} 步／分鐘。"
    )


def _model_disagreement_takeaway(report: ReportData) -> str:
    clip = report.representative_clip
    if clip is None:
        return "代表片段面板停用，無法比較模型分歧。"
    return (
        f"同一段步態影片的模型間差距為 {clip.cadence_range_steps_min:.2f} 步／分鐘；"
        "模型間一致只是警訊，不證明答案正確。"
    )


def _subject_alt(report: ReportData) -> str:
    row = _method(report.methods, "P2")
    worst = max(row.subject_errors, key=lambda item: item.abs_error_steps_min)
    best = min(row.subject_errors, key=lambda item: item.abs_error_steps_min)
    return (
        f"橫向點圖顯示本研究方法在 {len(row.subject_errors)} 位參與者的步頻絕對誤差"
        f"（步／分鐘）：最高為{_participant_label(worst.participant_id)} 的 "
        f"{worst.abs_error_steps_min:.2f}，最低為"
        f"{_participant_label(best.participant_id)} 的 {best.abs_error_steps_min:.2f}。"
    )


def _subject_takeaway(report: ReportData) -> str:
    row = _method(report.methods, "P2")
    worst = max(row.subject_errors, key=lambda item: item.abs_error_steps_min)
    mean_error = sum(item.abs_error_steps_min for item in row.subject_errors) / len(
        row.subject_errors
    )
    return (
        f"最差為{_participant_label(worst.participant_id)}，誤差 "
        f"{worst.abs_error_steps_min:.2f} 步／分鐘；逐位平均 "
        f"{mean_error:.2f} 步／分鐘。"
    )


def _calibration_alt(report: ReportData) -> str:
    bins = sorted(report.reliability.bins, key=lambda item: item.bin_index)
    medians = [item.abs_error_median_steps_min for item in bins]
    worst = max(bins, key=lambda item: item.abs_error_median_steps_min)
    return (
        f"折線圖顯示 {sum(item.n for item in bins)} 筆預測在 {len(bins)} 個信心分箱的"
        f"步頻誤差中位數與四分位距（步／分鐘）；中位誤差介於 "
        f"{min(medians):.2f}–{max(medians):.2f}，最高為第 "
        f"{worst.bin_index + 1} 箱的 {worst.abs_error_median_steps_min:.2f} 步／分鐘。"
    )


def _calibration_takeaway(report: ReportData) -> str:
    bins = sorted(report.reliability.bins, key=lambda item: item.bin_index)
    largest_sigma = max(bins, key=lambda item: item.sigma_median_steps_min)
    lower = [item.abs_error_median_steps_min for item in bins if item is not largest_sigma] or [
        item.abs_error_median_steps_min for item in bins
    ]
    return (
        f"其餘 {len(lower)} 箱的中位誤差介於 {min(lower):.2f}–{max(lower):.2f}，"
        f"第 {largest_sigma.bin_index + 1} 箱為 "
        f"{largest_sigma.abs_error_median_steps_min:.2f} 步／分鐘；分箱只用來描述，"
        "不證明單調校準。"
    )


def _reliability_alt(report: ReportData) -> str:
    reliability = report.reliability
    return (
        f"散點圖顯示 {reliability.n_predictions} 筆樣本外預測的信心分數排名百分位與"
        f"實際誤差排名百分位，涵蓋 {reliability.n_participants} 位參與者。"
        f"整體排序相關係數 {reliability.overall_spearman:.2f}（95% 信賴區間 "
        f"{reliability.overall_ci_low:.2f}–{reliability.overall_ci_high:.2f}），"
        f"參與者內排序相關係數 {reliability.within_subject_spearman:.2f}（95% 信賴區間 "
        f"{reliability.within_ci_low:.2f}–{reliability.within_ci_high:.2f}）。"
    )


def _reliability_takeaway(report: ReportData) -> str:
    reliability = report.reliability
    verdict = "達到" if reliability.meets_g4 else "未達"
    return (
        f"整體排序相關係數 {reliability.overall_spearman:.2f}、參與者內 "
        f"{reliability.within_subject_spearman:.2f}；預設門檻 "
        f"{reliability.g4_threshold:.2f}，{verdict}門檻，但整體關聯仍偏弱。"
    )


def _coverage_alt(report: ReportData) -> str:
    coverage = report.coverage
    points = sorted(coverage.points, key=lambda item: item.coverage)
    first = points[0]
    last = points[-1]
    primary = next(
        (item for item in points if item.kind == "gate_primary_set"),
        points[-1],
    )
    return (
        f"折線圖顯示覆蓋率從 {first.coverage:.0%} 到 {last.coverage:.0%} 時，"
        f"本研究方法的步頻平均絕對誤差（步／分鐘）：{first.coverage:.0%} 為 "
        f"{first.p2_mae_steps_min:.2f}，達標主分析集（{primary.coverage:.0%}）為 "
        f"{primary.p2_mae_steps_min:.2f}，{last.coverage:.0%} 為 "
        f"{last.p2_mae_steps_min:.2f}；圖中標出 {coverage.target:.0%} 目標與 "
        f"{coverage.actual_coverage:.0%} 實際覆蓋率。"
    )


def _coverage_takeaway(report: ReportData) -> str:
    coverage = report.coverage
    return (
        f"目標覆蓋率 {coverage.target:.0%} 未達，實際覆蓋率 "
        f"{coverage.actual_coverage:.0%}（保留 {coverage.retained_clips} 個片段）；"
        f"達標主分析集 {coverage.primary_clips} 個片段的誤差不能代表 "
        f"{coverage.target:.0%} 覆蓋率，誤差也未隨覆蓋率單調改善。"
    )


def _stress_window_alt(report: ReportData) -> str:
    stress = report.stress
    parts = [
        f"雙面板圖：左側為 {stress.n_conditions} 個壓力測試條件下本研究方法的步頻"
        f"平均絕對誤差（步／分鐘），範圍 "
        f"{stress.p2_mae_min_steps_min:.2f}–{stress.p2_mae_max_steps_min:.2f}；"
        f"其中 {stress.n_ranking_changes} 個條件的第一名方法改變，菱形標示第一名改變、"
        "圓點標示第一名不變。"
    ]
    window = report.window
    if window is None:
        parts.append("右側視窗長度面板停用，沒有安全視窗結論。")
        return "".join(parts)
    centered = next(
        (item for item in window.conditions if item.position == "centered"),
        None,
    )
    tolerance = (
        centered.tolerance_mae_max_steps_min
        if centered is not None
        else window.conditions[0].tolerance_mae_max_steps_min
    )
    right = (
        f"右側為 {window.n_conditions} 個視窗長度條件的置中與位移檢查，"
        f"容許上限 {tolerance:.2f} 步／分鐘"
    )
    if window.first_complete_coverage_duration_s is not None:
        right += (
            f"；首個完整覆蓋為 {window.first_complete_coverage_duration_s:.1f} 秒，"
            f"最差模型誤差 "
            f"{window.first_complete_coverage_worst_model_mae_steps_min:.2f} 步／分鐘"
        )
        if window.first_complete_coverage_worst_paired_mae_steps_min is not None:
            right += (
                f"、最差配對誤差 "
                f"{window.first_complete_coverage_worst_paired_mae_steps_min:.2f} 步／分鐘"
            )
    if window.first_satisfying_duration_s is None:
        right += "；所有條件皆未達門檻，因此沒有安全短視窗。"
    else:
        right += f"；最短達標視窗為 {window.first_satisfying_duration_s:.1f} 秒。"
    parts.append(right)
    return "".join(parts)


def _stress_window_takeaway(report: ReportData) -> str:
    stress = report.stress
    window = report.window
    parts = [
        f"壓力測試 {stress.n_conditions} 個條件中有 {stress.n_ranking_changes} 個"
        f"第一名改變，本研究方法誤差介於 "
        f"{stress.p2_mae_min_steps_min:.2f}–{stress.p2_mae_max_steps_min:.2f} 步／分鐘。"
    ]
    if window is None:
        parts.append("視窗長度面板停用。")
        return "".join(parts)
    if window.first_satisfying_duration_s is None:
        parts.append(f"{window.n_conditions} 個視窗條件皆未達門檻，沒有安全短視窗")
    else:
        parts.append(f"最短達標視窗為 {window.first_satisfying_duration_s:.1f} 秒")
    if window.first_complete_coverage_duration_s is not None:
        parts.append(
            f"；首個完整覆蓋為 {window.first_complete_coverage_duration_s:.1f} 秒，"
            f"最差模型誤差 "
            f"{window.first_complete_coverage_worst_model_mae_steps_min:.2f} 步／分鐘。"
        )
    else:
        parts.append("。")
    return "".join(parts)


def _methods_evolution_alt(report: ReportData) -> str:
    dataset = report.dataset
    stress = report.stress
    window = report.window
    transport_label = display_label(
        TRANSPORT_STATUS_LABELS, report.transport.overall_status, kind="transport status"
    )
    if window is None:
        window_phrase = "視窗長度面板停用"
    elif window.first_satisfying_duration_s is None:
        window_phrase = f"視窗長度 {window.n_conditions} 個條件沒有安全短視窗"
    else:
        window_phrase = (
            f"視窗長度 {window.n_conditions} 個條件最短達標 "
            f"{window.first_satisfying_duration_s:.1f} 秒"
        )
    return (
        "方法演進示意圖（非參與者資料）：由上而下四層依序為資料與分析單位、"
        "可重現管線、不確定性與邊界檢查。第一層說明 TOAGA 有 "
        f"{dataset.n_participants} 位參與者與 {dataset.n_complete_case_clips} 個完整案例片段，"
        "每位參與者只落在單一分割且測試集於建模前凍結。第二層列出讀取、解碼、姿勢、"
        "追蹤、校準、切段、測量、品質、報告九個階段。第三層包含可靠度模型、"
        "參與者重抽樣、信賴區間與共形預測。第四層列出壓力測試 "
        f"{stress.n_conditions} 個條件與 {stress.n_ranking_changes} 個排名改變、"
        f"{window_phrase}、跨相機外推整體判定為「{transport_label}」，"
        "以及外部協定失敗即停止、不補值、不跳格。"
    )


def _methods_evolution_takeaway(report: ReportData) -> str:
    transport_label = display_label(
        TRANSPORT_STATUS_LABELS, report.transport.overall_status, kind="transport status"
    )
    return (
        "四層設計把資料單位、九階段可重現管線、不確定性與邊界檢查分開；"
        f"壓力測試有 {report.stress.n_ranking_changes} 個排名改變，"
        f"跨相機外推判定為「{transport_label}」。"
    )


def _transport_alt(report: ReportData) -> str:
    transport = report.transport
    deltas = [item.delta_mae_steps_min for item in transport.participants]
    median_delta = float(np.median(deltas)) if deltas else transport.t3_median_delta_mae
    same_median = float(
        np.median([item.same_camera_mae_steps_min for item in transport.participants])
    )
    cross_median = float(
        np.median([item.cross_camera_mae_steps_min for item in transport.participants])
    )
    return (
        f"啞鈴圖比較 {len(transport.participants)} 位參與者的同相機與跨相機步頻平均"
        f"絕對誤差（步／分鐘）；同相機誤差中位數 {same_median:.2f}，"
        f"跨相機誤差中位數 {cross_median:.2f}，"
        f"差距中位數 {median_delta:.2f} 步／分鐘。"
    )


def _transport_takeaway(report: ReportData) -> str:
    transport = report.transport
    status = display_label(
        TRANSPORT_STATUS_LABELS, transport.overall_status, kind="transport status"
    )
    return (
        f"跨相機移轉整體判定為「{status}」：相機間排序相關係數 "
        f"{transport.t1_spearman:.2f}（門檻 {transport.t1_threshold:.2f}），"
        f"跨相機覆蓋率 {transport.t2_coverage:.1%} 低於目標 "
        f"{transport.t2_target_coverage:.0%}；只描述現象，不宣稱臨床效果。"
    )


def _flatten_alt_cell(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    merged = lines[0]
    for line in lines[1:]:
        previous = merged[-1]
        following = line[0]
        needs_space = (previous.isascii() and previous.isalnum() and not following.isascii()) or (
            following.isascii()
            and following.isalnum()
            and previous.isalpha()
            and not previous.isascii()
        )
        merged += (" " if needs_space else "") + line
    return merged


def _readiness_alt(report: ReportData) -> str:
    parts: list[str] = []
    for row in report.readiness:
        dataset, models, source_rgb, reference, testable = (
            _flatten_alt_cell(cell) for cell in _readiness_cells(row)
        )
        parts.append(
            f"{dataset}：姿勢模型 {models}、原始彩色影像 {source_rgb}、"
            f"參考標準 {reference}、完整方案可測 {testable}"
        )
    return (
        f"表格比較 {len(report.readiness)} 個資料集的就緒程度：" + "；".join(parts) + "。"
        "欄位依序為姿勢估計模型、原始彩色影像、參考標準與完整方案可測性。"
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
    testable_labels = [_readiness_label(item) for item in testable]
    future_labels = [_readiness_label(item) for item in future]
    if testable:
        text = f"目前只有 {'、'.join(testable_labels)} 能測完整方案。"
        if future_labels:
            text += f"{'、'.join(future_labels)}仍需先接上轉接器，尚未執行。"
        return text + "其餘資料集只能做受限的附錄分析。"
    return "沒有資料集能測完整方案，只能做受限的附錄分析。"


def _readiness_label(dataset: str) -> str:
    if dataset == "Future external":
        return "未來外部資料集"
    return dataset


def _intervals_80_alt(report: ReportData) -> str:
    target = report.calibration.primary.target(0.8)
    rows = sorted(target.intervals, key=lambda item: item.estimated_cadence_steps_min)
    misses = [item for item in rows if not item.covered]
    min_width = min(item.width_steps_min for item in rows)
    max_width = max(item.width_steps_min for item in rows)
    miss_text = "、".join(_participant_label(item.participant_id) for item in misses) or "無"
    return (
        f"水平區間圖顯示 {target.n_participants} 位參與者的 80% 校準區間與 Xsens"
        f"（動作捕捉參考系統）參考步頻（步／分鐘）；命中 {target.hits} 位、"
        f"未命中為{miss_text}，平均寬度 {target.mean_width_steps_min:.2f} 步／分鐘，"
        f"各人區間寬度介於 {min_width:.2f}–{max_width:.2f}；未命中者的絕對誤差為 "
        f"{'、'.join(f'{item.abs_error_steps_min:.2f}' for item in misses) or '無'}。"
    )


def _per_participant_calibration_alt(report: ReportData) -> str:
    target = report.calibration.primary.target(0.8)
    rows = sorted(target.intervals, key=lambda item: item.abs_error_steps_min)
    worst = rows[-1]
    return (
        f"雙面板長條圖顯示 {target.n_participants} 位參與者在 80% 校準下的絕對誤差與"
        f"區間寬度（步／分鐘），依誤差由小到大排序。最大誤差為"
        f"{_participant_label(worst.participant_id)} 的 {worst.abs_error_steps_min:.2f}，"
        f"平均區間寬度 {target.mean_width_steps_min:.2f} 步／分鐘。"
    )


def _per_participant_calibration_takeaway(report: ReportData) -> str:
    target = report.calibration.primary.target(0.8)
    misses = [item for item in target.intervals if not item.covered]
    if misses:
        miss_text = "、".join(
            f"{_participant_label(item.participant_id)}（誤差 {item.abs_error_steps_min:.2f}）"
            for item in misses
        )
    else:
        miss_text = "無"
    return (
        f"80% 目標命中 {target.hits}/{target.n_participants}；未命中為{miss_text}；"
        f"平均區間寬度 {target.mean_width_steps_min:.2f} 步／分鐘，"
        "寬度是部署時的主要限制。"
    )


def _calibration_tradeoff_alt(report: ReportData) -> str:
    primary = report.calibration.primary
    target_80 = primary.target(0.8)
    target_90 = primary.target(0.9)
    return (
        f"散點圖比較 80% 與 90% 校準目標：80% 目標命中 "
        f"{target_80.hits}/{target_80.n_participants}、覆蓋率 "
        f"{target_80.coverage:.1%}（95% 信賴區間 {target_80.coverage_ci_low:.1%}–"
        f"{target_80.coverage_ci_high:.1%}）、平均寬度 "
        f"{target_80.mean_width_steps_min:.2f} 步／分鐘（95% 信賴區間 "
        f"{target_80.width_ci_low:.2f}–{target_80.width_ci_high:.2f}）；90% 目標命中 "
        f"{target_90.hits}/{target_90.n_participants}、覆蓋率 "
        f"{target_90.coverage:.1%}（95% 信賴區間 {target_90.coverage_ci_low:.1%}–"
        f"{target_90.coverage_ci_high:.1%}）、平均寬度 "
        f"{target_90.mean_width_steps_min:.2f} 步／分鐘（95% 信賴區間 "
        f"{target_90.width_ci_low:.2f}–{target_90.width_ci_high:.2f}）。"
    )


def _weight_simplex_alt(report: ReportData) -> str:
    weights = report.weights
    surface = weights.surface
    errors = [item.mean_abs_error_steps_min for item in surface]
    selected = weights.full_sample_weights
    return (
        f"三角座標圖顯示 {len(surface)} 個權重組合的全樣本平均絕對誤差表面"
        f"（步／分鐘），誤差範圍 {min(errors):.2f}–{max(errors):.2f}。"
        f"全樣本選中權重為 AlphaPose（姿勢估計模型）{selected.alphapose:.1f}、"
        f"Detectron（姿勢估計模型）{selected.detectron:.1f}、OpenPose（姿勢估計模型）"
        f"{selected.openpose:.1f}；此圖只用於描述，不作樣本外評估。"
    )


def _weight_oof_alt(report: ReportData) -> str:
    oof = report.weights.oof
    detectron_mean = sum(item.detectron_abs_error_steps_min for item in oof) / len(oof)
    grid_mean = sum(item.grid_abs_error_steps_min for item in oof) / len(oof)
    genetic_mean = sum(item.genetic_abs_error_steps_min for item in oof) / len(oof)
    comparison = report.weights.grid_vs_genetic
    decision = WEIGHT_DECISION_LABELS.get(comparison.decision, comparison.decision)
    return (
        f"逐位參與者點圖比較 {len(oof)} 位參與者的樣本外步頻絕對誤差（步／分鐘）："
        f"Detectron（姿勢估計模型）平均 {detectron_mean:.2f}、格子搜尋平均 "
        f"{grid_mean:.2f}、基因演算法平均 {genetic_mean:.2f}。格子搜尋與基因演算法的"
        f"平均差距 {comparison.mean_difference_steps_min:.2f} 步／分鐘（95% 信賴區間 "
        f"{comparison.ci_low_steps_min:.2f} 至 {comparison.ci_high_steps_min:.2f}），"
        f"比較判定為「{decision}」，只作探索性次要分析。"
    )


def _checklist_alt(report: ReportData) -> str:
    items = "、".join(
        display_label(_CHECKLIST_ITEM_LABELS, item.item, kind="checklist item")
        for item in report.checklist
    )
    return (
        f"可信使用檢查表列出 {len(report.checklist)} 個條件（{items}），"
        "每列對應報告動作與證據等級；報告動作分為可報告、謹慎與停止報告，"
        "證據等級分為強、中等與弱。"
    )


def _provenance_alt(report: ReportData) -> str:
    provenance = report.provenance
    artifact_labels = "、".join(
        _ARTIFACT_LABELS.get(item.artifact, item.artifact) for item in provenance.artifacts
    )
    return (
        "報告執行紀錄與核心產物雜湊面板：列出執行編號、程式提交與產生時間，"
        f"以及 {len(provenance.artifacts)} 項核心產物（{artifact_labels}）的雜湊前段；"
        "路徑已遮蔽，完整雜湊見彙總報告資料與執行紀錄。"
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
        raise StageError("visuals", f"not a PNG file: {path.name}")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def _display_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.name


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
        "count_label": asset.count_label,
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
    """以與 JSON 承載相同的規則驗證具型別的登記冊視覺。"""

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
        "dirty_check_ignored_paths": list(registry.dirty_check_ignored_paths),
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
    """視覺資產缺失、不安全或無法回溯時回報錯誤。"""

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
    ignored_paths = _validate_ignored_paths(payload.get("dirty_check_ignored_paths", []))
    chain = ChainOutputs(repo_root=repo_root, results_dir=repo_root / "results")
    for item in ignored_paths:
        if not chain.is_declared(repo_root / item):
            raise StageError(
                "visuals",
                f"visual registry ignored path is not a declared chain output: {item}",
            )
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
    # 每張資產只歸屬一個主要章節，但可被簡報其他章節重用，因此呼叫端已知
    # 使用情況時按報告內容檢查章節覆蓋，否則退回用登記冊自帶的章節。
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
    """由報告章節推導登記冊 id 與允許的章節。"""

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
    """以具型別報告參照的視覺 id 驗證登記冊。"""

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
    marker_text = alt_text + asset["caption"]
    if asset["synthetic"] and "示意" not in marker_text:
        raise StageError("visuals", f"synthetic asset {asset_id} is not marked illustrative")
    if asset["type"] == "data_chart":
        if not isinstance(asset["n"], int) or isinstance(asset["n"], bool) or asset["n"] < 1:
            raise StageError("visuals", f"data chart {asset_id} has no positive n")
        if not _non_empty_str(asset["count_label"]):
            raise StageError("visuals", f"data chart {asset_id} has no count label")
        if not _non_empty_str(asset["units"]):
            raise StageError("visuals", f"data chart {asset_id} has no units")
        if not _non_empty_str(asset["takeaway"]):
            raise StageError("visuals", f"data chart {asset_id} has no text takeaway")
    else:
        if asset["n"] is not None:
            raise StageError(
                "visuals",
                f"non-data visual {asset_id} must not claim a sample size",
            )
        if asset["count_label"] is not None:
            raise StageError(
                "visuals",
                f"non-data visual {asset_id} must not claim a count label",
            )
        if not _non_empty_str(asset["units"]):
            raise StageError("visuals", f"non-data visual {asset_id} has no units")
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
