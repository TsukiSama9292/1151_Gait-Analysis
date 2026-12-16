"""Assemble the themed final deck and audit it against the canonical report.

The deck builder consumes :class:`~gait_analysis.report.ReportData` (loaded from
``deck_numbers.json``) and the visual registry only. It never reads a raw result
file, and it never invents a measurement: slide text is selected from the report
sections, and every number in the rendered PowerPoint must already exist in the
report payload or its visual metadata.

The public seams are :func:`build_slide_plan`, :func:`build_deck`, and
:func:`audit_deck`. PowerPoint and PDF rendering live at this edge; the plan and
QA checks are plain data so tests can run without a participant dataset.
"""

from __future__ import annotations

import re
import shutil
import struct
import subprocess
import tempfile
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

from .errors import StageError
from .manifest import sha256_file as _sha256_file
from .report import (
    CANONICAL_DECK_LAYOUT,
    CONTENT_SECTIONS,
    MAX_DECK_PAGES,
    MIN_DECK_PAGES,
    SECTION_ORDER,
    SECTION_TITLES,
    TOC_GROUPS,
    DeckPagePlan,
    NumberRecord,
    Provenance,
    Section,
    TocEntry,
    assign_toc_pages,
    display_unit,
    format_number,
)
from .speaker_script import script_section_lines
from .visual_theme import (
    DECK_TYPE,
    FONT_NAME,
    PALETTE,
    SPACING,
    STANDARD_BODY_WIDTHS,
    figure_source,
    hex_to_rgb,
)
from .visuals import VisualAsset, VisualRegistry, validate_visual_assets

DECK_SCHEMA_VERSION = 1
PAGE_WIDTH_IN = SPACING["slide_width_in"]
PAGE_HEIGHT_IN = SPACING["slide_height_in"]
INK = RGBColor(*hex_to_rgb(PALETTE["ink"]))
PRIMARY = RGBColor(*hex_to_rgb(PALETTE["primary"]))
ACCENT = RGBColor(*hex_to_rgb(PALETTE["accent"]))
INK_MUTED = RGBColor(*hex_to_rgb(PALETTE["ink_muted"]))
CANVAS = RGBColor(*hex_to_rgb(PALETTE["canvas"]))
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
PLACEHOLDER_RE = re.compile(
    r"\{[a-z0-9_]+\}|\b(?:TODO|TBD|XXX?|lorem|placeholder)\b|待補|待填",
    re.IGNORECASE,
)
TRANSPORT_KEYS = ("transport_t1_rho", "transport_t2_coverage", "transport_t3_median_delta")
SLIDE_CONTENT_PADDING_IN = SPACING["slide_content_padding_in"]


@dataclass(frozen=True)
class DeckIdentity:
    presenter: str
    presentation_date: str
    contact_url: str


DEFAULT_IDENTITY = DeckIdentity(
    presenter="Gait-Analysis 研究團隊",
    presentation_date="2026-12-16",
    contact_url="https://github.com/TsukiSama9292/Gait-Analysis",
)
DATA_CHART_TYPE = "data_chart"
MIN_DATA_VISUAL_AREA = 0.40
PAIR_GAP_IN = SPACING["pair_gap_in"]
CAPTION_HEIGHT_IN = SPACING["caption_height_in"]
LATIN_WIDTH_FACTOR = 0.62
STANDARD_TOP_IN = SPACING["standard_top_in"]
STANDARD_BOTTOM_IN = SPACING["standard_bottom_in"]
PAIR_BODY_TOP_IN = SPACING["pair_body_top_in"]
PAIR_BODY_HEIGHT_IN = SPACING["pair_body_height_in"]
PAIR_BODY_FONT_PT = DECK_TYPE["pair_body_pt"]
PAIR_BODY_LINE_SPACING = 0.86
PAIR_VISUAL_TOP_IN = SPACING["pair_visual_top_in"]
PAIR_VISUAL_BOTTOM_IN = SPACING["pair_visual_bottom_in"]
PAIR_BODY_WIDTH_IN = SPACING["pair_body_width_in"]
PAIR_VISUAL_LEFT_IN = SPACING["pair_visual_left_in"]
PAIR_VISUAL_WIDTH_IN = SPACING["pair_visual_width_in"]
COVER_TEXT_WIDTH_IN = SPACING["cover_text_width_in"]
COVER_VISUAL_LEFT_IN = SPACING["cover_visual_left_in"]
COVER_VISUAL_TOP_IN = SPACING["cover_visual_top_in"]
COVER_VISUAL_WIDTH_IN = SPACING["cover_visual_width_in"]
COVER_VISUAL_HEIGHT_IN = SPACING["cover_visual_height_in"]
REFERENCES_VISUAL_LEFT_IN = SPACING["references_visual_left_in"]
REFERENCES_VISUAL_TOP_IN = SPACING["references_visual_top_in"]
REFERENCES_VISUAL_WIDTH_IN = SPACING["references_visual_width_in"]
REFERENCES_VISUAL_HEIGHT_IN = SPACING["references_visual_height_in"]
# References body size. The spec floors footnotes at 12pt; the 12-entry core
# IEEE bibliography fits the two-column references slide only at 11pt, so the
# exception is documented here and floored separately below.
REFERENCES_FONT_PT = DECK_TYPE["references_pt"]
REFERENCES_MIN_FONT_PT = DECK_TYPE["references_pt"]


class DeckReport(Protocol):
    """The report fields the deck needs.

    ``ReportData`` satisfies this protocol; tests use a small fake so deck QA
    does not depend on the canonical dataset.
    """

    title: str
    subtitle: str
    thesis: str
    sections: Sequence[Section]
    toc: Sequence[TocEntry]
    numbers: Mapping[str, NumberRecord]
    provenance: Provenance

    def number_text(self, key: str) -> str: ...


@dataclass(frozen=True)
class SlidePlan:
    page: int
    section: str
    title: str
    content: tuple[str, ...]
    takeaway: str | None
    visual_ids: tuple[str, ...]
    backup: bool = False


@dataclass(frozen=True)
class QaCheck:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class DeckBuild:
    pptx_path: Path
    pdf_path: Path
    pdf_page_count: int
    plan: tuple[SlidePlan, ...]
    qa: tuple[QaCheck, ...]
    generated_at_utc: str

    @property
    def used_visual_ids(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(asset for slide in self.plan for asset in slide.visual_ids))


# Presentation copy. These are one-sentence slide takeaways, not measurements;
# every number on a slide still comes from the report payload or visual metadata.
_TAKEAWAY_TEXT: Mapping[str, tuple[str, ...]] = {
    "older_adults": ("步頻是行動能力的核心時序量；談的是測量，不是診斷。",),
    "why_trust": ("同一個動作，不同模型可能給出不同步頻；平均會藏住個體差異。",),
    "before_after": ("從追求模型排名，轉向界定可信邊界與停止報告的條件。",),
    "timeline": ("三週內從提案轉向結案；失敗與未執行項目都保留。",),
    "questions": ("四個問題分別問精度、可靠度、條件敏感度與不確定性。",),
    "data": ("公開資料、參與者層級分析集，與不能被當成外部驗證的資料。",),
    "methods": ("四層方法：固定分析單位、可重現管線、不確定性與邊界檢查。",),
    "accuracy": ("前三名差距小於個體差異，排名不是穩定結論。",),
    "reliability": ("信心分數能排序誤差，但不能保證校準或高覆蓋。",),
    "robustness": ("換條件就換排名；跨相機外推不被支持。",),
    "calibration": ("把不確定性變成命中數與區間寬度，兩者一起判。",),
    "weights": ("權重探索是負面結果：沒有打敗最佳單一模型。",),
    "positioning": ("信心分數不是新概念；本研究關注的是組合、共同失效與停止條件。",),
    "checklist": ("任何檢查不通過就停止報告；檢查表不是診斷規則。",),
    "limitations": ("小樣本、單一資料集、沒有外部驗證；不能越過臨床邊界。",),
    "conclusion": ("點估計需要區間；區間需要邊界；邊界需要誠實。",),
    "references": ("核心 IEEE 書目；完整清單見論文與 README。",),
    "backup_thresholds": ("只在被問到門檻與判定細節時使用。",),
    "backup_glossary": ("只在被問到名詞或常見問題時使用。",),
}


def build_slide_plan(
    report: DeckReport,
    page_plan: DeckPagePlan,
    *,
    available_visual_ids: Sequence[str] = (),
) -> tuple[SlidePlan, ...]:
    """Turn the report sections into a page-addressable slide plan."""

    _validate_page_plan(report, page_plan)
    _validate_takeaway_text(page_plan)
    counts = page_plan.counts()
    sections = {section.name: section for section in report.sections}
    available = set(available_visual_ids)
    slides: list[SlidePlan] = []
    page = 1
    for name in SECTION_ORDER:
        count = counts[name]
        section = sections.get(name)
        if section is None:
            raise StageError("deck", f"report is missing section {name}")
        if name == "cover":
            visuals = ("cover_camera_view",) if "cover_camera_view" in available else ()
            slides.append(
                SlidePlan(
                    page=page,
                    section=name,
                    title=report.title,
                    content=section.content,
                    takeaway=report.thesis,
                    visual_ids=visuals,
                )
            )
            page += count
            continue
        if name == "toc":
            slides.append(
                SlidePlan(
                    page=page,
                    section=name,
                    title=SECTION_TITLES["toc"],
                    content=(),
                    takeaway=section.content[0] if section.content else None,
                    visual_ids=(),
                )
            )
            page += count
            continue
        if name == "closing":
            slides.append(
                SlidePlan(
                    page=page,
                    section=name,
                    title="謝謝",
                    content=section.content,
                    takeaway=section.content[1] if len(section.content) > 1 else None,
                    visual_ids=(),
                )
            )
            page += count
            continue
        backup = name.startswith("backup_")
        groups = _section_groups(section, count, available)
        for group_index, (content_indices, visual_ids, _) in enumerate(groups):
            content = tuple(section.content[i] for i in content_indices)
            takeaway = _takeaway_for(name, group_index, content)
            slides.append(
                SlidePlan(
                    page=page,
                    section=name,
                    title=section.title,
                    content=content,
                    takeaway=takeaway,
                    visual_ids=visual_ids,
                    backup=backup,
                )
            )
            page += 1
    if len(slides) != page_plan.total_pages:
        raise StageError(
            "deck",
            f"slide plan has {len(slides)} pages but the page plan totals {page_plan.total_pages}",
        )
    _validate_plan_sections(slides, counts)
    return tuple(slides)


def _takeaway_for(
    section: str,
    group_index: int,
    content: Sequence[str],
) -> str | None:
    authored = _TAKEAWAY_TEXT.get(section)
    if authored is not None and group_index < len(authored):
        return authored[group_index]
    return content[0] if content else None


def _validate_takeaway_text(page_plan: DeckPagePlan) -> None:
    counts = page_plan.counts()
    for section, authored in _TAKEAWAY_TEXT.items():
        if len(authored) != counts[section]:
            raise StageError(
                "deck",
                f"takeaway copy for {section} has {len(authored)} lines; "
                f"page plan has {counts[section]} slides",
            )


def _section_groups(
    section: Section,
    count: int,
    available: set[str],
) -> tuple[tuple[tuple[int, ...], tuple[str, ...], int | None], ...]:
    layout = CANONICAL_DECK_LAYOUT.get(section.name)
    layout_content = layout.get("content") if layout is not None else None
    if layout_content == "all":
        layout_content = (tuple(range(len(section.content))),)
    if layout is not None and layout_content is not None:
        if len(layout_content) != count:
            raise StageError(
                "deck",
                f"canonical layout for {section.name} expects {len(layout_content)} pages; "
                f"page plan has {count}",
            )
        compatible = (
            all(index < len(section.content) for group in layout_content for index in group)
            and sorted(index for group in layout_content for index in group)
            == list(range(len(section.content)))
            and all(visual in available for group in layout["visuals"] for visual in group)
        )
        if compatible:
            groups = tuple(
                (
                    tuple(layout_content[index]),
                    tuple(layout["visuals"][index]),
                    None,
                )
                for index in range(count)
            )
            if any(not visual_ids for _, visual_ids, _ in groups):
                raise StageError("deck", f"canonical layout for {section.name} has an empty visual")
            return groups
    content_groups = _even_groups(len(section.content), count)
    visuals = tuple(v for v in section.visual_ids if v in available)
    visual_groups = _distribute(visuals, count)
    groups = tuple((content_groups[index], visual_groups[index], None) for index in range(count))
    if section.name != "references" and not any(visual_ids for _, visual_ids, _ in groups):
        raise StageError("deck", f"section {section.name} has no available visual")
    return groups


def _even_groups(total: int, count: int) -> tuple[tuple[int, ...], ...]:
    if count < 1:
        raise StageError("deck", "a section must own at least one slide")
    if total < count:
        # Empty content groups are allowed only when the section itself has no
        # content; otherwise the page plan is asking for more pages than text.
        raise StageError("deck", "a section has fewer content lines than slides")
    base, remainder = divmod(total, count)
    groups: list[tuple[int, ...]] = []
    start = 0
    for index in range(count):
        size = base + (1 if index < remainder else 0)
        groups.append(tuple(range(start, start + size)))
        start += size
    return tuple(groups)


def _distribute(items: Sequence[str], count: int) -> tuple[tuple[str, ...], ...]:
    groups: list[list[str]] = [[] for _ in range(count)]
    for index, item in enumerate(items):
        groups[index % count].append(item)
    return tuple(tuple(group) for group in groups)


def _validate_page_plan(report: DeckReport, page_plan: DeckPagePlan) -> None:
    if not isinstance(page_plan, DeckPagePlan):
        raise StageError("deck", "page_plan must be a DeckPagePlan")
    expected_toc = assign_toc_pages(page_plan.counts())
    if tuple(report.toc) != expected_toc:
        raise StageError(
            "deck",
            "report table of contents does not match the page plan; "
            "rebuild deck_numbers.json with the same page plan",
        )
    for section in report.sections:
        if section.name not in SECTION_ORDER:
            raise StageError("deck", f"report has an unknown section {section.name!r}")
        if section.title != SECTION_TITLES[section.name]:
            raise StageError(
                "deck",
                f"section {section.name} title is {section.title!r}; "
                f"expected {SECTION_TITLES[section.name]!r}",
            )
        if section.name not in CONTENT_SECTIONS:
            continue
        if not section.visual_ids:
            raise StageError("deck", f"content section {section.name} has no registered visual")


def _validate_plan_sections(slides: Sequence[SlidePlan], page_plan: Mapping[str, int]) -> None:
    counts = {name: 0 for name in SECTION_ORDER}
    visuals = {name: 0 for name in SECTION_ORDER}
    for slide in slides:
        counts[slide.section] += 1
        visuals[slide.section] += len(slide.visual_ids)
    if counts != dict(page_plan):
        raise StageError("deck", f"slide sections do not match the page plan: {counts}")
    for section in CONTENT_SECTIONS:
        if visuals[section] < 1:
            raise StageError("deck", f"content section {section} has no visual")


def build_deck(
    report: DeckReport,
    registry: VisualRegistry,
    page_plan: DeckPagePlan,
    *,
    out_dir: Path,
    repo_root: Path,
    generated_at_utc: str,
    deck_git_commit: str,
    deck_git_dirty: bool,
    uv_lock_sha256: str,
    source_report_sha256: str,
    source_report_path: str,
    source_visuals_sha256: str,
    source_visuals_path: str,
    identity: DeckIdentity,
    basename: str,
    script_lines: Mapping[str, Sequence[str]] | None = None,
    allow_dirty: bool = False,
) -> DeckBuild:
    """Render the PPTX/PDF and fail unless the deck passes every QA gate."""

    _validate_build_provenance(
        report,
        registry,
        repo_root=Path(repo_root),
        generated_at_utc=generated_at_utc,
        deck_git_commit=deck_git_commit,
        deck_git_dirty=deck_git_dirty,
        uv_lock_sha256=uv_lock_sha256,
        source_report_sha256=source_report_sha256,
        source_report_path=source_report_path,
        source_visuals_sha256=source_visuals_sha256,
        source_visuals_path=source_visuals_path,
        allow_dirty=allow_dirty,
    )
    _validate_registry_assets(registry, repo_root=Path(repo_root))
    assets = {asset.id: asset for asset in registry.assets}
    plan = build_slide_plan(report, page_plan, available_visual_ids=tuple(assets))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pptx_path = out_dir / f"{basename}.pptx"
    pdf_path = out_dir / f"{basename}.pdf"
    with tempfile.TemporaryDirectory(prefix=".deck-", dir=out_dir) as staging_name:
        staging = Path(staging_name)
        staging_pptx = staging / pptx_path.name
        _render_pptx(
            report,
            registry,
            plan,
            staging_pptx,
            repo_root=Path(repo_root),
            identity=identity,
            script_lines=script_lines,
        )
        staging_pdf = convert_to_pdf(staging_pptx, staging)
        pdf_count = read_pdf_page_count(staging_pdf)
        qa = audit_deck(
            staging_pptx,
            report=report,
            registry=registry,
            plan=plan,
            pdf_path=staging_pdf,
            pdf_page_count=pdf_count,
            identity=identity,
            script_lines=script_lines,
        )
        staging_pptx.replace(pptx_path)
        staging_pdf.replace(pdf_path)
    return DeckBuild(
        pptx_path=pptx_path,
        pdf_path=pdf_path,
        pdf_page_count=pdf_count,
        plan=plan,
        qa=qa,
        generated_at_utc=generated_at_utc,
    )


def _require_sha256(value: str, field: str) -> None:
    if not re.fullmatch(r"[0-9a-f]{64}", value or ""):
        raise StageError("deck", f"{field} must be a lowercase 64-character SHA256")


def _validate_build_provenance(
    report: DeckReport,
    registry: VisualRegistry,
    *,
    repo_root: Path,
    generated_at_utc: str,
    deck_git_commit: str,
    deck_git_dirty: bool,
    uv_lock_sha256: str,
    source_report_sha256: str,
    source_report_path: str,
    source_visuals_sha256: str,
    source_visuals_path: str,
    allow_dirty: bool = False,
) -> None:
    if report.provenance.artifact_role != "canonical":
        raise StageError("deck", "deck requires a canonical report run")
    if report.provenance.git_dirty and not allow_dirty:
        raise StageError("deck", "deck cannot use a report produced from a dirty tree")
    if deck_git_dirty and not allow_dirty:
        raise StageError("deck", "a dirty deck build cannot be canonical")
    if not deck_git_commit:
        raise StageError("deck", "deck_git_commit is required")
    if not generated_at_utc:
        raise StageError("deck", "generated_at_utc is required")
    if not uv_lock_sha256:
        raise StageError("deck", "uv_lock_sha256 is required")
    if registry.visuals_git_dirty and not allow_dirty:
        raise StageError("deck", "visual registry was produced from a dirty tree")
    if not registry.visuals_git_commit:
        raise StageError("deck", "visual registry has no visual build commit")
    if registry.source_report_run_id != report.provenance.run_id:
        raise StageError("deck", "visual registry was built from a different report run")
    if registry.source_report_git_commit != report.provenance.code_commit:
        raise StageError("deck", "visual registry was built from a different report commit")
    if registry.uv_lock_sha256 != uv_lock_sha256:
        raise StageError("deck", "visual registry uv.lock hash does not match the deck build")
    if report.provenance.uv_lock_sha256 != uv_lock_sha256:
        raise StageError("deck", "report uv.lock hash does not match the deck build")
    if not report.provenance.config_sha256:
        raise StageError("deck", "report config hash is required")
    _require_sha256(source_report_sha256, "source_report_sha256")
    _require_sha256(source_visuals_sha256, "source_visuals_sha256")
    if not source_report_path or Path(source_report_path).suffix != ".json":
        raise StageError("deck", "source_report_path must name the report JSON")
    if source_report_sha256 != registry.source_report_sha256:
        raise StageError("deck", "source report hash does not match the visual registry")
    if registry.source_report_path != source_report_path:
        raise StageError("deck", "source report path does not match the visual registry")
    if not source_visuals_path:
        raise StageError("deck", "source_visuals_path is required")
    visuals_path = Path(source_visuals_path)
    if not visuals_path.is_absolute():
        visuals_path = repo_root / visuals_path
    if visuals_path.suffix != ".json":
        raise StageError("deck", "source_visuals_path must name the visual registry JSON")
    if not visuals_path.is_file():
        raise StageError("deck", f"source visual registry is missing: {source_visuals_path}")
    if _sha256_file(visuals_path) != source_visuals_sha256:
        raise StageError("deck", "source visual registry hash does not match the build input")


def _validate_registry_assets(
    registry: VisualRegistry,
    *,
    repo_root: Path,
) -> None:
    """Reject registry shapes that would render an unusable or unsafe deck."""

    validate_visual_assets(registry, repo_root=repo_root, asset_root=repo_root)


def _render_pptx(
    report: DeckReport,
    registry: VisualRegistry,
    plan: Sequence[SlidePlan],
    path: Path,
    *,
    repo_root: Path,
    identity: DeckIdentity,
    script_lines: Mapping[str, Sequence[str]] | None = None,
) -> None:
    assets = {asset.id: asset for asset in registry.assets}
    prs = Presentation()
    prs.slide_width = Inches(PAGE_WIDTH_IN)
    prs.slide_height = Inches(PAGE_HEIGHT_IN)
    prs.core_properties.title = report.title
    prs.core_properties.subject = report.subtitle
    prs.core_properties.author = "Gait-Analysis"
    prs.core_properties.comments = "Generated from the canonical report data."
    figure_numbers = _figure_numbers(plan)
    for slide_plan in plan:
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        _paint_background(slide)
        if slide_plan.section == "cover":
            _render_cover(
                slide,
                report,
                slide_plan,
                assets,
                repo_root=repo_root,
                figure_numbers=figure_numbers,
                identity=identity,
            )
        elif slide_plan.section == "toc":
            _render_toc(slide, report, slide_plan)
        elif slide_plan.section == "closing":
            _render_closing(slide, report, slide_plan, identity=identity)
        elif slide_plan.section == "references":
            _render_references(
                slide,
                report,
                slide_plan,
                assets,
                repo_root=repo_root,
                figure_numbers=figure_numbers,
            )
        else:
            _render_standard(
                slide,
                report,
                slide_plan,
                assets,
                repo_root=repo_root,
                figure_numbers=figure_numbers,
            )
        _render_footer(slide, slide_plan, report)
        notes = _speaker_notes(report, slide_plan, assets, figure_numbers, script_lines)
        slide.notes_slide.notes_text_frame.text = notes
    prs.save(path)


def _paint_background(slide: Any) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = CANVAS
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE,
        0,
        0,
        Inches(PAGE_WIDTH_IN),
        Inches(SPACING["accent_bar_height_in"]),
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = PRIMARY
    bar.line.fill.background()
    bar.name = "accent-bar"


def _render_cover(
    slide: Any,
    report: DeckReport,
    plan: SlidePlan,
    assets: Mapping[str, VisualAsset],
    *,
    repo_root: Path,
    figure_numbers: Mapping[tuple[int, str], int],
    identity: DeckIdentity,
) -> None:
    texts = _cover_texts(report, identity)
    _add_text(
        slide,
        x=SPACING["cover_text_x_in"],
        y=SPACING["cover_kicker_y_in"],
        w=COVER_TEXT_WIDTH_IN,
        h=SPACING["cover_kicker_height_in"],
        text=texts["kicker"],
        font_pt=DECK_TYPE["cover_kicker_pt"],
        bold=True,
        color=ACCENT,
        name="kicker",
    )
    _add_text(
        slide,
        x=SPACING["cover_text_x_in"],
        y=SPACING["cover_title_y_in"],
        w=COVER_TEXT_WIDTH_IN,
        h=SPACING["cover_title_height_in"],
        text=texts["title"],
        font_pt=DECK_TYPE["cover_title_pt"],
        bold=True,
        color=PRIMARY,
        name="title",
    )
    _add_text(
        slide,
        x=SPACING["cover_text_x_in"],
        y=SPACING["cover_subtitle_y_in"],
        w=COVER_TEXT_WIDTH_IN,
        h=SPACING["cover_subtitle_height_in"],
        text=texts["subtitle"],
        font_pt=DECK_TYPE["cover_subtitle_pt"],
        bold=False,
        color=INK,
        name="subtitle",
    )
    _add_text(
        slide,
        x=SPACING["cover_text_x_in"],
        y=SPACING["cover_takeaway_y_in"],
        w=COVER_TEXT_WIDTH_IN,
        h=SPACING["cover_takeaway_height_in"],
        text=texts["takeaway"],
        font_pt=DECK_TYPE["cover_takeaway_pt"],
        bold=False,
        color=INK_MUTED,
        name="takeaway",
    )
    _add_text(
        slide,
        x=SPACING["cover_text_x_in"],
        y=SPACING["cover_presenter_y_in"],
        w=COVER_TEXT_WIDTH_IN,
        h=SPACING["cover_presenter_height_in"],
        text=texts["presenter"],
        font_pt=DECK_TYPE["cover_presenter_pt"],
        bold=False,
        color=INK_MUTED,
        name="presenter",
    )
    if plan.visual_ids:
        _place_visuals(
            slide,
            plan.visual_ids,
            assets,
            area=(
                COVER_VISUAL_LEFT_IN,
                COVER_VISUAL_TOP_IN,
                COVER_VISUAL_WIDTH_IN,
                COVER_VISUAL_HEIGHT_IN,
            ),
            repo_root=repo_root,
            figure_numbers=figure_numbers,
            page=plan.page,
        )


def _render_toc(slide: Any, report: DeckReport, plan: SlidePlan) -> None:
    _add_text(
        slide,
        x=SPACING["toc_title_x_in"],
        y=SPACING["toc_title_y_in"],
        w=SPACING["toc_title_width_in"],
        h=SPACING["toc_title_height_in"],
        text=plan.title,
        font_pt=DECK_TYPE["title_pt"],
        bold=True,
        color=PRIMARY,
        name="title",
    )
    if plan.takeaway:
        _add_text(
            slide,
            x=SPACING["toc_takeaway_x_in"],
            y=SPACING["toc_takeaway_y_in"],
            w=SPACING["toc_takeaway_width_in"],
            h=SPACING["toc_takeaway_height_in"],
            text=plan.takeaway,
            font_pt=DECK_TYPE["takeaway_pt"],
            bold=False,
            color=INK_MUTED,
            name="takeaway",
        )
    _add_text(
        slide,
        x=SPACING["toc_body_x_in"],
        y=SPACING["toc_body_y_in"],
        w=SPACING["toc_body_width_in"],
        h=SPACING["toc_body_height_in"],
        text=_toc_body(report),
        font_pt=DECK_TYPE["toc_body_pt"],
        bold=True,
        color=PRIMARY,
        name="body",
        line_spacing=1.3,
    )


def _render_closing(
    slide: Any,
    report: DeckReport,
    plan: SlidePlan,
    *,
    identity: DeckIdentity,
) -> None:
    texts = _closing_texts(plan, identity)
    _add_text(
        slide,
        x=SPACING["closing_x_in"],
        y=SPACING["closing_kicker_y_in"],
        w=SPACING["closing_width_in"],
        h=SPACING["closing_kicker_height_in"],
        text=texts["kicker"],
        font_pt=DECK_TYPE["closing_kicker_pt"],
        bold=True,
        color=ACCENT,
        name="kicker",
    )
    _add_text(
        slide,
        x=SPACING["closing_x_in"],
        y=SPACING["closing_title_y_in"],
        w=SPACING["closing_width_in"],
        h=SPACING["closing_title_height_in"],
        text=texts["title"],
        font_pt=DECK_TYPE["closing_title_pt"],
        bold=True,
        color=PRIMARY,
        name="title",
    )
    if "question" in texts:
        _add_text(
            slide,
            x=SPACING["closing_x_in"],
            y=SPACING["closing_question_y_in"],
            w=SPACING["closing_width_in"],
            h=SPACING["closing_question_height_in"],
            text=texts["question"],
            font_pt=DECK_TYPE["closing_question_pt"],
            bold=True,
            color=ACCENT,
            name="question",
        )
    if "takeaway" in texts:
        _add_text(
            slide,
            x=SPACING["closing_x_in"],
            y=SPACING["closing_takeaway_y_in"],
            w=SPACING["closing_width_in"],
            h=SPACING["closing_takeaway_height_in"],
            text=texts["takeaway"],
            font_pt=DECK_TYPE["closing_takeaway_pt"],
            bold=False,
            color=INK_MUTED,
            name="takeaway",
        )
    for name, text in texts.get("extra", {}).items():
        _add_text(
            slide,
            x=SPACING["closing_x_in"],
            y=SPACING["closing_extra_y_in"],
            w=SPACING["closing_width_in"],
            h=SPACING["closing_extra_height_in"],
            text=text,
            font_pt=DECK_TYPE["closing_extra_pt"],
            bold=False,
            color=INK,
            name=name,
        )
    _add_text(
        slide,
        x=SPACING["closing_x_in"],
        y=SPACING["closing_contact_y_in"],
        w=SPACING["closing_width_in"],
        h=SPACING["closing_contact_height_in"],
        text=texts["contact"],
        font_pt=DECK_TYPE["closing_contact_pt"],
        bold=False,
        color=INK_MUTED,
        name="contact",
    )
    _add_text(
        slide,
        x=SPACING["closing_x_in"],
        y=SPACING["closing_provenance_y_in"],
        w=SPACING["closing_width_in"],
        h=SPACING["closing_provenance_height_in"],
        text=texts["provenance"],
        font_pt=DECK_TYPE["closing_provenance_pt"],
        bold=False,
        color=INK_MUTED,
        name="provenance",
    )


def _render_references(
    slide: Any,
    report: DeckReport,
    plan: SlidePlan,
    assets: Mapping[str, VisualAsset],
    *,
    repo_root: Path,
    figure_numbers: Mapping[tuple[int, str], int],
) -> None:
    texts = _references_texts(plan)
    _add_text(
        slide,
        x=SPACING["references_title_x_in"],
        y=SPACING["references_title_y_in"],
        w=SPACING["references_title_width_in"],
        h=SPACING["references_title_height_in"],
        text=texts["title"],
        font_pt=DECK_TYPE["title_pt"],
        bold=True,
        color=PRIMARY,
        name="title",
    )
    _add_text(
        slide,
        x=SPACING["references_takeaway_x_in"],
        y=SPACING["references_takeaway_y_in"],
        w=SPACING["references_takeaway_width_in"],
        h=SPACING["references_takeaway_height_in"],
        text=texts["takeaway"],
        font_pt=DECK_TYPE["takeaway_pt"],
        bold=False,
        color=INK_MUTED,
        name="takeaway",
    )
    x_positions = (
        SPACING["references_body_left_x_in"],
        SPACING["references_body_right_x_in"],
    )
    for index, x in enumerate(x_positions):
        name = f"body:{index}"
        if name not in texts:
            continue
        _add_text(
            slide,
            x=x,
            y=SPACING["references_body_y_in"],
            w=SPACING["references_body_width_in"],
            h=SPACING["references_body_height_in"],
            text=texts[name],
            font_pt=REFERENCES_FONT_PT,
            bold=False,
            color=INK,
            name=name,
            line_spacing=0.80,
        )
    if plan.visual_ids:
        _place_visuals(
            slide,
            plan.visual_ids,
            assets,
            area=(
                REFERENCES_VISUAL_LEFT_IN,
                REFERENCES_VISUAL_TOP_IN,
                REFERENCES_VISUAL_WIDTH_IN,
                REFERENCES_VISUAL_HEIGHT_IN,
            ),
            repo_root=repo_root,
            figure_numbers=figure_numbers,
            page=plan.page,
        )


def _render_standard(
    slide: Any,
    report: DeckReport,
    plan: SlidePlan,
    assets: Mapping[str, VisualAsset],
    *,
    repo_root: Path,
    figure_numbers: Mapping[tuple[int, str], int],
) -> None:
    _add_text(
        slide,
        x=SPACING["standard_x_in"],
        y=SPACING["standard_title_y_in"],
        w=SPACING["standard_title_width_in"],
        h=SPACING["standard_title_height_in"],
        text=plan.title,
        font_pt=DECK_TYPE["title_pt"],
        bold=True,
        color=PRIMARY,
        name="title",
    )
    if plan.backup:
        _add_text(
            slide,
            x=SPACING["standard_backup_x_in"],
            y=SPACING["standard_backup_y_in"],
            w=SPACING["standard_backup_width_in"],
            h=SPACING["standard_backup_height_in"],
            text="備用",
            font_pt=DECK_TYPE["backup_tag_pt"],
            bold=True,
            color=ACCENT,
            name="backup-tag",
            align=PP_ALIGN.RIGHT,
        )
    if plan.takeaway:
        accent = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(SPACING["standard_takeaway_rule_x_in"]),
            Inches(SPACING["standard_takeaway_rule_y_in"]),
            Inches(SPACING["standard_takeaway_rule_width_in"]),
            Inches(SPACING["standard_takeaway_rule_height_in"]),
        )
        accent.fill.solid()
        accent.fill.fore_color.rgb = ACCENT
        accent.line.fill.background()
        accent.name = "takeaway-rule"
        _add_text(
            slide,
            x=SPACING["standard_takeaway_x_in"],
            y=SPACING["standard_takeaway_y_in"],
            w=SPACING["standard_takeaway_width_in"],
            h=SPACING["standard_takeaway_height_in"],
            text=plan.takeaway,
            font_pt=DECK_TYPE["takeaway_pt"],
            bold=True,
            color=ACCENT,
            name="takeaway",
        )
    body = list(plan.content)
    if len(plan.visual_ids) >= 2:
        if body:
            _add_bullets(
                slide,
                body,
                x=SPACING["standard_x_in"],
                y=PAIR_BODY_TOP_IN,
                w=PAIR_BODY_WIDTH_IN,
                h=PAIR_BODY_HEIGHT_IN,
                name="body",
                font_pt=PAIR_BODY_FONT_PT,
                line_spacing=PAIR_BODY_LINE_SPACING,
            )
        _place_visuals(
            slide,
            plan.visual_ids,
            assets,
            area=(
                PAIR_VISUAL_LEFT_IN,
                PAIR_VISUAL_TOP_IN,
                PAIR_VISUAL_WIDTH_IN,
                PAIR_VISUAL_BOTTOM_IN - PAIR_VISUAL_TOP_IN,
            ),
            repo_root=repo_root,
            figure_numbers=figure_numbers,
            page=plan.page,
        )
    else:
        body_w = _body_width(body, height_in=STANDARD_BOTTOM_IN - STANDARD_TOP_IN)
        if body:
            _add_bullets(
                slide,
                body,
                x=SPACING["standard_x_in"],
                y=STANDARD_TOP_IN,
                w=body_w,
                h=STANDARD_BOTTOM_IN - STANDARD_TOP_IN,
            )
        visual_x = SPACING["standard_x_in"] + body_w + SPACING["standard_body_visual_gap_in"]
        _place_visuals(
            slide,
            plan.visual_ids,
            assets,
            area=(
                visual_x,
                STANDARD_TOP_IN,
                (PAGE_WIDTH_IN - SPACING["standard_x_in"]) - visual_x,
                STANDARD_BOTTOM_IN - STANDARD_TOP_IN,
            ),
            repo_root=repo_root,
            figure_numbers=figure_numbers,
            page=plan.page,
        )


def _body_width(lines: Sequence[str], *, height_in: float) -> float:
    """Pick the narrowest body column that fits the available height."""

    for width in STANDARD_BODY_WIDTHS:
        total = 0.0
        for line in lines:
            count = _estimate_lines(
                f"• {line}",
                font_pt=DECK_TYPE["body_pt"],
                width_in=width - SPACING["bullet_text_inset_in"],
            )
            total += count * DECK_TYPE["body_pt"] * 1.2 * 0.86 / 72 + 2 / 72
        if total <= height_in:
            return width
    return STANDARD_BODY_WIDTHS[0]


def _place_visuals(
    slide: Any,
    visual_ids: Sequence[str],
    assets: Mapping[str, VisualAsset],
    *,
    area: tuple[float, float, float, float],
    repo_root: Path,
    figure_numbers: Mapping[tuple[int, str], int],
    page: int,
) -> None:
    x, y, width, height = area
    count = len(visual_ids)
    if count == 0:
        return
    columns = 1 if count == 1 else count
    cell_w = (width - PAIR_GAP_IN * (columns - 1)) / columns
    caption_heights = []
    for visual_id in visual_ids:
        asset = assets.get(visual_id)
        if asset is None:
            raise StageError("deck", f"slide {page} references unknown visual {visual_id}")
        caption_heights.append(
            _caption_height(
                _visual_meta(asset, figure_numbers[(page, visual_id)]),
                width_in=cell_w - 2 * SLIDE_CONTENT_PADDING_IN,
            )
        )
    caption_h = max(caption_heights)
    image_h = max(SPACING["min_visual_image_height_in"], height - caption_h)
    for index, visual_id in enumerate(visual_ids):
        asset = assets.get(visual_id)
        if asset is None:
            raise StageError("deck", f"slide {page} references unknown visual {visual_id}")
        if asset.width_px <= 0 or asset.height_px <= 0:
            raise StageError("deck", f"visual {asset.id} has non-positive dimensions")
        path = Path(asset.path)
        if not path.is_absolute():
            path = (Path(repo_root) / path).resolve()
        if not path.is_file():
            raise StageError("deck", f"visual {asset.id} file not found: {path}")
        cell_x = x + index * (cell_w + PAIR_GAP_IN)
        aspect = asset.width_px / asset.height_px
        draw_w = min(cell_w, image_h * aspect)
        draw_h = draw_w / aspect
        draw_x = cell_x + (cell_w - draw_w) / 2
        picture = slide.shapes.add_picture(
            str(path),
            Inches(draw_x),
            Inches(y),
            width=Inches(draw_w),
            height=Inches(draw_h),
        )
        picture.name = f"visual:{asset.id}"
        picture._element.nvPicPr.cNvPr.set("descr", asset.alt_text)
        picture._element.nvPicPr.cNvPr.set("title", asset.caption)
        _add_text(
            slide,
            x=cell_x,
            y=y + draw_h + SPACING["caption_gap_in"],
            w=cell_w,
            h=caption_h,
            text=_visual_meta(asset, figure_numbers[(page, visual_id)]),
            font_pt=CAPTION_FONT_PT,
            bold=False,
            color=INK_MUTED,
            name=f"visual-meta:{asset.id}",
            line_spacing=1.0,
        )


def _render_footer(slide: Any, plan: SlidePlan, report: DeckReport) -> None:
    _add_text(
        slide,
        x=SPACING["footer_x_in"],
        y=SPACING["footer_y_in"],
        w=SPACING["footer_width_in"],
        h=SPACING["footer_height_in"],
        text=_footer_text(),
        font_pt=DECK_TYPE["footer_pt"],
        bold=False,
        color=INK_MUTED,
        name="footer",
    )
    _add_text(
        slide,
        x=SPACING["page_number_x_in"],
        y=SPACING["page_number_y_in"],
        w=SPACING["page_number_width_in"],
        h=SPACING["page_number_height_in"],
        text=str(plan.page),
        font_pt=DECK_TYPE["footer_pt"],
        bold=True,
        color=PRIMARY,
        name="page-number",
        align=PP_ALIGN.RIGHT,
    )


def _cover_texts(report: DeckReport, identity: DeckIdentity) -> dict[str, str]:
    return {
        "kicker": "期末報告",
        "title": report.title,
        "subtitle": report.subtitle,
        "takeaway": report.thesis,
        "presenter": f"{identity.presenter}｜{identity.presentation_date}",
    }


def _toc_body(report: DeckReport) -> str:
    return "\n".join(f"{entry.title}    {entry.start_page}" for entry in report.toc)


def _closing_texts(plan: SlidePlan, identity: DeckIdentity) -> dict[str, Any]:
    content = tuple(plan.content)
    first = content[0] if content else "謝謝；問題與討論。"
    question = first.split("；", 1)[1] if "；" in first else first
    texts: dict[str, Any] = {
        "kicker": "問題與討論",
        "title": "謝謝",
        "question": question,
        "contact": f"聯絡：{identity.contact_url}",
        "provenance": "完整來源與檔案雜湊見簡報中繼資料清單",
        "extra": {},
    }
    if len(content) > 1:
        texts["takeaway"] = content[1]
    for index, line in enumerate(content[2:], start=2):
        texts["extra"][f"closing-line:{index}"] = line
    return texts


def _references_texts(plan: SlidePlan) -> dict[str, str]:
    texts = {"title": plan.title}
    if plan.takeaway:
        texts["takeaway"] = plan.takeaway
    # Balance columns by estimated rendered lines (column width 4.14in usable),
    # not by entry count — early entries are much longer than late ones.
    groups: list[list[str]] = [[], []]
    heights = [0, 0]
    for ref in plan.content:
        lines = _estimate_lines(
            ref,
            font_pt=REFERENCES_FONT_PT,
            width_in=SPACING["references_column_width_in"],
        )
        index = heights.index(min(heights))
        groups[index].append(ref)
        heights[index] += lines
    for index, group in enumerate(groups):
        if group:
            texts[f"body:{index}"] = "\n".join(group)
    return texts


def _short_source(source: str) -> str:
    path, marker, fragment = source.partition("#")
    if Path(path).name == "deck_numbers.json":
        return f"deck{marker}{fragment}"
    if fragment:
        return f"{marker}{fragment}"
    return Path(path).name


def _visual_meta(asset: VisualAsset, figure_number: int) -> str:
    # 中繼資料依語意分行：第一行只放圖說，第二行放樣本數／單位／來源（或
    # 示意標記／單位／來源），避免渲染後的圖說在「單位」或「模型數」等詞
    # 中間斷行。
    lines = [f"圖 {figure_number} ｜ {asset.caption}"]
    if asset.type == DATA_CHART_TYPE and asset.n is not None and asset.units:
        count_label = asset.count_label or "樣本數"
        lines.append(
            f"{count_label} {asset.n}；單位：{display_unit(asset.units)} ｜ "
            f"來源：{figure_source(asset.path)}"
        )
        return "\n".join(lines)
    detail: list[str] = []
    if asset.synthetic or asset.type == "synthetic_pose":
        detail.append("示意圖（非參與者資料）")
    if asset.units:
        detail.append(f"單位：{display_unit(asset.units)}")
    if detail:
        lines.append(" ｜ ".join(detail))
    lines.append(f"來源：{figure_source(asset.path)}")
    return "\n".join(lines)


CAPTION_FONT_PT = DECK_TYPE["caption_pt"]


def _caption_height(text: str, *, width_in: float) -> float:
    lines = _estimate_lines(text, font_pt=CAPTION_FONT_PT, width_in=max(0.1, width_in))
    return max(CAPTION_HEIGHT_IN, lines * CAPTION_FONT_PT * 1.2 / 72 + 0.06)


def _footer_text() -> str:
    return "來源：可重現的彙總報告資料"


def _figure_numbers(plan: Sequence[SlidePlan]) -> dict[tuple[int, str], int]:
    numbers: dict[tuple[int, str], int] = {}
    counter = 0
    for slide in plan:
        for visual_id in slide.visual_ids:
            counter += 1
            numbers[(slide.page, visual_id)] = counter
    return numbers


def _expected_shape_texts(
    report: DeckReport,
    plan: SlidePlan,
    assets: Mapping[str, VisualAsset],
    figure_numbers: Mapping[tuple[int, str], int],
    identity: DeckIdentity,
) -> dict[str, str]:
    if plan.section == "cover":
        texts = _cover_texts(report, identity)
    elif plan.section == "toc":
        texts = {"title": plan.title}
        if plan.takeaway:
            texts["takeaway"] = plan.takeaway
        texts["body"] = _toc_body(report)
    elif plan.section == "closing":
        closing = _closing_texts(plan, identity)
        texts = {
            key: value
            for key, value in closing.items()
            if key != "extra" and isinstance(value, str)
        }
        texts.update(closing["extra"])
    elif plan.section == "references":
        texts = _references_texts(plan)
    else:
        texts = {"title": plan.title}
        if plan.backup:
            texts["backup-tag"] = "備用"
        if plan.takeaway:
            texts["takeaway"] = plan.takeaway
        if plan.content:
            texts["body"] = "\n".join(f"• {line}" for line in plan.content)
    texts["footer"] = _footer_text()
    texts["page-number"] = str(plan.page)
    for visual_id in plan.visual_ids:
        asset = assets.get(visual_id)
        if asset is None:
            continue
        texts[f"visual-meta:{visual_id}"] = _visual_meta(
            asset, figure_numbers[(plan.page, visual_id)]
        )
    return texts


def _add_text(
    slide: Any,
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    font_pt: int,
    bold: bool,
    color: RGBColor,
    name: str,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    line_spacing: float = 1.15,
) -> Any:
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    shape.name = name
    frame = shape.text_frame
    frame.word_wrap = True
    frame.auto_size = None
    frame.vertical_anchor = MSO_ANCHOR.TOP
    frame.margin_left = Inches(SLIDE_CONTENT_PADDING_IN)
    frame.margin_right = Inches(SLIDE_CONTENT_PADDING_IN)
    frame.margin_top = Inches(SPACING["text_frame_margin_vertical_in"])
    frame.margin_bottom = Inches(SPACING["text_frame_margin_vertical_in"])
    lines = text.split("\n")
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.line_spacing = line_spacing
        paragraph.space_after = Pt(0)
        run = paragraph.add_run()
        run.text = line
        _style_run(run, font_pt=font_pt, bold=bold, color=color)
    return shape


def _add_bullets(
    slide: Any,
    lines: Sequence[str],
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    name: str = "body",
    font_pt: int = DECK_TYPE["body_pt"],
    line_spacing: float = 0.86,
) -> None:
    shape = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    shape.name = name
    frame = shape.text_frame
    frame.word_wrap = True
    frame.auto_size = None
    frame.vertical_anchor = MSO_ANCHOR.TOP
    frame.margin_left = Inches(SLIDE_CONTENT_PADDING_IN)
    frame.margin_right = Inches(SLIDE_CONTENT_PADDING_IN)
    frame.margin_top = Inches(SPACING["text_frame_margin_vertical_in"])
    frame.margin_bottom = Inches(SPACING["text_frame_margin_vertical_in"])
    for index, line in enumerate(lines):
        paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        paragraph.level = 0
        paragraph.space_after = Pt(2)
        paragraph.line_spacing = line_spacing
        run = paragraph.add_run()
        run.text = f"• {line}"
        _style_run(run, font_pt=font_pt, bold=False, color=INK)


def _style_run(run: Any, *, font_pt: int, bold: bool, color: RGBColor) -> None:
    run.font.name = FONT_NAME
    run.font.size = Pt(font_pt)
    run.font.bold = bold
    run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    east_asian = rpr.find(qn("a:ea"))
    if east_asian is None:
        east_asian = rpr.makeelement(qn("a:ea"), {})
        rpr.append(east_asian)
    east_asian.set("typeface", FONT_NAME)


def _split_even(items: Sequence[str], count: int) -> tuple[tuple[str, ...], ...]:
    base, remainder = divmod(len(items), count)
    groups: list[tuple[str, ...]] = []
    start = 0
    for index in range(count):
        size = base + (1 if index < remainder else 0)
        groups.append(tuple(items[start : start + size]))
        start += size
    return tuple(groups)


def _script_section_lines(
    report: DeckReport,
    section: str,
    script_lines: Mapping[str, Sequence[str]] | None = None,
) -> tuple[str, ...]:
    """Return the full spoken script for a section from the generator seam."""

    lines = script_lines if script_lines is not None else script_section_lines(report)
    return tuple(lines.get(section, ()))


def _speaker_notes(
    report: DeckReport,
    plan: SlidePlan,
    assets: Mapping[str, VisualAsset] | None = None,
    figure_numbers: Mapping[tuple[int, str], int] | None = None,
    script_lines: Mapping[str, Sequence[str]] | None = None,
) -> str:
    lines = [f"第 {plan.page} 頁｜{SECTION_TITLES.get(plan.section, plan.section)}"]
    if plan.backup:
        lines.append("備用頁：只在被問到時使用。")
    if plan.takeaway:
        lines.append(f"重點：{plan.takeaway}")
    spoken = _script_section_lines(report, plan.section, script_lines)
    if spoken:
        lines.append("逐字講稿：")
        lines.extend(spoken)
        lines.append("回答完後，用一句話接回剛才的主線。")
    body = list(plan.content)
    if body:
        lines.append("正文：")
        lines.extend(f"- {line}" for line in body)
    section = next((item for item in report.sections if item.name == plan.section), None)
    if section is not None:
        lines.append("章節來源：")
        for ref in section.sources:
            lines.append(f"- {ref.artifact} run_id={ref.run_id} field={ref.field_path or '(root)'}")
    if assets and plan.visual_ids:
        figures = figure_numbers or _figure_numbers((plan,))
        lines.append("視覺來源：")
        for visual_id in plan.visual_ids:
            asset = assets.get(visual_id)
            if asset is None:
                continue
            figure_number = figures[(plan.page, visual_id)]
            n_text = str(asset.n) if asset.n is not None else "—"
            units = display_unit(asset.units) if asset.units else "—"
            lines.append(
                f"- 圖 {figure_number} {asset.id} n={n_text} 單位={units} "
                f"來源={_short_source(asset.source)} sha256={asset.sha256[:12]}"
            )
            if asset.takeaway:
                lines.append(f"- {asset.id} 重點：{asset.takeaway}")
    keys = list(_number_keys_on_slide(report, plan))
    for key in _transport_keys_on_slide(report, plan):
        if key not in keys:
            keys.append(key)
    lines.append("數字來源（彙總報告資料）：")
    if keys:
        for key in keys:
            record = report.numbers[key]
            source = record.source
            lines.append(
                f"- {key} = {format_number(record)} — {source.artifact} "
                f"run_id={source.run_id} field={source.field_path} "
                f"sha256={source.sha256[:12] if source.sha256 else 'N/A'}"
            )
    else:
        lines.append(f"- 本頁無數值；文字來自彙總報告章節，run_id={report.provenance.run_id}。")
    lines.append(
        "投影片與視覺皆來自彙總報告資料。所有百分比與信賴區間以同一份彙總報告資料為唯一來源。"
    )
    return "\n".join(lines)


def _transport_keys_on_slide(report: DeckReport, plan: SlidePlan) -> tuple[str, ...]:
    text = " ".join([plan.takeaway or "", *plan.content])
    if "transport" not in text.lower() and "跨相機" not in text:
        return ()
    return tuple(
        key for key in (*TRANSPORT_KEYS, "transport_t2_target_retained") if key in report.numbers
    )


def _number_keys_on_slide(report: DeckReport, plan: SlidePlan) -> tuple[str, ...]:
    section = next((item for item in report.sections if item.name == plan.section), None)
    if section is None:
        return ()
    lines = tuple(plan.content)
    keys: list[str] = []
    for key in section.number_keys:
        record = report.numbers.get(key)
        if record is None:
            continue
        try:
            rendered = format_number(record)
        except StageError:
            continue
        if any(_rendered_matches(rendered, line) for line in lines):
            keys.append(key)
    return tuple(dict.fromkeys(keys))


def _tokens(text: str) -> tuple[str, ...]:
    return tuple(NUMBER_RE.findall(text))


def _rendered_matches(rendered: str, text: str) -> bool:
    if not rendered:
        return False
    pattern = rf"(?<![A-Za-z0-9_.]){re.escape(rendered)}(?![A-Za-z0-9_.])"
    return re.search(pattern, text) is not None


def audit_deck(
    pptx_path: Path,
    *,
    report: DeckReport,
    registry: VisualRegistry,
    plan: Sequence[SlidePlan],
    pdf_path: Path | None = None,
    pdf_page_count: int | None = None,
    identity: DeckIdentity = DEFAULT_IDENTITY,
    script_lines: Mapping[str, Sequence[str]] | None = None,
) -> tuple[QaCheck, ...]:
    """Open the rendered deck and enforce page, text, visual, and number gates."""

    prs = Presentation(Path(pptx_path))
    slides = list(prs.slides)
    checks: list[QaCheck] = []
    total = len(plan)
    if pdf_path is None:
        raise StageError("deck", "audit_deck requires the rendered PDF")
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise StageError("deck", f"rendered PDF is missing: {pdf_path}")

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append(QaCheck(name=name, ok=ok, detail=detail))

    record(
        "page-count",
        len(slides) == total and MIN_DECK_PAGES <= total <= MAX_DECK_PAGES,
        f"pptx={len(slides)} plan={total} allowed={MIN_DECK_PAGES}-{MAX_DECK_PAGES}",
    )
    actual_pdf = pdf_page_count if pdf_page_count is not None else read_pdf_page_count(pdf_path)
    record(
        "pdf-page-count",
        actual_pdf == len(slides),
        f"pdf={actual_pdf} pptx={len(slides)}",
    )
    page_texts = read_pdf_page_texts(pdf_path)
    pdf_sections_ok, pdf_sections_detail = audit_pdf_sections(
        page_texts, report, plan, registry=registry
    )
    record("pdf-sections", pdf_sections_ok, pdf_sections_detail)

    titles_ok = True
    title_detail: list[str] = []
    for index, (slide, slide_plan) in enumerate(zip(slides, plan, strict=False), start=1):
        actual = _shape_text(slide, "title")
        if slide_plan.section == "cover":
            expected = report.title
        elif slide_plan.section == "closing":
            expected = "謝謝"
        else:
            expected = SECTION_TITLES[slide_plan.section]
        if actual != expected:
            titles_ok = False
            title_detail.append(f"p{index}: {actual!r} != {expected!r}")
    record("section-titles", titles_ok, "; ".join(title_detail) or "all titles match")

    toc_ok, toc_detail = _audit_toc(slides, report, plan)
    record("toc", toc_ok, toc_detail)

    figure_numbers = _figure_numbers(plan)
    text_ok, text_detail = _audit_shape_text(
        slides, report, registry, plan, figure_numbers, identity
    )
    record("shape-text", text_ok, text_detail)

    typography_ok, typography_detail = _audit_typography(slides, plan)
    record("typography", typography_ok, typography_detail)

    placeholders = _find_placeholders(slides)
    record("placeholder", not placeholders, "; ".join(placeholders) or "no placeholders")

    overflow = _find_overflow(slides)
    record("overflow", not overflow, "; ".join(overflow) or "no estimated overflow")

    empty = _find_empty_text_frames(slides)
    record("empty-text", not empty, "; ".join(empty) or "no empty text frames")

    visual_ok, visual_detail = _audit_visuals(slides, registry, plan, figure_numbers)
    record("visuals", visual_ok, visual_detail)

    area_ok, area_detail = _audit_visual_area(slides, registry, plan, prs)
    record("visual-area", area_ok, area_detail)

    number_ok, number_detail = _audit_numbers(
        slides, report, registry, plan, figure_numbers, identity
    )
    record("number-audit", number_ok, number_detail)

    notes_ok, notes_detail = _audit_notes(
        slides,
        report,
        plan,
        registry,
        figure_numbers,
        script_lines,
    )
    record("speaker-notes", notes_ok, notes_detail)

    failed = [check for check in checks if not check.ok]
    if failed:
        details = " | ".join(f"{check.name}: {check.detail}" for check in failed)
        raise StageError("deck", f"deck QA failed: {details}")
    return tuple(checks)


def _shape_text(slide: Any, name: str) -> str | None:
    for shape in slide.shapes:
        if shape.name == name and shape.has_text_frame:
            return shape.text_frame.text
    return None


def audit_pdf_sections(
    page_texts: Sequence[str],
    report: DeckReport,
    plan: Sequence[SlidePlan],
    *,
    registry: VisualRegistry | None = None,
) -> tuple[bool, str]:
    """Check that each PDF page carries the title, takeaway, and body.

    A figure caption can sit in a separate column between two wrapped lines of
    the body column. When the visual registry is available, contiguous caption
    text is stripped from the squashed page text so that extraction order
    cannot hide a body line that is present in the rendered PDF.
    """

    if len(page_texts) != len(plan):
        return False, f"pdf text has {len(page_texts)} pages, plan has {len(plan)}"
    assets = {asset.id: asset for asset in registry.assets} if registry is not None else {}
    figure_numbers = _figure_numbers(plan)
    problems: list[str] = []
    for slide in plan:
        if slide.section == "cover":
            expected = report.title
        elif slide.section == "closing":
            expected = "謝謝"
        else:
            expected = slide.title
        text = page_texts[slide.page - 1]
        squashed = _squash_text(text)
        if _squash_text(expected) not in squashed:
            problems.append(f"p{slide.page} missing title {expected!r}")
        if (
            slide.takeaway
            and slide.section not in {"cover", "toc", "closing"}
            and _squash_text(slide.takeaway) not in squashed
        ):
            problems.append(f"p{slide.page} missing takeaway")
        for visual_id in slide.visual_ids:
            asset = assets.get(visual_id)
            if asset is None:
                continue
            meta = _visual_meta(asset, figure_numbers[(slide.page, visual_id)])
            text = _strip_wrapped_caption(text, meta)
            squashed = _squash_text(text)
        if slide.content and slide.section not in {"cover", "toc", "closing", "references"}:
            for label, expected_line in (("first", slide.content[0]), ("last", slide.content[-1])):
                squashed_line = _squash_text(expected_line)
                if len(squashed_line) >= 6 and squashed_line not in squashed:
                    problems.append(f"p{slide.page} missing {label} body line")
    toc_index = next((slide.page for slide in plan if slide.section == "toc"), None)
    if toc_index is not None:
        toc_text = _squash_text(page_texts[toc_index - 1])
        for entry in report.toc:
            if _squash_text(entry.title) not in toc_text:
                problems.append(f"toc page missing {entry.title!r}")
            if _squash_text(entry.title) + str(entry.start_page) not in toc_text:
                problems.append(f"toc page has wrong page for {entry.title!r}")
    return not problems, "; ".join(problems) or "every PDF page matches the plan"


def _squash_text(text: str) -> str:
    return "".join(text.split())


def _strip_wrapped_caption(text: str, caption: str) -> str:
    """剝除圖說文字，即使 PDF 擷取把它斷行並與正文排在同一行。"""

    target = _squash_text(caption)
    if not target:
        return text
    collected = ""
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        newline = "\n" if line.endswith("\n") else ""
        body = line[:-1] if newline else line
        if newline and body.endswith("\r"):
            body = body[:-1]
        if collected != target:
            for index, char in enumerate(body):
                if index and not char.isspace() and not body[index - 1].isspace():
                    continue
                candidate = _squash_text(body[index:])
                if candidate and target.startswith(collected + candidate):
                    collected += candidate
                    body = body[:index].rstrip()
                    break
        out_lines.append(body + newline)
    return "".join(out_lines)


def _audit_toc(
    slides: Sequence[Any],
    report: DeckReport,
    plan: Sequence[SlidePlan],
) -> tuple[bool, str]:
    if len(slides) < 2:
        return False, "deck has no table-of-contents slide"
    text = _slide_text(slides[1])
    problems: list[str] = []
    starts = {
        name: next((slide.page for slide in plan if slide.section == name), None)
        for name in CONTENT_SECTIONS
    }
    for entry in report.toc:
        actual_start = starts.get(entry.section)
        if actual_start != entry.start_page:
            problems.append(f"{entry.section}: toc={entry.start_page} actual={actual_start}")
        pattern = re.compile(re.escape(entry.title) + r"\s+" + str(entry.start_page) + r"(?:\D|$)")
        if not pattern.search(text):
            problems.append(f"toc slide missing {entry.title} {entry.start_page}")
    if len(report.toc) != len(TOC_GROUPS):
        problems.append(f"toc has {len(report.toc)} entries, expected {len(TOC_GROUPS)}")
    return not problems, "; ".join(problems) or "toc entries match slide starts"


def _find_placeholders(slides: Sequence[Any]) -> list[str]:
    problems: list[str] = []
    for index, slide in enumerate(slides, start=1):
        for shape in slide.shapes:
            if _is_textbox(shape):
                match = PLACEHOLDER_RE.search(shape.text_frame.text)
                if match:
                    problems.append(f"p{index} {shape.name}: {match.group(0)!r}")
        if slide.has_notes_slide:
            match = PLACEHOLDER_RE.search(slide.notes_slide.notes_text_frame.text)
            if match:
                problems.append(f"p{index} notes: {match.group(0)!r}")
    return problems


def _find_overflow(slides: Sequence[Any]) -> list[str]:
    problems: list[str] = []
    for index, slide in enumerate(slides, start=1):
        for shape in slide.shapes:
            if (
                shape.shape_type == MSO_SHAPE_TYPE.PICTURE or _is_textbox(shape)
            ) and _outside_slide(shape):
                problems.append(f"p{index} {shape.name}: outside the slide")
                continue
            if not _is_textbox(shape) or not shape.text_frame.text.strip():
                continue
            if _text_frame_overflows(shape):
                problems.append(f"p{index} {shape.name}: {_short(shape.text_frame.text)}")
    return problems


def _outside_slide(shape: Any, *, tolerance_in: float = 0.02) -> bool:
    left = _emu_to_in(shape.left)
    top = _emu_to_in(shape.top)
    right = left + _emu_to_in(shape.width)
    bottom = top + _emu_to_in(shape.height)
    return (
        left < -tolerance_in
        or top < -tolerance_in
        or right > PAGE_WIDTH_IN + tolerance_in
        or bottom > PAGE_HEIGHT_IN + tolerance_in
    )


def _text_frame_overflows(shape: Any) -> bool:
    frame = shape.text_frame
    width = _emu_to_in(shape.width) - _emu_to_in(frame.margin_left) - _emu_to_in(frame.margin_right)
    height = (
        _emu_to_in(shape.height) - _emu_to_in(frame.margin_top) - _emu_to_in(frame.margin_bottom)
    )
    if width <= 0.1 or height <= 0.05:
        return True
    total = 0.0
    for paragraph in frame.paragraphs:
        text = "".join(run.text for run in paragraph.runs)
        if not text:
            continue
        font_pt = _paragraph_font_pt(paragraph)
        spacing = paragraph.line_spacing if isinstance(paragraph.line_spacing, float) else 1.15
        lines = _estimate_lines(text, font_pt=font_pt, width_in=width)
        total += lines * font_pt * 1.2 * spacing / 72
        after = paragraph.space_after
        if after is not None:
            total += after.pt / 72
    return total > height + 0.04


def _paragraph_font_pt(paragraph: Any) -> float:
    for run in paragraph.runs:
        if run.font.size is not None:
            return float(run.font.size.pt)
    return 18.0


def _estimate_lines(text: str, *, font_pt: float, width_in: float) -> int:
    usable_pt = max(1.0, width_in * 72)
    lines = 1
    width = 0.0
    for char in text:
        if char == "\n":
            lines += 1
            width = 0.0
            continue
        factor = 1.0 if unicodedata.east_asian_width(char) in {"W", "F"} else LATIN_WIDTH_FACTOR
        char_width = font_pt * factor
        if width + char_width > usable_pt:
            lines += 1
            width = char_width
        else:
            width += char_width
    return lines


def _find_empty_text_frames(slides: Sequence[Any]) -> list[str]:
    problems: list[str] = []
    for index, slide in enumerate(slides, start=1):
        for shape in slide.shapes:
            if _is_textbox(shape) and not shape.text_frame.text.strip():
                problems.append(f"p{index} {shape.name}")
    return problems


def _audit_shape_text(
    slides: Sequence[Any],
    report: DeckReport,
    registry: VisualRegistry,
    plan: Sequence[SlidePlan],
    figure_numbers: Mapping[tuple[int, str], int],
    identity: DeckIdentity,
) -> tuple[bool, str]:
    assets = {asset.id: asset for asset in registry.assets}
    problems: list[str] = []
    for index, (slide, slide_plan) in enumerate(zip(slides, plan, strict=False), start=1):
        expected = _expected_shape_texts(report, slide_plan, assets, figure_numbers, identity)
        textboxes = [shape for shape in slide.shapes if _is_textbox(shape)]
        actual_names = {shape.name for shape in textboxes}
        for name, text in expected.items():
            matches = [shape for shape in textboxes if shape.name == name]
            if not matches:
                problems.append(f"p{index} missing shape {name}")
                continue
            if len(matches) > 1:
                problems.append(f"p{index} duplicate shape {name}")
            actual = matches[0].text_frame.text
            if actual != text:
                problems.append(f"p{index} {name}: text does not match the report")
        extra = sorted(actual_names - set(expected))
        if extra:
            problems.append(f"p{index} unexpected text shapes: {', '.join(extra)}")
    return not problems, "; ".join(problems) or "all shape text matches the report"


def _audit_typography(
    slides: Sequence[Any],
    plan: Sequence[SlidePlan],
) -> tuple[bool, str]:
    problems: list[str] = []
    for index, (slide, slide_plan) in enumerate(zip(slides, plan, strict=False), start=1):
        for shape in slide.shapes:
            if not _is_textbox(shape) or not shape.text_frame.text.strip():
                continue
            sizes = [
                _paragraph_font_pt(paragraph)
                for paragraph in shape.text_frame.paragraphs
                if paragraph.runs
            ]
            if not sizes:
                continue
            smallest = min(sizes)
            if shape.name == "title" and smallest < DECK_TYPE["title_min_pt"]:
                problems.append(
                    f"p{index} title font {smallest:g}pt is below {DECK_TYPE['title_min_pt']}pt"
                )
            elif shape.name.startswith("body"):
                minimum = (
                    REFERENCES_MIN_FONT_PT
                    if slide_plan.section == "references"
                    else DECK_TYPE["body_min_pt"]
                )
                if smallest < minimum:
                    problems.append(
                        f"p{index} {shape.name} font {smallest:g}pt is below {minimum}pt"
                    )
            elif (
                shape.name in {"footer", "provenance"} or shape.name.startswith("visual-meta")
            ) and smallest < DECK_TYPE["footnote_min_pt"]:
                problems.append(
                    f"p{index} {shape.name} font {smallest:g}pt is below "
                    f"{DECK_TYPE['footnote_min_pt']}pt"
                )
    return not problems, "; ".join(problems) or "title, body, and footnote sizes meet the spec"


def _audit_visuals(
    slides: Sequence[Any],
    registry: VisualRegistry,
    plan: Sequence[SlidePlan],
    figure_numbers: Mapping[tuple[int, str], int],
) -> tuple[bool, str]:
    assets = {asset.id: asset for asset in registry.assets}
    problems: list[str] = []
    used: set[str] = set()
    by_section: dict[str, int] = {}
    for index, (slide, slide_plan) in enumerate(zip(slides, plan, strict=False), start=1):
        section = slide_plan.section
        pictures = [shape for shape in slide.shapes if shape.shape_type == MSO_SHAPE_TYPE.PICTURE]
        by_section[section] = by_section.get(section, 0) + len(pictures)
        expected_ids = list(slide_plan.visual_ids)
        actual_ids = [
            picture.name.split(":", 1)[1]
            for picture in pictures
            if picture.name.startswith("visual:")
        ]
        if actual_ids != expected_ids:
            problems.append(f"p{index} pictures {actual_ids} do not match plan {expected_ids}")
        for picture in pictures:
            name = picture.name
            visual_id = name.split(":", 1)[1] if name.startswith("visual:") else None
            if visual_id is None or visual_id not in assets:
                problems.append(f"p{index} unknown picture {name!r}")
                continue
            used.add(visual_id)
            asset = assets[visual_id]
            alt = picture._element.nvPicPr.cNvPr.get("descr") or ""
            if not alt.strip():
                problems.append(f"p{index} {visual_id}: empty alt text")
            elif alt != asset.alt_text:
                problems.append(f"p{index} {visual_id}: alt text does not match registry")
            meta = _shape_text(slide, f"visual-meta:{asset.id}") or ""
            expected_meta = _visual_meta(asset, figure_numbers[(slide_plan.page, visual_id)])
            if meta != expected_meta:
                problems.append(f"p{index} {visual_id}: metadata does not match registry")
    for section in CONTENT_SECTIONS:
        if by_section.get(section, 0) < 1:
            problems.append(f"content section {section} has no visual")
    missing = sorted(set(assets) - used)
    if missing:
        problems.append(f"registry visuals not used: {', '.join(missing)}")
    return not problems, "; ".join(problems) or f"used {len(used)} registered visuals"


def _audit_visual_area(
    slides: Sequence[Any],
    registry: VisualRegistry,
    plan: Sequence[SlidePlan],
    prs: Any,
) -> tuple[bool, str]:
    assets = {asset.id: asset for asset in registry.assets}
    slide_area = float(prs.slide_width) * float(prs.slide_height)
    problems: list[str] = []
    checked = 0
    for index, (slide, slide_plan) in enumerate(zip(slides, plan, strict=False), start=1):
        data_ids = [
            visual_id
            for visual_id in slide_plan.visual_ids
            if assets.get(visual_id) is not None and assets[visual_id].type == DATA_CHART_TYPE
        ]
        if not data_ids:
            continue
        checked += 1
        areas: dict[str, float] = {}
        picture_area = 0.0
        picture_count = 0
        for picture in slide.shapes:
            if picture.shape_type != MSO_SHAPE_TYPE.PICTURE:
                continue
            name = picture.name
            if not name.startswith("visual:"):
                continue
            picture_count += 1
            area = float(picture.width) * float(picture.height)
            picture_area += area
            visual_id = name.split(":", 1)[1]
            if visual_id in data_ids:
                areas[visual_id] = area
        total_ratio = picture_area / slide_area
        if total_ratio < MIN_DATA_VISUAL_AREA - 1e-6:
            problems.append(f"p{index} visual area {total_ratio:.1%} < 40%")
        per_chart_floor = max(0.15, MIN_DATA_VISUAL_AREA / max(1, picture_count))
        for visual_id in data_ids:
            chart_area = areas.get(visual_id, 0.0)
            chart_ratio = chart_area / slide_area
            if chart_ratio < per_chart_floor - 1e-6:
                problems.append(
                    f"p{index} {visual_id} area {chart_ratio:.1%} < {per_chart_floor:.1%}"
                )
            if picture_area and chart_area / picture_area < 0.25:
                problems.append(f"p{index} {visual_id} is under 25% of the visual area")
    return (
        not problems,
        "; ".join(problems) or f"{checked} data pages meet the 40% visual-area floor",
    )


def _allowed_number_tokens(
    report: DeckReport,
    registry: VisualRegistry,
    slide_plan: SlidePlan,
    figure_numbers: Mapping[tuple[int, str], int],
    identity: DeckIdentity,
) -> set[str]:
    """Numbers this slide may show, derived from canonical provenance."""

    chunks: list[str] = [
        str(slide_plan.page),
        slide_plan.title,
        slide_plan.takeaway or "",
        *slide_plan.content,
    ]
    if slide_plan.section == "cover":
        chunks.extend((report.title, report.subtitle, report.thesis))
        chunks.extend((identity.presenter, identity.presentation_date, identity.contact_url))
    elif slide_plan.section == "toc":
        for entry in report.toc:
            chunks.extend((entry.title, str(entry.start_page)))
    elif slide_plan.section == "closing":
        chunks.extend((identity.presenter, identity.contact_url))
    assets = {asset.id: asset for asset in registry.assets}
    for visual_id in slide_plan.visual_ids:
        asset = assets.get(visual_id)
        if asset is None:
            continue
        chunks.extend(
            part
            for part in (
                asset.caption,
                asset.source,
                asset.alt_text,
                asset.units,
                display_unit(asset.units) if asset.units else None,
                asset.takeaway,
                str(asset.n) if asset.n is not None else None,
                str(figure_numbers[(slide_plan.page, visual_id)]),
            )
            if part
        )
    for key in _number_keys_on_slide(report, slide_plan):
        try:
            chunks.append(format_number(report.numbers[key]))
        except StageError:
            continue
    return {token for chunk in chunks for token in _tokens(chunk)}


def _audit_numbers(
    slides: Sequence[Any],
    report: DeckReport,
    registry: VisualRegistry,
    plan: Sequence[SlidePlan],
    figure_numbers: Mapping[tuple[int, str], int],
    identity: DeckIdentity,
) -> tuple[bool, str]:
    problems: list[str] = []
    for index, (slide, slide_plan) in enumerate(zip(slides, plan, strict=False), start=1):
        allowed = _allowed_number_tokens(report, registry, slide_plan, figure_numbers, identity)
        actual = _tokens(_slide_text(slide))
        unknown = sorted(set(actual) - allowed, key=lambda token: (len(token), token))
        if unknown:
            problems.append(f"p{index} unknown numbers: {', '.join(unknown)}")
    return not problems, "; ".join(problems) or "slide numbers are all on their own slide"


def _audit_notes(
    slides: Sequence[Any],
    report: DeckReport,
    plan: Sequence[SlidePlan],
    registry: VisualRegistry,
    figure_numbers: Mapping[tuple[int, str], int],
    script_lines: Mapping[str, Sequence[str]] | None = None,
) -> tuple[bool, str]:
    assets = {asset.id: asset for asset in registry.assets}
    problems: list[str] = []
    for index, (slide, slide_plan) in enumerate(zip(slides, plan, strict=False), start=1):
        notes = slide.notes_slide.notes_text_frame.text if slide.has_notes_slide else ""
        expected = _speaker_notes(report, slide_plan, assets, figure_numbers, script_lines)
        if notes != expected:
            problems.append(f"p{index} speaker notes do not match the generated source")
        if "數字來源" not in notes or "run_id=" not in notes:
            problems.append(f"p{index} speaker notes have no number source")
        if "逐字講稿：" not in notes:
            problems.append(f"p{index} speaker notes have no verbatim script")
        if "回答完後，用一句話接回剛才的主線。" not in notes:
            problems.append(f"p{index} speaker notes have no interruption recovery line")
        for spoken in _script_section_lines(report, slide_plan.section, script_lines):
            if spoken not in notes:
                problems.append(
                    f"p{index} speaker notes are missing script line: {_short(spoken, 24)}"
                )
                break
        keys = list(_number_keys_on_slide(report, slide_plan))
        for key in _transport_keys_on_slide(report, slide_plan):
            if key not in keys:
                keys.append(key)
        for key in keys:
            if f"- {key} =" not in notes:
                problems.append(f"p{index} notes missing number source for {key}")
        if slide_plan.backup and ("備用" not in notes or "只在被問到時使用" not in notes):
            problems.append(f"p{index} backup notes are not marked as backup-only")
    return not problems, "; ".join(problems) or "speaker notes cite sources"


def _is_textbox(shape: Any) -> bool:
    return bool(shape.has_text_frame) and shape.shape_type == MSO_SHAPE_TYPE.TEXT_BOX


def _slide_text(slide: Any) -> str:
    return "\n".join(shape.text_frame.text for shape in slide.shapes if _is_textbox(shape))


def _short(value: str, limit: int = 48) -> str:
    text = " ".join(value.split())
    return text if len(text) <= limit else f"{text[:limit]}…"


def _emu_to_in(value: Any) -> float:
    return float(value) / 914400.0


def _png_size(path: Path) -> tuple[int, int]:
    try:
        header = path.read_bytes()[:24]
    except OSError as exc:
        raise StageError("deck", f"cannot read {path}: {exc}") from exc
    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise StageError("deck", f"visual is not a PNG: {path}")
    width, height = struct.unpack(">II", header[16:24])
    return int(width), int(height)


def convert_to_pdf(pptx_path: Path, out_dir: Path) -> Path:
    """Convert the rendered deck with LibreOffice and return the PDF path."""

    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        raise StageError("deck", "LibreOffice (soffice) is required to render the PDF")
    pptx_path = Path(pptx_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    expected = out_dir / f"{pptx_path.stem}.pdf"
    with tempfile.TemporaryDirectory(prefix="gait-deck-lo-") as profile:
        try:
            completed = subprocess.run(
                [
                    soffice,
                    f"-env:UserInstallation=file://{profile}",
                    "--headless",
                    "--convert-to",
                    "pdf",
                    "--outdir",
                    str(out_dir),
                    str(pptx_path),
                ],
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise StageError("deck", f"LibreOffice PDF conversion failed: {exc}") from exc
    if completed.returncode != 0 or not expected.is_file():
        detail = (completed.stderr or completed.stdout or "").strip()
        raise StageError(
            "deck",
            f"LibreOffice PDF conversion failed for {pptx_path.name}: "
            f"{detail or 'no PDF produced'}",
        )
    if expected.stat().st_size < 10_000:
        raise StageError("deck", f"rendered PDF is suspiciously small: {expected}")
    return expected


def read_pdf_page_count(path: Path) -> int:
    """Read a PDF page count with ``pdfinfo`` (poppler)."""

    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo is None:
        raise StageError("deck", "pdfinfo is required to verify the PDF page count")
    try:
        completed = subprocess.run(
            [pdfinfo, str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise StageError("deck", f"pdfinfo failed for {path}: {exc}") from exc
    if completed.returncode != 0:
        raise StageError("deck", f"pdfinfo failed for {path}: {completed.stderr.strip()}")
    match = re.search(r"^Pages:\s+(\d+)\s*$", completed.stdout, re.MULTILINE)
    if match is None:
        raise StageError("deck", f"pdfinfo did not report a page count for {path}")
    return int(match.group(1))


def read_pdf_page_texts(path: Path) -> tuple[str, ...]:
    """Extract one text block per PDF page with ``pdftotext`` (poppler)."""

    pdftotext = shutil.which("pdftotext")
    if pdftotext is None:
        raise StageError("deck", "pdftotext is required to verify PDF sections")
    try:
        completed = subprocess.run(
            [pdftotext, "-enc", "UTF-8", "-layout", str(path), "-"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise StageError("deck", f"pdftotext failed for {path}: {exc}") from exc
    if completed.returncode != 0:
        raise StageError("deck", f"pdftotext failed for {path}: {completed.stderr.strip()}")
    pages = completed.stdout.split("\f")
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    if not pages:
        raise StageError("deck", f"pdftotext returned no page text for {path}")
    return tuple(pages)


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
    )


def deck_manifest_notes(build: DeckBuild) -> dict[str, Any]:
    """JSON-safe run notes for the deck manifest."""

    return {
        "stage": "deck",
        "schema_version": DECK_SCHEMA_VERSION,
        "generated_at_utc": build.generated_at_utc,
        "slide_count": len(build.plan),
        "pdf_page_count": build.pdf_page_count,
        "toc": [
            {"section": slide.section, "page": slide.page}
            for slide in build.plan[1:]
            if slide.section in CONTENT_SECTIONS
            and all(previous.section != slide.section for previous in build.plan[: slide.page - 1])
        ],
        "slides": [
            {
                "page": slide.page,
                "section": slide.section,
                "title": slide.title,
                "visual_ids": list(slide.visual_ids),
                "takeaway": slide.takeaway,
            }
            for slide in build.plan
        ],
        "qa": [{"name": check.name, "ok": check.ok, "detail": check.detail} for check in build.qa],
    }
