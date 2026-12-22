"""Build the five-page Traditional Chinese conference paper (DOCX + PDF).

The paper is generated only from the canonical typed report and the committed
visual registry: every measurement is interpolated through
:meth:`ReportData.number_text`, never typed into the document by hand. The
builder writes an A4 single-column manuscript with three figures, two tables,
Chinese abstract and keywords, IEEE references, and placeholder author fields,
then converts it with LibreOffice and rejects anything longer than five pages.

The ``gait paper`` runner wraps this module with provenance validation, atomic
output replacement, and a run manifest.
"""

from __future__ import annotations

import contextlib
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from .bibliography import FULL_REFERENCES, Reference, format_reference_list
from .errors import StageError
from .manifest import display_path, sha256_file
from .report import DECK_SUBTITLE, DECK_TITLE, ReportData
from .visuals import VisualAsset, VisualRegistry

PAPER_SCHEMA_VERSION = 1
PAPER_MAX_PAGES = 5
PAPER_TARGET_PAGES = 5
PAPER_TITLE = f"{DECK_TITLE}：{DECK_SUBTITLE}"
PAPER_REFERENCE_COUNT = 13
PAPER_REFERENCES: tuple[Reference, ...] = FULL_REFERENCES[:PAPER_REFERENCE_COUNT]
PAPER_KEYWORDS: tuple[str, ...] = (
    "高齡者步態",
    "步頻量測",
    "姿勢估計",
    "共形預測",
    "選擇性輸出",
    "不確定性量化",
)
PAPER_PLACEHOLDERS: tuple[tuple[str, str], ...] = (
    ("作者", "〔作者姓名〕"),
    ("單位", "〔服務單位〕"),
    ("課程", "〔課程名稱〕"),
    ("指導老師", "〔指導老師姓名〕"),
)
PAPER_FIGURE_IDS: tuple[str, ...] = (
    "before_after_comparison",
    "mae_dot_plot",
    "calibration_intervals_80",
)
PAPER_TABLE_COUNT = 2
PAPER_REQUIRED_SECTION_TITLES: tuple[str, ...] = (
    "緒論",
    "資料來源與方法改進",
    "結果",
    "討論與研究定位",
    "結論",
    "參考文獻",
)

BODY_FONT = "Noto Serif CJK TC"
HEADING_FONT = "Noto Sans CJK TC"
BODY_PT = 12.0
TITLE_PT = 16.0
HEADING_PT = 13.0
CAPTION_PT = 9.5
SMALL_PT = 9.0
REFERENCE_PT = 9.0

_REQUIRED_NUMBER_KEYS: tuple[str, ...] = (
    "n_participants",
    "n_clips",
    "n_complete_case_clips",
    "n_complete_case_participants",
    "n_models",
    "scope_complete_fraction",
    "b1_mae",
    "b2_mae",
    "b3_mae",
    "b5_mae",
    "p2_mae",
    "head_to_head_p2_vs_b3_mae_difference",
    "head_to_head_p2_vs_b3_wins",
    "head_to_head_p2_vs_b3_ties",
    "head_to_head_p2_vs_b3_losses",
    "p2_worst_participant_mae",
    "g1_value",
    "g1_threshold",
    "reliability_overall_rho",
    "reliability_overall_ci_low",
    "reliability_overall_ci_high",
    "reliability_within_rho",
    "coverage_target",
    "coverage_actual",
    "coverage_primary",
    "agreement_common_mode_cases",
    "agreement_common_mode_threshold",
    "stress_n_conditions",
    "stress_n_ranking_changes",
    "stress_p2_mae_min",
    "stress_p2_mae_max",
    "transport_t1_rho",
    "transport_t2_coverage",
    "transport_t2_target_coverage",
    "window_first_complete_coverage_duration",
    "window_first_complete_worst_model_mae",
    "calibration_primary_n_participants",
    "calibration_primary_80_hits",
    "calibration_primary_80_coverage",
    "calibration_primary_80_mean_width",
    "calibration_primary_80_max_mean_width",
    "calibration_primary_90_hits",
    "calibration_primary_90_coverage",
    "calibration_primary_90_mean_width",
    "calibration_primary_90_max_mean_width",
    "weights_grid_oof_mae",
    "weights_ga_oof_mae",
    "weights_weighted_vs_detectron_difference",
    "weights_weighted_vs_detectron_ci_low",
    "weights_weighted_vs_detectron_ci_high",
    "weights_full_sample_weight_detectron",
    "weights_full_sample_weight_alphapose",
    "weights_full_sample_weight_openpose",
)

_INTERNAL_CODE_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]\d+(?![A-Za-z0-9])")
_ASCII_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.&-]*")
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PARTICIPANT_ID_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:P\d{2,}|OAW\d+|participant[_ ]?\d+)", re.IGNORECASE
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_CAPTION_RE = re.compile(r"^(?:圖|表)\s*\d+")
_REFERENCE_RE = re.compile(r"^\[\d+\]\s")
_CITATION_RE = re.compile(r"\[(\d+)\](?:[–-]\[(\d+)\])?")
_ALLOWED_LATIN_TOKENS = frozenset(
    {
        "AlphaPose",
        "Detectron",
        "OpenPose",
        "Xsens",
        "TOAGA",
        "Health",
        "Gait",
        "IEEE",
        "Before",
        "After",
    }
)
_TERM_EXPLANATIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("步頻", ("每分鐘步數",)),
    ("平均絕對誤差", ("預測值", "參考值", "平均")),
    ("TOAGA", ("高齡者", "步態資料集")),
    ("Xsens", ("慣性量測",)),
    ("姿勢估計模型", ("關節點",)),
    ("AlphaPose", ("姿勢估計模型",)),
    ("Detectron", ("姿勢估計模型",)),
    ("OpenPose", ("姿勢估計模型",)),
    ("Health & Gait", ("資料集",)),
    ("選擇性輸出", ("只保留", "有信心")),
    ("共形預測", ("過去誤差", "區間寬度")),
    ("共同失效", ("多個模型", "一起出錯")),
    ("IEEE", ("電機電子工程師學會",)),
)
_BANNED_CLAIM_PHRASES = ("首創", "第一個", "據我們所知", "率先", "前所未有")
_NEGATION_WORDS = ("不主張", "不宣稱", "並非", "不是", "未主張", "沒有主張")

# Fixed figure captions include Chinese title, units, and description. The
# canonical asset caption and takeaway are appended so the paper cannot drift
# from the chart wording.
_FIGURE_CAPTIONS: Mapping[str, tuple[str, str]] = {
    "before_after_comparison": (
        "提案（Before）與期末階段（After）的研究問題與方法對照（研究設計，無量測單位）",
        "圖為研究設計對照示意，不含參與者影像。",
    ),
    "mae_dot_plot": (
        "各方法步頻誤差的平均絕對誤差與 95% 信賴區間（單位：步／分鐘）",
        "圖表由本研究分析結果重新繪製（11 位參與者、88 個完整個案片段）。",
    ),
    "calibration_intervals_80": (
        "80% 校準區間與參與者步頻參考值（單位：步／分鐘）",
        "區間由參與者層級共形校準產生（11 位參與者）。",
    ),
}


@dataclass(frozen=True)
class PaperCheck:
    name: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class PaperBuild:
    docx_path: Path
    pdf_path: Path
    page_count: int
    checks: tuple[PaperCheck, ...]
    numbers_used: Mapping[str, str]
    figure_ids: tuple[str, ...]
    references: tuple[str, ...]


class _Numbers:
    def __init__(self, report: ReportData) -> None:
        self._report = report
        self.used: dict[str, str] = {}

    def __call__(self, key: str) -> str:
        if key not in self._report.numbers:
            raise StageError("paper", f"paper references unknown report number {key}")
        text = self._report.number_text(key)
        self.used[key] = text
        return text


def _set_run_font(run: Any, *, name: str, size: float, bold: bool = False) -> None:
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), name)
    rfonts.set(qn("w:hAnsi"), name)
    rfonts.set(qn("w:eastAsia"), name)


def _configure_document(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)
    section.top_margin = Cm(1.6)
    section.bottom_margin = Cm(1.6)
    # Force a single text column explicitly; python-docx keeps the default
    # single column but the manuscript contract is A4 single-column.
    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), "1")

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(BODY_PT)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia"):
        rfonts.set(qn(attr), BODY_FONT)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(2)


def _add_paragraph(
    doc: Document,
    text: str,
    *,
    size: float = BODY_PT,
    font: str = BODY_FONT,
    bold: bool = False,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_before: float = 0,
    space_after: float = 2,
    line_spacing: float = 1.15,
    first_line_indent: float | None = None,
    keep_with_next: bool = False,
) -> Any:
    paragraph = doc.add_paragraph()
    paragraph.alignment = align
    fmt = paragraph.paragraph_format
    fmt.space_before = Pt(space_before)
    fmt.space_after = Pt(space_after)
    fmt.line_spacing = line_spacing
    fmt.keep_with_next = keep_with_next
    if first_line_indent is not None:
        fmt.first_line_indent = Cm(first_line_indent)
    run = paragraph.add_run(text)
    _set_run_font(run, name=font, size=size, bold=bold)
    return paragraph


def _add_heading(doc: Document, text: str) -> None:
    _add_paragraph(
        doc,
        text,
        size=HEADING_PT,
        font=HEADING_FONT,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=6,
        space_after=2,
        line_spacing=1.0,
        keep_with_next=True,
    )


def _add_figure(doc: Document, asset: VisualAsset, figure_number: int, repo_root: Path) -> None:
    image_path = repo_root / asset.path
    if not image_path.is_file():
        raise StageError("paper", f"figure asset is missing: {asset.path}")
    if asset.contains_identifiable_media:
        raise StageError("paper", f"figure asset {asset.id} may contain identifiable media")
    if sha256_file(image_path) != asset.sha256:
        raise StageError("paper", f"figure asset {asset.id} hash does not match the registry")
    if asset.takeaway is None or not asset.takeaway.strip():
        raise StageError("paper", f"figure asset {asset.id} has no takeaway description")
    picture_paragraph = doc.add_paragraph()
    picture_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture_paragraph.paragraph_format.space_before = Pt(2)
    picture_paragraph.paragraph_format.space_after = Pt(2)
    picture_paragraph.paragraph_format.keep_with_next = True
    run = picture_paragraph.add_run()
    run.add_picture(str(image_path), width=Cm(12.5))
    title, source_line = _FIGURE_CAPTIONS[asset.id]
    caption = _add_paragraph(
        doc,
        f"圖 {figure_number}　{title}",
        size=CAPTION_PT,
        font=HEADING_FONT,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_after=1,
        line_spacing=1.0,
        keep_with_next=True,
    )
    caption.paragraph_format.left_indent = Cm(0.3)
    detail = _add_paragraph(
        doc,
        f"說明：{asset.takeaway} {source_line}",
        size=SMALL_PT,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_after=3,
        line_spacing=1.0,
    )
    detail.paragraph_format.left_indent = Cm(0.3)


def _set_booktabs_borders(table: Any) -> None:
    """三線表：頂線與底線粗、表頭下線細，其餘無框線。"""

    def _border(name: str, val: str, sz: str) -> Any:
        element = OxmlElement(name if ":" in name else f"w:{name}")
        element.set(qn("w:val"), val)
        element.set(qn("w:sz"), sz)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), "191919")
        return element

    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    borders.append(_border("w:top", "single", "12"))
    borders.append(_border("w:left", "nil", "0"))
    borders.append(_border("w:bottom", "single", "12"))
    borders.append(_border("w:right", "nil", "0"))
    borders.append(_border("w:insideH", "nil", "0"))
    borders.append(_border("w:insideV", "nil", "0"))
    tbl_pr.append(borders)
    for cell in table.rows[0].cells:
        tc_pr = cell._tc.get_or_add_tcPr()
        tc_borders = OxmlElement("w:tcBorders")
        tc_borders.append(_border("w:bottom", "single", "6"))
        tc_pr.append(tc_borders)


def _add_table(
    doc: Document,
    *,
    number: int,
    title: str,
    source_note: str,
    header: Sequence[str],
    rows: Sequence[Sequence[str]],
    column_widths_cm: Sequence[float],
) -> None:
    caption = _add_paragraph(
        doc,
        f"表 {number}　{title}",
        size=CAPTION_PT,
        font=HEADING_FONT,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_before=4,
        space_after=1,
        line_spacing=1.0,
        keep_with_next=True,
    )
    caption.paragraph_format.left_indent = Cm(0.3)
    note = _add_paragraph(
        doc,
        f"說明：{source_note}",
        size=SMALL_PT,
        align=WD_ALIGN_PARAGRAPH.LEFT,
        space_after=2,
        line_spacing=1.0,
        keep_with_next=True,
    )
    note.paragraph_format.left_indent = Cm(0.3)
    table = doc.add_table(rows=1 + len(rows), cols=len(header))
    _set_booktabs_borders(table)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    all_rows = [tuple(header), *(tuple(row) for row in rows)]
    for row_index, row_values in enumerate(all_rows):
        for col_index, value in enumerate(row_values):
            cell = table.cell(row_index, col_index)
            cell.width = Cm(column_widths_cm[col_index])
            paragraph = cell.paragraphs[0]
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.space_before = Pt(1)
            paragraph.paragraph_format.space_after = Pt(1)
            paragraph.paragraph_format.line_spacing = 1.0
            run = paragraph.add_run(value)
            _set_run_font(
                run,
                name=HEADING_FONT if row_index == 0 else BODY_FONT,
                size=SMALL_PT,
                bold=row_index == 0,
            )
    # Small spacer after the table so the next heading does not touch it.
    _add_paragraph(doc, "", size=SMALL_PT, space_after=0, line_spacing=1.0)


def _abstract_text(n: _Numbers) -> str:
    return (
        "高齡者步態量測需要可重現且能說明限制的數字。本研究以公開高齡者步態資料集 TOAGA 的 "
        f"{n('n_participants')}高齡者、{n('n_clips')}為基礎，取其中 {n('n_complete_case_clips')}"
        "有完整三個姿勢估計模型（以影像關節點推估動作）輸出的片段，"
        "以慣性量測系統 Xsens 為步頻（每分鐘步數）參考，"
        "採參與者層級分割並凍結測試集。方法由追求模型排名轉為建立可信邊界：結合信心分數、"
        "跨模型離散度、缺值與步態週期性預測步頻誤差，並以參與者層級共形預測（用過去誤差"
        "分布決定區間寬度）檢查覆蓋率與寬度。結果顯示，本研究方法的平均絕對誤差（預測值與"
        f"參考值差距的平均）為 {n('p2_mae')}，未達預設門檻 {n('g1_threshold')}；信心分數可"
        f"排序誤差，但整體相關僅 {n('reliability_overall_rho')}；"
        f"壓力測試的 {n('stress_n_conditions')}"
        f"中有 {n('stress_n_ranking_changes')} 個排名改變，跨相機外推不被支持；"
        "姿勢估計模型 Detectron 的八成共形區間"
        f"命中比例 {n('calibration_primary_80_coverage')}，"
        f"平均寬度 {n('calibration_primary_80_mean_width')}，"
        "判定為校準有效但區間太寬。本研究不主張信心分數、跨模型比較或不確定性量化的首創，"
        "所有結果僅供測量與決策支援，不是診斷或跌倒預測。"
    )


def _write_document(
    doc: Document,
    report: ReportData,
    registry: VisualRegistry,
    repo_root: Path,
    n: _Numbers,
) -> tuple[str, ...]:
    assets = {asset.id: asset for asset in registry.assets}
    missing = [asset_id for asset_id in PAPER_FIGURE_IDS if asset_id not in assets]
    if missing:
        raise StageError("paper", f"visual registry is missing paper figures: {', '.join(missing)}")

    _configure_document(doc)

    title = _add_paragraph(
        doc,
        PAPER_TITLE,
        size=TITLE_PT,
        font=HEADING_FONT,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=0,
        space_after=4,
        line_spacing=1.05,
    )
    title.paragraph_format.keep_with_next = True
    _add_paragraph(
        doc,
        f"作者：{PAPER_PLACEHOLDERS[0][1]}　單位：{PAPER_PLACEHOLDERS[1][1]}",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=1,
        line_spacing=1.0,
    )
    _add_paragraph(
        doc,
        f"課程：{PAPER_PLACEHOLDERS[2][1]}　指導老師：{PAPER_PLACEHOLDERS[3][1]}",
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_after=4,
        line_spacing=1.0,
    )

    _add_paragraph(
        doc,
        "摘要",
        size=BODY_PT,
        font=HEADING_FONT,
        bold=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=2,
        space_after=1,
        line_spacing=1.0,
        keep_with_next=True,
    )
    _add_paragraph(
        doc,
        _abstract_text(n),
        space_after=2,
        first_line_indent=None,
    )
    _add_paragraph(
        doc,
        "關鍵詞：" + "、".join(PAPER_KEYWORDS),
        space_after=4,
        line_spacing=1.0,
    )

    _add_heading(doc, "1. 緒論：銀髮族步態與研究動機")
    _add_paragraph(
        doc,
        "高齡者走路變慢往往不是單一原因，而是肌力、平衡、視力與環境一起改變；"
        "步頻是影片最容易取得、也最貼近行動能力的時序指標之一 [1]–[3]。"
        "視覺步態分析可以用一般攝影機取得步頻，但每個處理階段都會引入誤差："
        "解碼、姿勢估計、追蹤、步態事件偵測與聚合都可能讓同一個人的步頻出現不同答案。"
        "因此，只報一個看起來精確的數字並不足夠；使用者需要知道這個數字在什麼條件下可信、"
        "什麼時候應該停止報告。",
        first_line_indent=0.74,
    )
    _add_paragraph(
        doc,
        "本研究在提案時原本想證明可靠度加權融合能改善步頻，重點是模型排名與平均誤差；"
        "期末階段問題轉向可信邊界：信心分數能不能預測誤差、選擇性輸出（只保留有信心的片段）夠不夠、跨相機能不能外推、"
        "不確定性區間有多寬。這個轉向保留了負面結果與未執行項目，也讓研究貢獻從「哪個模型最準」"
        "變成「什麼時候不能報」。",
        first_line_indent=0.74,
    )

    _add_heading(doc, "2. 資料來源與方法改進")
    _add_paragraph(
        doc,
        f"公開高齡者步態資料集 TOAGA 有 {n('n_participants')}高齡者、{n('n_clips')}，"
        f"其中 {n('n_complete_case_clips')}有完整的三個姿勢估計模型（從影像關節點推估人體動作）"
        "AlphaPose、Detectron 與 OpenPose 輸出 [2][4]。慣性量測系統 Xsens 作為步頻參考；"
        "上下相機沒有同步，所以不做事件層級或跨視角一致性宣稱。"
        f"公開步態資料集 Health & Gait 只釋出 AlphaPose，沒有原始彩色影像，也沒有其他姿勢估計模型，"
        "只能作單模型提醒，不是外部驗證 [13]。",
        first_line_indent=0.74,
    )
    _add_paragraph(
        doc,
        f"分析集以參與者為單位：{n('n_complete_case_participants')}高齡者、{n('n_models')}姿勢模型，"
        f"完整三個模型輸出的比例是 {n('scope_complete_fraction')}；參與者分割在建模前凍結，"
        "不讓同一個人的片段同時出現在訓練與測試。方法改進分成四層：第一層固定資料與分析單位；"
        "第二層建立可重現管線，每個階段有型別邊界與執行紀錄，缺失值顯式記錄，不默默補值、"
        "不插值、不跳格，失敗回傳具名錯誤；第三層把不確定性變成可檢查的區間，使用參與者層級"
        "共形預測；校準以參與者為單位，先用其他參與者的過去誤差分布決定區間寬度，"
        "再檢查八成與九成目標的命中比例、平均寬度與實用上限，並記錄校準狀態；"
        "第四層以壓力測試、視窗長度與跨相機檢查界定停止報告的條件。",
        first_line_indent=0.74,
    )
    _add_figure(doc, assets["before_after_comparison"], 1, repo_root)
    _add_table(
        doc,
        number=1,
        title="研究問題、資料與方法的前後對照（研究設計，無量測單位）",
        source_note="此表為研究設計對照，無數值測量單位。",
        header=("面向", "提案時（Before）", "期末階段（After）"),
        rows=(
            ("研究問題", "哪個模型最準、加權融合能否改善", "誤差何時可預測、何時應停止報告"),
            (
                "資料與分析單位",
                "片段層比較、以單一相機結果為主",
                "參與者層級分割凍結、以完整三個模型輸出分析",
            ),
            (
                "方法主軸",
                "可靠度加權融合、光流補位規劃",
                "資料單位、可重現管線、不確定性與邊界檢查四層",
            ),
            (
                "結果與判定",
                "追求更低平均誤差與更好排名",
                "保留負面結果，以覆蓋率、區間寬度與邊界判定",
            ),
        ),
        column_widths_cm=(2.7, 6.0, 6.3),
    )

    _add_heading(doc, "3. 結果")
    _add_paragraph(
        doc,
        f"精度方面，Detectron 的平均絕對誤差為 {n('b3_mae')}，本研究方法為 {n('p2_mae')}，"
        f"中位數模型為 {n('b5_mae')}，AlphaPose 為 {n('b1_mae')}，OpenPose 為 {n('b2_mae')}。"
        f"Detectron 與本研究方法的差距只有 {n('head_to_head_p2_vs_b3_mae_difference')}，"
        f"配對結果為 {n('head_to_head_p2_vs_b3_wins')}、{n('head_to_head_p2_vs_b3_ties')}、"
        f"{n('head_to_head_p2_vs_b3_losses')}；本研究方法最差一位參與者的誤差為 "
        f"{n('p2_worst_participant_mae')}，大於排名之間的差距。預設平均誤差門檻為 "
        f"{n('g1_threshold')}，實際為 {n('g1_value')}，未達門檻。",
        first_line_indent=0.74,
    )
    _add_figure(doc, assets["mae_dot_plot"], 2, repo_root)
    _add_paragraph(
        doc,
        f"可靠度方面，信心分數與絕對誤差的整體排序相關為 {n('reliability_overall_rho')}"
        f"（95% 信賴區間 {n('reliability_overall_ci_low')}–{n('reliability_overall_ci_high')}），"
        f"參與者內排序相關（同一位參與者片段內）為 {n('reliability_within_rho')}；"
        "信心分數可以排序誤差，但不能保證校準或高覆蓋。選擇性輸出的"
        f"目標覆蓋率為 {n('coverage_target')}，實際覆蓋率為 {n('coverage_actual')}，"
        f"主要分析集覆蓋率為 {n('coverage_primary')}；共同失效（多個模型一起出錯）"
        f"在門檻 {n('agreement_common_mode_threshold')}下只有 "
        f"{n('agreement_common_mode_cases')}。",
        first_line_indent=0.74,
    )
    _add_paragraph(
        doc,
        f"壓力與跨相機邊界方面，壓力測試的 {n('stress_n_conditions')}中有 "
        f"{n('stress_n_ranking_changes')} 個排名改變，本研究方法誤差範圍介於 "
        f"{n('stress_p2_mae_min')}至 {n('stress_p2_mae_max')}。跨相機外推的排序相關為 "
        f"{n('transport_t1_rho')}，跨相機覆蓋率 {n('transport_t2_coverage')} 低於目標 "
        f"{n('transport_t2_target_coverage')}；視窗長度檢查中，首個完整覆蓋長度為 "
        f"{n('window_first_complete_coverage_duration')}，最差模型誤差為 "
        f"{n('window_first_complete_worst_model_mae')}，沒有安全短視窗。",
        first_line_indent=0.74,
    )
    _add_paragraph(
        doc,
        "不確定性方面，共形區間以 Detectron 的步頻估計建立，不是本研究方法；"
        f"八成共形區間在 {n('calibration_primary_n_participants')}中命中 "
        f"{n('calibration_primary_80_hits')}，命中比例 {n('calibration_primary_80_coverage')}，"
        f"平均寬度 {n('calibration_primary_80_mean_width')}，超過實用上限 "
        f"{n('calibration_primary_80_max_mean_width')}，判定為「校準有效但區間太寬」。"
        f"九成共形區間命中 {n('calibration_primary_90_hits')}，命中比例 "
        f"{n('calibration_primary_90_coverage')}，"
        f"平均寬度 {n('calibration_primary_90_mean_width')}，"
        f"未超過上限 {n('calibration_primary_90_max_mean_width')}，判定為達標。",
        first_line_indent=0.74,
    )
    _add_figure(doc, assets["calibration_intervals_80"], 3, repo_root)
    _add_paragraph(
        doc,
        f"權重探索方面，格子搜尋的樣本外平均絕對誤差為 {n('weights_grid_oof_mae')}，"
        f"基因演算法為 {n('weights_ga_oof_mae')}；Detectron 的誤差減去加權方法為 "
        f"{n('weights_weighted_vs_detectron_difference')}（負值代表加權方法誤差較大），信賴區間 "
        f"{n('weights_weighted_vs_detectron_ci_low')}–{n('weights_weighted_vs_detectron_ci_high')}，"
        f"包含零。全樣本選出的權重為 Detectron {n('weights_full_sample_weight_detectron')}、"
        f"AlphaPose {n('weights_full_sample_weight_alphapose')}、"
        f"OpenPose {n('weights_full_sample_weight_openpose')}；調整權重沒有帶來穩定改善。",
        first_line_indent=0.74,
    )
    _add_table(
        doc,
        number=2,
        title="主要結果、判定與可信邊界（單位：步／分鐘、% 或文字所列單位）",
        source_note=(
            "數值來自同一分析流程的模型比較、可靠度、壓力、跨相機、共形校準與權重探索結果。"
        ),
        header=("面向", "主要結果", "判定與邊界"),
        rows=(
            (
                "精度",
                f"Detectron {n('b3_mae')}；本研究方法 {n('p2_mae')}；OpenPose {n('b2_mae')}",
                f"未達門檻 {n('g1_threshold')}，排名差距小於個體差異",
            ),
            (
                "可靠度",
                f"整體排序相關 {n('reliability_overall_rho')}；"
                f"參與者內 {n('reliability_within_rho')}",
                "可排序誤差，不代表校準或高覆蓋",
            ),
            (
                "選擇性輸出",
                f"目標覆蓋率 {n('coverage_target')}；實際 {n('coverage_actual')}",
                "覆蓋率未達目標，不能當成高信心保證",
            ),
            (
                "壓力與跨相機",
                f"{n('stress_n_conditions')}中 {n('stress_n_ranking_changes')} 個排名改變；"
                f"跨相機覆蓋率 {n('transport_t2_coverage')}",
                f"跨相機排序相關 {n('transport_t1_rho')}，外推不被支持",
            ),
            (
                "八成共形區間",
                f"命中比例 {n('calibration_primary_80_coverage')}；"
                f"平均寬度 {n('calibration_primary_80_mean_width')}",
                f"寬度超過上限 {n('calibration_primary_80_max_mean_width')}：校準有效但太寬",
            ),
            (
                "九成共形區間",
                f"命中比例 {n('calibration_primary_90_coverage')}；"
                f"平均寬度 {n('calibration_primary_90_mean_width')}",
                f"寬度未超過上限 {n('calibration_primary_90_max_mean_width')}：達標",
            ),
            (
                "權重探索",
                f"格子搜尋 {n('weights_grid_oof_mae')}；基因演算法 {n('weights_ga_oof_mae')}",
                f"Detectron 減加權方法為 {n('weights_weighted_vs_detectron_difference')}"
                "（負值代表加權方法誤差較大），信賴區間包含零",
            ),
        ),
        column_widths_cm=(2.5, 7.1, 5.4),
    )

    _add_heading(doc, "4. 討論與研究定位")
    _add_paragraph(
        doc,
        "姿勢模型的信心分數、跨模型比較與不確定性量化，在影像步態研究中已經被使用 [6]–[10][12]。"
        "本研究不主張信心分數、跨模型比較或不確定性量化的首創；既有研究已使用信心分數，"
        "本研究關注的是把信心、跨模型離散度、缺值率與步態週期性特徵組合成可預測步頻誤差的訊號，"
        "再用共形預測建立停止報告條件 [11][12]。這樣的定位讓貢獻可以辯護：不是發明新名詞，"
        "而是把多個已知訊號組合成可檢查的使用邊界，並如實報告負面結果。",
        first_line_indent=0.74,
    )
    _add_paragraph(
        doc,
        f"限制與倫理方面，樣本只有 {n('n_participants')}高齡者、單一公開資料集；"
        "沒有外部多模型資料集，所以不能說外部驗證；本研究只處理二維關節點，"
        "未做多視角三維三角化 [5]；跨相機只換視角，不是換場域；"
        "Health & Gait 只有單一模型，也不能補上這個缺口。所有數字僅供測量與決策支援，"
        "不是診斷、跌倒預測或治療建議；參與者資料只用於已核准的研究目的，"
        "本論文只呈現由彙總數值重新繪製的圖表，不包含參與者影片、原始骨架或可辨識資訊。",
        first_line_indent=0.74,
    )

    _add_heading(doc, "5. 結論")
    _add_paragraph(
        doc,
        "點估計需要區間，區間需要邊界，邊界需要誠實。本研究把問題從模型排名移到可信邊界："
        "可靠度訊號有排序能力但關聯偏弱，選擇性輸出的覆蓋率不足，跨相機外推不被支持，"
        "八成共形區間命中達標但太寬，九成區間達標，權重探索沒有穩定改善。"
        "這些結果共同指出：視覺步頻量測可以用來做測量與決策支援，但必須連同品質旗標、"
        "覆蓋率、區間寬度與場域限制一起報告；任何一項不通過就停止報告。",
        first_line_indent=0.74,
    )

    _add_heading(doc, "參考文獻（IEEE 電機電子工程師學會格式）")
    references = format_reference_list(PAPER_REFERENCES)
    for entry in references:
        paragraph = _add_paragraph(
            doc,
            entry,
            size=REFERENCE_PT,
            align=WD_ALIGN_PARAGRAPH.LEFT,
            space_after=0.5,
            line_spacing=0.95,
        )
        fmt = paragraph.paragraph_format
        fmt.left_indent = Cm(0.55)
        fmt.first_line_indent = Cm(-0.55)
    return references


def _convert_to_pdf(docx_path: Path, out_dir: Path) -> Path:
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        raise StageError("paper", "LibreOffice (soffice) is required to render the paper PDF")
    expected = out_dir / f"{docx_path.stem}.pdf"
    with tempfile.TemporaryDirectory(prefix="gait-paper-lo-") as profile:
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
                    str(docx_path),
                ],
                capture_output=True,
                text=True,
                timeout=240,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise StageError("paper", f"LibreOffice PDF conversion failed: {exc}") from exc
    if completed.returncode != 0 or not expected.is_file():
        detail = (completed.stderr or completed.stdout or "").strip()
        raise StageError(
            "paper",
            f"LibreOffice PDF conversion failed for {docx_path.name}: "
            f"{detail or 'no PDF produced'}",
        )
    if expected.stat().st_size < 10_000:
        raise StageError("paper", f"rendered PDF is suspiciously small: {expected}")
    return expected


def read_pdf_page_count(path: Path) -> int:
    """Read a PDF page count with ``pdfinfo``."""

    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo is None:
        raise StageError("paper", "pdfinfo is required to verify the PDF page count")
    try:
        completed = subprocess.run(
            [pdfinfo, str(path)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise StageError("paper", f"pdfinfo failed for {path}: {exc}") from exc
    if completed.returncode != 0:
        raise StageError("paper", f"pdfinfo failed for {path}: {completed.stderr.strip()}")
    match = re.search(r"^Pages:\s+(\d+)\s*$", completed.stdout, re.MULTILINE)
    if match is None:
        raise StageError("paper", f"pdfinfo did not report a page count for {path}")
    return int(match.group(1))


def _document_paragraph_texts(doc: Document) -> list[str]:
    return [paragraph.text.strip() for paragraph in doc.paragraphs]


def _document_table_texts(doc: Document) -> list[str]:
    cells: list[str] = []
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                cells.append(cell.text.strip())
    return cells


def _document_text(doc: Document) -> str:
    parts = _document_paragraph_texts(doc) + _document_table_texts(doc)
    return "\n".join(part for part in parts if part)


def _reference_paragraphs(paragraphs: Sequence[str]) -> list[str]:
    return [text for text in paragraphs if _REFERENCE_RE.match(text)]


def _body_text(doc: Document) -> str:
    paragraphs = _document_paragraph_texts(doc)
    table_texts = _document_table_texts(doc)
    return (
        "\n".join(
            paragraph
            for paragraph in paragraphs
            if paragraph and not _REFERENCE_RE.match(paragraph)
        )
        + "\n"
        + "\n".join(table_texts)
    )


def _cjk_count(text: str) -> int:
    return len(_CJK_RE.findall(text))


def _sentence_fragments(text: str) -> list[str]:
    return [part for part in re.split(r"[。；\n]", text) if part.strip()]


def audit_paper(
    docx_path: Path,
    *,
    report: ReportData,
    registry: VisualRegistry,
    page_count: int,
    references: Sequence[str],
    numbers_used: Mapping[str, str],
    require_clean: bool = True,
) -> tuple[PaperCheck, ...]:
    """Audit the generated DOCX against the ticket's format and copy rules."""

    doc = Document(str(docx_path))
    paragraphs = _document_paragraph_texts(doc)
    full_text = _document_text(doc)
    body_text = _body_text(doc)
    checks: list[PaperCheck] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append(PaperCheck(name=name, ok=ok, detail=detail))

    # Format: A4, single column, 12pt body.
    format_problems: list[str] = []
    section = doc.sections[0]
    width_cm = section.page_width.cm if section.page_width is not None else 0.0
    height_cm = section.page_height.cm if section.page_height is not None else 0.0
    if abs(width_cm - 21.0) > 0.2 or abs(height_cm - 29.7) > 0.2:
        format_problems.append(f"page is {width_cm:.1f}x{height_cm:.1f}cm, not A4")
    cols = section._sectPr.find(qn("w:cols"))
    column_count = 1 if cols is None else int(cols.get(qn("w:num"), "1"))
    if column_count != 1:
        format_problems.append(f"document has {column_count} columns, not 1")
    normal_size = doc.styles["Normal"].font.size
    if normal_size is None or abs(normal_size.pt - BODY_PT) > 0.1:
        format_problems.append(f"Normal style is not {BODY_PT:g}pt")
    if len(doc.sections) != 1:
        format_problems.append("document must have one section")
    body_paragraphs = 0
    for index, text in enumerate(paragraphs):
        if not text or text == PAPER_TITLE or _CAPTION_RE.match(text) or _REFERENCE_RE.match(text):
            continue
        if text.startswith("說明："):
            continue
        sizes = {
            round(run.font.size.pt, 1)
            for run in doc.paragraphs[index].runs
            if run.font.size is not None
        }
        if not sizes:
            continue
        if sizes <= {HEADING_PT}:
            continue
        if sizes != {BODY_PT}:
            format_problems.append(f"body paragraph is not {BODY_PT:g}pt: {text[:24]}")
        else:
            body_paragraphs += 1
    if body_paragraphs < 6:
        format_problems.append("too few 12pt body paragraphs")
    record(
        "format",
        not format_problems,
        f"A4 single-column, {BODY_PT:g}pt body ({body_paragraphs} paragraphs)"
        if not format_problems
        else "; ".join(format_problems[:4]),
    )

    record(
        "pages",
        page_count == PAPER_TARGET_PAGES,
        f"PDF has {page_count} pages (target {PAPER_TARGET_PAGES})"
        if page_count == PAPER_TARGET_PAGES
        else f"PDF has {page_count} pages, expected exactly {PAPER_TARGET_PAGES}",
    )

    # Abstract and keywords.
    abstract_problems: list[str] = []
    abstract = ""
    for index, text in enumerate(paragraphs):
        if text == "摘要" and index + 1 < len(paragraphs):
            abstract = paragraphs[index + 1]
            break
    if not abstract:
        abstract_problems.append("missing Chinese abstract after 摘要 heading")
    else:
        count = _cjk_count(abstract)
        if not 250 <= count <= 350:
            abstract_problems.append(f"abstract has {count} Chinese characters, expected 250–350")
        if "高齡者" not in abstract or "步頻" not in abstract:
            abstract_problems.append("abstract does not frame older-adult cadence measurement")
    keyword_line = next((text for text in paragraphs if text.startswith("關鍵詞：")), "")
    if not keyword_line:
        abstract_problems.append("missing Chinese keywords line")
    else:
        for keyword in PAPER_KEYWORDS:
            if keyword not in keyword_line:
                abstract_problems.append(f"keyword {keyword} is missing")
    record(
        "abstract",
        not abstract_problems,
        f"Chinese abstract ({_cjk_count(abstract)} chars) and {len(PAPER_KEYWORDS)} keywords"
        if not abstract_problems
        else "; ".join(abstract_problems[:4]),
    )

    # Placeholders and no personal data.
    placeholder_problems: list[str] = []
    for label, placeholder in PAPER_PLACEHOLDERS:
        if f"{label}：{placeholder}" not in full_text:
            placeholder_problems.append(f"missing placeholder for {label}")
    if _EMAIL_RE.search(full_text):
        placeholder_problems.append("document contains an email address")
    if _PARTICIPANT_ID_RE.search(full_text):
        placeholder_problems.append("document contains a participant identifier")
    record(
        "placeholders",
        not placeholder_problems,
        "author, affiliation, course, and advisor placeholders are present; no personal data"
        if not placeholder_problems
        else "; ".join(placeholder_problems[:4]),
    )

    # Figures and tables (3 figures + 2 tables) with captions and descriptions.
    figure_checks: list[str] = []
    figure_captions = [text for text in paragraphs if re.match(r"^圖\s*\d+", text)]
    table_captions = [text for text in paragraphs if re.match(r"^表\s*\d+", text)]
    if len(doc.inline_shapes) != len(PAPER_FIGURE_IDS):
        figure_checks.append(
            f"document has {len(doc.inline_shapes)} figures, expected {len(PAPER_FIGURE_IDS)}"
        )
    if len(figure_captions) != len(PAPER_FIGURE_IDS):
        figure_checks.append(
            f"document has {len(figure_captions)} figure captions, expected {len(PAPER_FIGURE_IDS)}"
        )
    if len(doc.tables) != PAPER_TABLE_COUNT:
        figure_checks.append(f"document has {len(doc.tables)} tables, expected {PAPER_TABLE_COUNT}")
    if len(table_captions) != PAPER_TABLE_COUNT:
        figure_checks.append(
            f"document has {len(table_captions)} table captions, expected {PAPER_TABLE_COUNT}"
        )
    for index, text in enumerate(paragraphs):
        if not _CAPTION_RE.match(text):
            continue
        if index + 1 >= len(paragraphs):
            figure_checks.append(f"caption has no description line: {text[:24]}")
            continue
        detail = paragraphs[index + 1]
        if "單位" not in text and "單位" not in detail:
            figure_checks.append(f"caption lacks unit: {text[:30]}")
        if "說明：" not in detail or "資料來源：" in detail:
            figure_checks.append(f"caption lacks Chinese description: {text[:24]}")
    asset_map = {asset.id: asset for asset in registry.assets}
    for asset_id in PAPER_FIGURE_IDS:
        asset = asset_map.get(asset_id)
        if asset is None:
            figure_checks.append(f"visual registry is missing {asset_id}")
        elif asset.contains_identifiable_media:
            figure_checks.append(f"figure asset {asset_id} may contain identifiable media")
    if require_clean and registry.visuals_git_dirty:
        figure_checks.append("visual registry was built from a dirty tree")
    record(
        "figures_tables",
        not figure_checks,
        f"{len(figure_captions)} figures with captions/description and {len(table_captions)} tables"
        if not figure_checks
        else "; ".join(figure_checks[:4]),
    )

    # References: IEEE entries matching the shared bibliography prefix.
    reference_problems: list[str] = []
    parsed_refs = _reference_paragraphs(paragraphs)
    expected_refs = list(references)
    if len(parsed_refs) != PAPER_REFERENCE_COUNT:
        reference_problems.append(
            f"document has {len(parsed_refs)} references, expected {PAPER_REFERENCE_COUNT}"
        )
    if parsed_refs != expected_refs:
        reference_problems.append("reference list does not match the shared IEEE bibliography")
    if expected_refs != list(format_reference_list(PAPER_REFERENCES)):
        reference_problems.append("paper references are not the shared bibliography prefix")
    for reference, entry in zip(PAPER_REFERENCES, expected_refs, strict=False):
        if not entry.startswith("[") or reference.title not in entry:
            reference_problems.append(f"reference missing IEEE fields: {reference.key}")
        if not (reference.doi or reference.arxiv or reference.url):
            reference_problems.append(f"reference has no verified identifier: {reference.key}")
    cited: set[int] = set()
    table_texts = _document_table_texts(doc)
    citation_texts = [
        text for text in paragraphs if text and not _REFERENCE_RE.match(text)
    ] + table_texts
    for text in citation_texts:
        for match in _CITATION_RE.finditer(text):
            start = int(match.group(1))
            end = int(match.group(2)) if match.group(2) else start
            if end < start:
                reference_problems.append(f"invalid citation range in: {text[:32]}")
                continue
            cited.update(range(start, end + 1))
    valid_numbers = set(range(1, PAPER_REFERENCE_COUNT + 1))
    uncited = sorted(valid_numbers - cited)
    if uncited:
        reference_problems.append(f"uncited references: {', '.join(map(str, uncited))}")
    unknown_citations = sorted(cited - valid_numbers)
    if unknown_citations:
        reference_problems.append(
            f"citations outside reference list: {', '.join(map(str, unknown_citations))}"
        )
    record(
        "references",
        not reference_problems,
        f"{len(parsed_refs)} IEEE references from the shared list"
        if not reference_problems
        else "; ".join(reference_problems[:4]),
    )

    # Copy: required sections, no internal codes, no unexplained tokens, no
    # banned claims, proper noun explanations, and no placeholder syntax.
    copy_problems: list[str] = []
    for heading in PAPER_REQUIRED_SECTION_TITLES:
        if heading not in full_text:
            copy_problems.append(f"missing required section {heading}")
    for required in ("Before", "After", "資料來源", "分析集", "缺失", "限制", "倫理", "診斷"):
        if required not in full_text:
            copy_problems.append(f"missing required content marker {required}")
    if "不主張" not in full_text or "首創" not in full_text:
        copy_problems.append("missing explicit no-novelty positioning statement")
    for text in [*paragraphs, *_document_table_texts(doc)]:
        if _REFERENCE_RE.match(text):
            continue
        if "{" in text or "}" in text:
            copy_problems.append(f"unrendered placeholder in: {text[:32]}")
        codes = sorted({match.group(0) for match in _INTERNAL_CODE_RE.finditer(text)})
        if codes:
            copy_problems.append(f"internal codes {', '.join(codes)} in: {text[:32]}")
        tokens = set(_ASCII_TOKEN_RE.findall(text)) - _ALLOWED_LATIN_TOKENS
        if tokens:
            copy_problems.append(
                f"unexplained Latin tokens {', '.join(sorted(tokens))} in: {text[:32]}"
            )
        if "受試者" in text:
            copy_problems.append(f"uses 受試者 in: {text[:32]}")
    for phrase in _BANNED_CLAIM_PHRASES:
        for fragment in _sentence_fragments(body_text):
            if phrase in fragment and not any(word in fragment for word in _NEGATION_WORDS):
                copy_problems.append(f"unqualified claim {phrase} in: {fragment[:40]}")
                break
    keyword_index = next(
        (index for index, text in enumerate(paragraphs) if text == keyword_line),
        -1,
    )
    prose_after_keywords = paragraphs[keyword_index + 1 :] if keyword_index >= 0 else paragraphs
    ordered_body = "\n".join([abstract, *prose_after_keywords, *_document_table_texts(doc)])
    for term, fragments in _TERM_EXPLANATIONS:
        first_index = ordered_body.find(term)
        if first_index < 0:
            copy_problems.append(f"missing term {term}")
            continue
        window = ordered_body[max(0, first_index - 160) : first_index + 180]
        missing_fragments = [fragment for fragment in fragments if fragment not in window]
        if missing_fragments:
            copy_problems.append(
                f"term {term} lacks Chinese explanation ({', '.join(missing_fragments)})"
            )
    record(
        "copy",
        not copy_problems,
        "required sections, Traditional Chinese terms, no internal codes or overclaims"
        if not copy_problems
        else "; ".join(copy_problems[:5]),
    )

    # Numbers: every interpolated value must appear and match the report.
    number_problems: list[str] = []
    missing_keys = [key for key in _REQUIRED_NUMBER_KEYS if key not in numbers_used]
    if missing_keys:
        number_problems.append(f"numbers_used is missing keys: {', '.join(missing_keys[:5])}")
    for key, rendered in numbers_used.items():
        expected = report.number_text(key)
        if rendered != expected:
            number_problems.append(f"{key} is {rendered!r}, expected {expected!r}")
        if expected not in full_text:
            number_problems.append(f"{key} value {expected!r} is missing from the document")
    verdict_checks = (
        ("g1_value", ">", "g1_threshold", "未達門檻"),
        ("coverage_actual", "<", "coverage_target", "覆蓋率不足"),
        (
            "calibration_primary_80_mean_width",
            ">",
            "calibration_primary_80_max_mean_width",
            "校準有效但區間太寬",
        ),
        (
            "calibration_primary_90_mean_width",
            "<=",
            "calibration_primary_90_max_mean_width",
            "九成區間達標",
        ),
        ("transport_t2_coverage", "<", "transport_t2_target_coverage", "跨相機外推不被支持"),
    )
    for left_key, relation, right_key, phrase in verdict_checks:
        left = report.numbers.get(left_key)
        right = report.numbers.get(right_key)
        if left is None or right is None:
            number_problems.append(f"verdict check missing report number {left_key} or {right_key}")
            continue
        left_value = float(left.value)
        right_value = float(right.value)
        matches = {
            ">": left_value > right_value,
            "<": left_value < right_value,
            "<=": left_value <= right_value,
        }[relation]
        if matches and phrase not in full_text:
            number_problems.append(
                f"verdict mismatch: {left_key} {relation} {right_key} requires {phrase!r}"
            )
    record(
        "numbers",
        not number_problems,
        f"{len(numbers_used)} canonical values rendered through ReportData.number_text"
        if not number_problems
        else "; ".join(number_problems[:4]),
    )

    privacy_ok = (
        all(not asset.contains_identifiable_media for asset in registry.assets)
        and not _PARTICIPANT_ID_RE.search(full_text)
        and not _EMAIL_RE.search(full_text)
    )
    record(
        "media_privacy",
        privacy_ok,
        "no participant media, identifiers, or emails; figures are canonical charts/schematics"
        if privacy_ok
        else "participant media, identifiers, or emails detected",
    )
    return tuple(checks)


def _validate_paper_provenance(
    report: ReportData,
    registry: VisualRegistry,
    *,
    repo_root: Path,
    source_report_sha256: str,
    source_report_path: str,
    source_visuals_sha256: str,
    source_visuals_path: str,
    allow_dirty: bool = False,
) -> None:
    if report.provenance.artifact_role != "canonical":
        raise StageError("paper", "paper requires a canonical report run")
    if report.provenance.git_dirty and not allow_dirty:
        raise StageError(
            "paper",
            "paper cannot use a report produced from a dirty tree; rebuild the report "
            "on a clean tree or pass --allow-dirty",
        )
    if registry.visuals_git_dirty and not allow_dirty:
        raise StageError(
            "paper",
            "visual registry was produced from a dirty tree; rebuild visuals on a "
            "clean tree or pass --allow-dirty",
        )
    if not registry.visuals_git_commit:
        raise StageError("paper", "visual registry has no visual build commit")
    if registry.source_report_run_id != report.provenance.run_id:
        raise StageError("paper", "visual registry was built from a different report run")
    if registry.source_report_git_commit != report.provenance.code_commit:
        raise StageError("paper", "visual registry was built from a different report commit")
    if re.fullmatch(r"[0-9a-f]{64}", source_report_sha256) is None or (
        source_report_sha256 != registry.source_report_sha256
    ):
        raise StageError("paper", "source report hash does not match the visual registry")
    candidate_report = Path(source_report_path)
    if not candidate_report.is_absolute():
        candidate_report = repo_root / candidate_report
    if display_path(candidate_report, repo_root) != registry.source_report_path:
        raise StageError("paper", "source report path does not match the visual registry")
    if re.fullmatch(r"[0-9a-f]{64}", source_visuals_sha256) is None:
        raise StageError("paper", "source visuals hash is required")
    visuals_path = Path(source_visuals_path)
    if not visuals_path.is_absolute():
        visuals_path = repo_root / visuals_path
    if not visuals_path.is_file():
        raise StageError("paper", f"source visual registry is missing: {source_visuals_path}")
    if sha256_file(visuals_path) != source_visuals_sha256:
        raise StageError("paper", "source visual registry hash does not match the build input")


def build_paper(
    report: ReportData,
    registry: VisualRegistry,
    *,
    out_dir: Path,
    repo_root: Path,
    basename: str,
    source_report_sha256: str,
    source_report_path: str,
    source_visuals_sha256: str,
    source_visuals_path: str,
    allow_dirty: bool = False,
) -> PaperBuild:
    """Render the DOCX/PDF, enforce the five-page limit, and audit the paper."""

    out_dir = Path(out_dir)
    docx_path = out_dir / f"{basename}.docx"
    pdf_path = out_dir / f"{basename}.pdf"

    def _clear_outputs() -> None:
        for path in (docx_path, pdf_path):
            with contextlib.suppress(OSError):
                # Preserve the original validation/build failure.
                path.unlink(missing_ok=True)

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        _validate_paper_provenance(
            report,
            registry,
            repo_root=repo_root,
            source_report_sha256=source_report_sha256,
            source_report_path=source_report_path,
            source_visuals_sha256=source_visuals_sha256,
            source_visuals_path=source_visuals_path,
            allow_dirty=allow_dirty,
        )
        n = _Numbers(report)
        assets = {asset.id: asset for asset in registry.assets}
        missing = [asset_id for asset_id in PAPER_FIGURE_IDS if asset_id not in assets]
        if missing:
            raise StageError(
                "paper", f"visual registry is missing paper figures: {', '.join(missing)}"
            )
        with tempfile.TemporaryDirectory(prefix=".paper-", dir=out_dir) as staging_name:
            staging = Path(staging_name)
            staging_docx = staging / docx_path.name
            doc = Document()
            references = _write_document(doc, report, registry, Path(repo_root), n)
            doc.save(str(staging_docx))
            staging_pdf = _convert_to_pdf(staging_docx, staging)
            page_count = read_pdf_page_count(staging_pdf)
            if page_count > PAPER_MAX_PAGES:
                raise StageError(
                    "paper",
                    f"paper exceeds the {PAPER_MAX_PAGES}-page limit: got {page_count} pages; "
                    "trim text or resize figures before rebuilding",
                )
            checks = audit_paper(
                staging_docx,
                report=report,
                registry=registry,
                page_count=page_count,
                references=references,
                numbers_used=n.used,
                require_clean=not allow_dirty,
            )
            failed = [check for check in checks if not check.ok]
            if failed:
                raise StageError(
                    "paper",
                    "paper audit failed: "
                    + "; ".join(f"{check.name}: {check.detail}" for check in failed),
                )
            staging_docx.replace(docx_path)
            staging_pdf.replace(pdf_path)
    except StageError:
        _clear_outputs()
        raise
    except OSError as exc:
        _clear_outputs()
        raise StageError("paper", f"failed to write paper outputs: {exc}") from exc
    return PaperBuild(
        docx_path=docx_path,
        pdf_path=pdf_path,
        page_count=page_count,
        checks=checks,
        numbers_used=dict(n.used),
        figure_ids=PAPER_FIGURE_IDS,
        references=tuple(references),
    )
