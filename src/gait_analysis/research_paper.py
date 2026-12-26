"""中文研究論文（A4、雙欄、IEEE 式排版）：由 Markdown 稿、結果檔與書目檔組成 DOCX 與 PDF。

稿件只寫文字。數字用 :mod:`gait_analysis.result_text` 的寫法由結果檔填入，引用寫成 ``[@鍵; @鍵]``，
編號依出現順序決定；圖寫成 ``![說明](figure:檔名)``，表格前一行寫 ``表：說明``。
"""

from __future__ import annotations

import json
import re
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from .bibliography import Reference
from .errors import StageError
from .paper import (
    BODY_FONT,
    HEADING_FONT,
    PAPER_MAX_PAGES,
    convert_to_pdf,
    read_pdf_page_count,
    set_booktabs_borders,
    set_run_font,
)
from .result_text import ResultText

_STAGE = "paper"
_COLUMN_CM = 8.6
_GUTTER_CM = 0.6
_BODY_PT = 9.5
_SMALL_PT = 8.0
_CITATION = re.compile(r"\[(@[a-z0-9]+(?:; @[a-z0-9]+)*)\]")
_FIGURE = re.compile(r"!\[(?P<caption>[^\]]+)\]\(figure:(?P<name>[a-z0-9_-]+)\)")
_LEAD = re.compile(r"(摘要|關鍵詞)：(.*)", re.DOTALL)


@dataclass(frozen=True)
class ResearchPaper:
    docx_path: Path
    pdf_path: Path
    page_count: int
    numbers: dict[str, str]
    references: tuple[str, ...]
    input_paths: tuple[Path, ...]


def build_research_paper(
    manuscript: Path,
    references: Path,
    results_dir: Path,
    figures_dir: Path,
    out: Path,
    *,
    authors: Sequence[str],
) -> ResearchPaper:
    """產生 ``out``（DOCX）與同名 PDF；超過五頁時不留下任何檔案。"""

    numbers = ResultText(results_dir)
    writer = _Writer(_load_references(references), figures_dir, authors)
    text = manuscript.read_text(encoding="utf-8").strip()
    if "【" in text:
        raise StageError(_STAGE, "稿件還有【】標示的未完成段落")
    for block in re.split(r"\n\s*\n", text):
        writer.add(numbers.fill(block.strip()))
    listed = writer.finish()

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".paper-", dir=out.parent) as staging:
        docx = Path(staging) / out.name
        writer.document.save(str(docx))
        pdf = convert_to_pdf(docx, Path(staging))
        pages = read_pdf_page_count(pdf)
        if pages > PAPER_MAX_PAGES:
            raise StageError(_STAGE, f"論文有 {pages} 頁，上限是 {PAPER_MAX_PAGES} 頁")
        docx.replace(out)
        pdf.replace(out.with_suffix(".pdf"))
    return ResearchPaper(
        docx_path=out,
        pdf_path=out.with_suffix(".pdf"),
        page_count=pages,
        numbers=numbers.used,
        references=listed,
        input_paths=(manuscript, references, *numbers.paths, *writer.figure_paths),
    )


def _load_references(path: Path) -> dict[str, Reference]:
    entries = json.loads(path.read_text(encoding="utf-8"))
    loaded = {}
    for key, entry in entries.items():
        fields = {name: value for name, value in entry.items() if name != "zotero_key"}
        try:
            loaded[key] = Reference(key=key, **{**fields, "authors": tuple(entry["authors"])})
        except (KeyError, TypeError, ValueError) as exc:
            raise StageError(_STAGE, f"書目 {key} 不完整：{exc}") from exc
    return loaded


class _Writer:
    """依序把稿件的段落寫進文件。"""

    def __init__(
        self, references: dict[str, Reference], figures_dir: Path, authors: Sequence[str]
    ) -> None:
        self.document: Any = Document()
        self.figure_paths: list[Path] = []
        self._references = references
        self._figures_dir = figures_dir
        self._authors = authors
        self._cited: list[str] = []
        self._n_tables = 0
        self._table_caption: str | None = None
        normal = self.document.styles["Normal"]
        normal.paragraph_format.space_after = Pt(0)
        _set_page(self.document.sections[0], columns=1)

    def add(self, block: str) -> None:
        figure = _FIGURE.fullmatch(block)
        lead = _LEAD.fullmatch(block)
        if block.startswith("# "):
            self._title(block[2:])
        elif block.startswith("## "):
            self._heading(block[3:], size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER)
        elif block.startswith("### "):
            self._heading(block[4:], size=_BODY_PT, align=WD_ALIGN_PARAGRAPH.LEFT)
        elif figure:
            self._figure(figure["name"], figure["caption"])
        elif block.startswith("表："):
            self._table_caption = block[2:]
        elif block.startswith("|"):
            self._table(block)
        elif lead:
            paragraph = self._paragraph(space_after=4)
            self._run(paragraph, f"{lead[1]}—", bold=True, font=HEADING_FONT, size=9)
            self._run(paragraph, self._cite(lead[2]), bold=lead[1] == "摘要", size=9)
        else:
            text = self._cite("".join(line.strip() for line in block.splitlines()))
            paragraph = self._paragraph(space_after=2)
            paragraph.paragraph_format.first_line_indent = Pt(_BODY_PT * 2)
            for index, part in enumerate(text.split("**")):
                self._run(paragraph, part, bold=index % 2 == 1)

    def finish(self) -> tuple[str, ...]:
        """加上參考文獻，回傳清單。"""

        if self._table_caption is not None:
            raise StageError(_STAGE, f"「{self._table_caption}」後面沒有表格")
        self._heading("參考文獻", size=10.5, align=WD_ALIGN_PARAGRAPH.CENTER)
        listed = tuple(
            f"[{number}] {self._references[key].ieee_body()}"
            for number, key in enumerate(self._cited, start=1)
        )
        for entry in listed:
            paragraph = self._paragraph(space_after=1, align=WD_ALIGN_PARAGRAPH.LEFT)
            paragraph.paragraph_format.left_indent = Cm(0.6)
            paragraph.paragraph_format.first_line_indent = Cm(-0.6)
            self._run(paragraph, entry, size=7.5)
        return listed

    def _title(self, text: str) -> None:
        paragraph = self._paragraph(align=WD_ALIGN_PARAGRAPH.CENTER, space_after=6)
        self._run(paragraph, text, bold=True, font=HEADING_FONT, size=17)
        for line in self._authors:
            paragraph = self._paragraph(align=WD_ALIGN_PARAGRAPH.CENTER, space_after=2)
            self._run(paragraph, line, size=10)
        self._paragraph(space_after=2)
        _set_page(self.document.add_section(WD_SECTION.CONTINUOUS), columns=2)

    def _heading(self, text: str, *, size: float, align: WD_ALIGN_PARAGRAPH) -> None:
        paragraph = self._paragraph(align=align, space_before=5, space_after=2)
        paragraph.paragraph_format.keep_with_next = True
        self._run(paragraph, text, bold=True, font=HEADING_FONT, size=size)

    def _figure(self, name: str, caption: str) -> None:
        path = self._figures_dir / f"{name}.png"
        if not path.is_file():
            raise StageError(_STAGE, f"找不到圖 {name}")
        self.figure_paths.append(path)
        paragraph = self._paragraph(align=WD_ALIGN_PARAGRAPH.CENTER, space_before=4)
        paragraph.paragraph_format.keep_with_next = True
        paragraph.add_run().add_picture(str(path), width=Cm(_COLUMN_CM))
        self._caption(f"圖 {len(self.figure_paths)}　{caption}", space_after=5)

    def _table(self, block: str) -> None:
        if self._table_caption is None:
            raise StageError(_STAGE, "表格前面要有「表：」開頭的說明")
        self._n_tables += 1
        self._caption(f"表 {self._n_tables}　{self._table_caption}", keep_with_next=True)
        self._table_caption = None
        lines = [line.strip().strip("|").split("|") for line in block.splitlines()]
        rows = [[cell.strip() for cell in line] for line in (lines[0], *lines[2:])]
        if len({len(row) for row in (*rows, lines[1])}) != 1:
            raise StageError(_STAGE, f"表 {self._n_tables} 每列的欄數不同")
        # 分隔線的橫線數量就是各欄的相對寬度。
        shares = [cell.count("-") for cell in lines[1]]
        table = self.document.add_table(rows=len(rows), cols=len(rows[0]))
        set_booktabs_borders(table)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.autofit = False
        # 文件的欄寬寫在表格格線，只設定儲存格時 LibreOffice 仍會照整頁寬度排。
        for column, share in enumerate(shares):
            table.columns[column].width = Cm(_COLUMN_CM * share / sum(shares))
        for index, row in enumerate(rows):
            for column, value in enumerate(row):
                cell = table.cell(index, column)
                cell.width = Cm(_COLUMN_CM * shares[column] / sum(shares))
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.keep_with_next = index < len(rows) - 1
                font = HEADING_FONT if index == 0 else BODY_FONT
                self._run(paragraph, self._cite(value), bold=index == 0, font=font, size=_SMALL_PT)
        self._run(self._paragraph(), "", size=4)

    def _caption(self, text: str, *, space_after: float = 2, keep_with_next: bool = False) -> None:
        paragraph = self._paragraph(space_before=3, space_after=space_after)
        paragraph.paragraph_format.keep_with_next = keep_with_next
        self._run(paragraph, self._cite(text), size=_SMALL_PT)

    def _cite(self, text: str) -> str:
        def number(key: str) -> int:
            if key not in self._references:
                raise StageError(_STAGE, f"書目檔沒有 {key}")
            if key not in self._cited:
                self._cited.append(key)
            return self._cited.index(key) + 1

        def listed(match: re.Match[str]) -> str:
            numbers = sorted(number(key.strip(" @")) for key in match[1].split(";"))
            return ", ".join(f"[{one}]" for one in numbers)

        return _CITATION.sub(listed, text)

    def _paragraph(
        self,
        *,
        align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
        space_before: float = 0,
        space_after: float = 0,
    ) -> Any:
        paragraph = self.document.add_paragraph()
        paragraph.alignment = align
        paragraph.paragraph_format.space_before = Pt(space_before)
        paragraph.paragraph_format.space_after = Pt(space_after)
        paragraph.paragraph_format.line_spacing = 1.0
        return paragraph

    def _run(
        self,
        paragraph: Any,
        text: str,
        *,
        bold: bool = False,
        font: str = BODY_FONT,
        size: float = _BODY_PT,
    ) -> None:
        if any(mark in text for mark in ("[@", "](", "**")):
            raise StageError(_STAGE, f"看不懂的標記：{text[:40]}")
        set_run_font(paragraph.add_run(text), name=font, size=size, bold=bold)


def _set_page(section: Any, *, columns: int) -> None:
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin = section.right_margin = Cm((21.0 - 2 * _COLUMN_CM - _GUTTER_CM) / 2)
    section.top_margin = section.bottom_margin = Cm(1.7)
    properties = section._sectPr
    layout = properties.find(qn("w:cols"))
    if layout is None:
        layout = OxmlElement("w:cols")
        properties.append(layout)
    layout.set(qn("w:num"), str(columns))
    layout.set(qn("w:space"), str(round(_GUTTER_CM / 2.54 * 1440)))
