"""研究論文：數字只能來自結果檔，引用只能來自書目檔，成品不超過五頁。"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from docx import Document

from gait_analysis.cli.research_paper import main as research_paper_command
from gait_analysis.errors import StageError
from gait_analysis.manifest import sha256_file
from gait_analysis.research_paper import build_research_paper
from gait_analysis.result_text import ResultText

REPO_ROOT = Path(__file__).resolve().parents[1]
needs_pdf_tools = pytest.mark.skipif(
    shutil.which("soffice") is None or shutil.which("pdfinfo") is None,
    reason="LibreOffice/pdfinfo are not installed",
)


@pytest.fixture
def results(tmp_path: Path) -> Path:
    folder = tmp_path / "results"
    folder.mkdir()
    payload = {
        "change": {"mean": -1.1199, "noise/0.1": 0.876},
        "n": 142,
        "share": 0.9035,
        "scores": [0.8, 0.9],
        "missing": None,
        "arms": {"a": {"n": 3}, "b": {"n": 4}, "c": {"n": 100}},
    }
    (folder / "uncommitted.json").write_text('{"git_dirty": true, "n": 1}', encoding="utf-8")
    (folder / "comparison.json").write_text(json.dumps(payload), encoding="utf-8")
    return folder


@pytest.mark.parametrize(
    ("written", "shown"),
    [
        ("{{comparison:change:mean|.2f}}", "−1.12"),
        ("{{comparison:change:mean|drop .2f}}", "1.12"),
        ("{{comparison:change:noise/0.1|+.1f}}", "+0.9"),
        ("{{comparison:n|d}}", "142"),
        ("{{comparison:share|.0%}}", "90%"),
        ("{{comparison:scores|mean .2f}}", "0.85"),
        ("{{comparison:arms:a,b:n|sum d}}", "7"),
        ("前 {{comparison:n|d}}、後 {{comparison:n|d}}", "前 142、後 142"),
    ],
)
def test_numbers_come_from_the_result_files(results: Path, written: str, shown: str) -> None:
    assert ResultText(results).fill(written) == shown


@pytest.mark.parametrize(
    "written",
    [
        "減少 {{comparison:n|drop d}}",
        "{{uncommitted:n|d}}",
        "{{nowhere:n|d}}",
        "{{comparison:typo|d}}",
        "{{comparison:missing|.2f}}",
        "{{comparison:n}}",
    ],
)
def test_a_number_that_cannot_be_found_stops_the_paper(results: Path, written: str) -> None:
    with pytest.raises(StageError, match="paper"):
        ResultText(results).fill(written)


REFERENCES = {
    "late": {
        "kind": "journal",
        "authors": ["A. Author", "B. Author"],
        "title": "Second",
        "venue": "IEEE Trans. Test",
        "volume": "2",
        "pages": "1–9",
        "year": 2020,
        "doi": "10.1109/TEST.2020.1",
    },
    "early": {
        "kind": "software",
        "authors": ["C. Author"],
        "title": "First",
        "year": 2019,
        "url": "https://example.org/first",
    },
    "unused": {
        "kind": "software",
        "authors": ["D. Author"],
        "title": "Unused",
        "year": 2018,
        "url": "https://example.org/unused",
    },
}
TEMPLATE = """# 題目

摘要：結果是 {{comparison:n|d}} 次。

關鍵詞：步頻

## 緒論

先引用甲 [@early]，再引用乙與甲 [@late; @early]。

表：各方法的次數

| 方法 | 次數 |
|---|---|
| 光流 | {{comparison:n|d}} |

![示意圖](figure:example)
"""


def _build(results: Path, template: str = TEMPLATE):
    folder = results.parent
    (folder / "paper.md").write_text(template, encoding="utf-8")
    (folder / "references.json").write_text(json.dumps(REFERENCES), encoding="utf-8")
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    source = next((REPO_ROOT / "results" / "visuals").rglob("*.png"))
    shutil.copyfile(source, figures / "example.png")
    return build_research_paper(
        folder / "paper.md",
        folder / "references.json",
        results,
        figures,
        folder / "out" / "paper.docx",
        authors=("〔作者〕",),
    )


@needs_pdf_tools
def test_the_paper_has_filled_numbers_and_references_in_citation_order(results: Path) -> None:
    built = _build(results)

    document = Document(str(built.docx_path))
    text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    assert "結果是 142 次" in text
    assert "先引用甲 [1]，再引用乙與甲 [1], [2]。" in text
    assert text.index('[1] C. Author, "First,"') < text.index(
        '[2] A. Author and B. Author, "Second,"'
    )
    assert "Unused" not in text
    assert "圖 1" in text and "表 1" in text
    assert document.tables[0].cell(1, 1).text == "142"
    widths_cm = [column.width.cm for column in document.tables[0].columns]
    assert sum(widths_cm) == pytest.approx(8.6, abs=0.01)
    assert document.sections[-1]._sectPr.xpath("./w:cols/@w:num") == ["2"]
    assert built.page_count == 1
    assert built.numbers == {"comparison:n|d": "142"}


@needs_pdf_tools
def test_a_paper_over_five_pages_is_refused(results: Path) -> None:
    with pytest.raises(StageError, match="5 頁"):
        _build(results, TEMPLATE + "\n" + ("很長的一段文字。" * 200 + "\n\n") * 20)
    assert not list((results.parent / "out").iterdir())


@pytest.mark.parametrize(
    "broken",
    [
        "[@nobody]",
        "![圖](figure:nowhere)",
        "結果是【待補】。",
        "[@early;@late]",
        "表：沒有表格",
        "表：缺欄\n\n|甲|乙|\n|-|-|\n|1|",
    ],
)
def test_unfinished_text_stops_the_paper(results: Path, broken: str) -> None:
    with pytest.raises(StageError, match="paper"):
        _build(results, TEMPLATE + "\n" + broken)


@needs_pdf_tools
def test_the_command_refuses_figures_drawn_from_older_results(
    results: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _build(results)
    folder = results.parent
    figures, out = folder / "figures", folder / "out" / "paper.docx"
    recorded = {
        "inputs": [
            {"path": "results/comparison.json", "sha256": sha256_file(results / "comparison.json")}
        ],
        "outputs": [
            {"path": "figures/example.png", "sha256": sha256_file(figures / "example.png")}
        ],
    }
    (figures / "figures.manifest.json").write_text(json.dumps(recorded), encoding="utf-8")
    command = [
        *(
            "--manuscript",
            str(folder / "paper.md"),
            "--references",
            str(folder / "references.json"),
        ),
        *("--results", str(results), "--figures", str(figures), "--out", str(out)),
    ]

    assert research_paper_command(command) == 0
    manifest = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["notes"]["numbers"] == {"comparison:n|d": "142"}
    assert {Path(one["path"]).name for one in manifest["inputs"]} >= {
        "comparison.json",
        "example.png",
        "paper.md",
        "references.json",
    }
    assert {Path(one["path"]).name for one in manifest["outputs"]} == {"paper.docx", "paper.pdf"}

    changed = json.loads((results / "comparison.json").read_text(encoding="utf-8")) | {"n": 143}
    (results / "comparison.json").write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(SystemExit):
        research_paper_command(command)
    assert "research-figures" in capsys.readouterr().err
    assert not out.exists()
