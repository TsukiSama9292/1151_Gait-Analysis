"""Check the 20-page pilot deck against the results JSON and build rules.

Usage:
    uv run python docs/proposal-2026-11-18/check_pilot_deck.py
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from pptx import Presentation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PPTX = HERE / "先導提案_2026-11-18.pptx"
PDF = HERE / "先導提案_2026-11-18.pdf"
TOTAL = 20
BANNED = ["TBD", "待補", "警訊", "痛點", "漂亮", "厲害", "驚人", "破解", "問題是真的"]


def main() -> int:
    assert PPTX.exists(), f"missing {PPTX}"
    prs = Presentation(PPTX)
    assert len(prs.slides) == TOTAL, f"expected {TOTAL} slides, got {len(prs.slides)}"

    full_text: list[str] = []
    for index, slide in enumerate(prs.slides, start=1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                texts.append(shape.text_frame.text)
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        texts.append(cell.text)
        text = "\n".join(texts)
        full_text.append(text)
        assert re.search(rf"{index:02d}\s*/\s*{TOTAL}", text), f"slide {index}: missing page number"
        assert text.strip(), f"slide {index}: empty"

    joined = "\n".join(full_text)
    for word in BANNED:
        assert word not in joined, f"banned phrase found: {word}"
    assert "TBD" not in joined
    assert "12 週" not in joined
    assert "23 頁" not in joined

    title = full_text[0]
    for label in [
        "林宣佑",
        "R154001",
        "吳孟哲",
        "R1543013",
        "3 週完成",
    ]:
        assert label in title, f"slide 1: missing title label {label}"

    results = json.loads((ROOT / "results" / "internal.json").read_text())
    methods = {m["method"]: m for m in results["coverage_100"]}
    gates = {g["gate"]: g for g in results["gates"]}
    assert round(methods["P2"]["mae_steps_min"], 3) == 1.311
    assert round(methods["B3"]["mae_steps_min"], 3) == 1.235
    assert round(methods["B5"]["mae_steps_min"], 3) == 1.324
    assert gates["G1"]["status"] == "fail"
    assert gates["G4"]["status"] == "pass"
    assert gates["G2"]["status"] == "not_estimable"

    literature = full_text[14]
    for label in [
        "文獻基礎",
        "Stenum 2021",
        "Needham 2021",
        "Guo 2017",
        "Geifman & El-Yaniv 2017",
        "Kuncheva & Whitaker 2003",
        "Hendrycks & Dietterich 2019",
        "Steyerberg & Vergouwe 2014",
        "Zeni 2008",
        "Studenski 2011",
    ]:
        assert label in literature, f"slide 15: missing literature label {label}"

    notes_text = prs.slides[14].notes_slide.notes_text_frame.text
    for doi in [
        "10.1371/journal.pcbi.1008935",
        "10.1109/TPAMI.2022.3222784",
        "10.1038/s41598-021-00212-x",
        "10.1023/A:1022859003006",
        "10.1093/eurheartj/ehu207",
        "10.1038/s41597-024-04327-4",
    ]:
        assert doi in notes_text, f"slide 15 notes: missing DOI {doi}"

    refs = HERE / "references.md"
    assert refs.exists(), f"missing {refs}"
    refs_text = refs.read_text()
    for doi in [
        "10.1109/TPAMI.2019.2929257",
        "10.1371/journal.pcbi.1008935",
        "10.1016/j.gaitpost.2007.07.007",
        "10.1016/j.gaitpost.2003.10.001",
        "10.1093/eurheartj/ehu207",
        "10.1038/s41597-024-04327-4",
    ]:
        assert doi in refs_text, f"references.md: missing DOI {doi}"

    assert PDF.exists(), f"missing {PDF}"
    info = subprocess.run(["pdfinfo", str(PDF)], check=True, capture_output=True, text=True)
    match = re.search(r"^Pages:\s+(\d+)$", info.stdout, re.MULTILINE)
    assert match, "pdfinfo did not report a page count"
    pdf_pages = int(match.group(1))
    assert pdf_pages == TOTAL, f"expected {TOTAL} PDF pages, got {pdf_pages}"

    print(f"ok: {len(prs.slides)} slides, banned phrases clean, PDF present")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
