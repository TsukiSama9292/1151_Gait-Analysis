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

    results = json.loads((ROOT / "results" / "internal.json").read_text())
    methods = {m["method"]: m for m in results["coverage_100"]}
    gates = {g["gate"]: g for g in results["gates"]}
    assert round(methods["P2"]["mae_steps_min"], 3) == 1.311
    assert round(methods["B3"]["mae_steps_min"], 3) == 1.235
    assert round(methods["B5"]["mae_steps_min"], 3) == 1.324
    assert gates["G1"]["status"] == "fail"
    assert gates["G4"]["status"] == "pass"
    assert gates["G2"]["status"] == "not_estimable"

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
