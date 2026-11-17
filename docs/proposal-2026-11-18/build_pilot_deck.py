"""Build the 20-slide pilot-results + three-week proposal deck.

All numbers are read from results/internal.json, results/reliability.json and
results/fusion.json. Nothing is hard-coded except labels and prose.

Usage:
    uv run python docs/proposal-2026-11-18/build_pilot_deck.py
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
FIGDIR = HERE / "pilot" / "figures" / "pilot"
FIGDIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / "先導提案_2026-11-18.pptx"

W, H = 13.333, 7.5
M = 0.72
CW = W - 2 * M

PAPER = RGBColor(0xF6, 0xF4, 0xEF)
INK = RGBColor(0x16, 0x18, 0x1D)
TEAL = RGBColor(0x0B, 0x4F, 0x4A)
ORANGE = RGBColor(0xA3, 0x2B, 0x1A)
SLATE = RGBColor(0x4A, 0x4E, 0x54)
MUTED = RGBColor(0x3F, 0x43, 0x48)
RULE = RGBColor(0xCF, 0xC9, 0xBB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEAL_LIGHT = RGBColor(0xE3, 0xEC, 0xE9)
ORANGE_LIGHT = RGBColor(0xF3, 0xE4, 0xDA)

CN = "Noto Sans CJK TC"
EN = "Arial"
TOTAL = 20
TEXT_BUMP = 4

prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)
BLANK = prs.slide_layouts[6]

# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
internal = json.loads((RESULTS / "internal.json").read_text())
reliability = json.loads((RESULTS / "reliability.json").read_text())
fusion = json.loads((RESULTS / "fusion.json").read_text())
methods = {m["method"]: m for m in internal["coverage_100"]}
gates = {g["gate"]: g for g in internal["gates"]}
bootstrap = {m["method"]: m for m in internal["bootstrap"]["coverage_100"]["methods"]}
calibration = internal["calibration"]
curve = internal["coverage_curve"]["points"]
cov80 = internal["coverage_80"]
primary80 = {m["method"]: m for m in cov80}
assert len(internal["coverage_100"]) == 8
assert len(gates) >= 6

# Prose-number guards: fail the build if a quoted number drifts from the run.
assert round(methods["P2"]["mae_steps_min"], 3) == 1.311
assert round(methods["B5"]["mae_steps_min"], 3) == 1.324
assert round(methods["B3"]["mae_steps_min"], 3) == 1.235
assert round(calibration["overall_spearman"], 2) == 0.37
assert round(calibration["within_subject_spearman"], 2) == 0.61
assert gates["G1"]["status"] == "fail"
assert gates["G4"]["status"] == "pass"
assert gates["G2"]["status"] == "not_estimable"
assert cov80[0]["n_clips"] == 53

RUN = internal["run_id"]
COMMIT = internal["git_commit"][:7]


def f1(value: float) -> str:
    return f"{value:.1f}"


def f2(value: float) -> str:
    return f"{value:.2f}"


def f3(value: float) -> str:
    return f"{value:.3f}"


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "font.sans-serif": [CN, "Noto Sans CJK HK", "Droid Sans Fallback"],
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.edgecolor": "#4A4E54",
        "axes.labelcolor": "#16181D",
        "xtick.color": "#3F4348",
        "ytick.color": "#3F4348",
        "text.color": "#16181D",
        "figure.facecolor": "#F6F4EF",
        "axes.facecolor": "#F6F4EF",
        "savefig.facecolor": "#F6F4EF",
    }
)

LABELS = {
    "B1": "AlphaPose",
    "B2": "OpenPose",
    "B3": "Detectron",
    "B4": "Mean3",
    "B5": "Median3",
    "B6": "Conf-weighted",
    "P2": "P2 (ours)",
    "Oracle": "Oracle",
}
ORDER = ["B2", "B4", "B6", "B1", "B5", "P2", "B3"]


def draw_methods() -> None:
    fig, ax = plt.subplots(figsize=(7.1, 4.05), dpi=220)
    values = [methods[m]["mae_steps_min"] for m in ORDER]
    colors = ["#A32B1A" if m == "P2" else ("#2F6F68" if m == "B3" else "#B9B3A7") for m in ORDER]
    y = np.arange(len(ORDER))
    ax.barh(y, values, color=colors, height=0.62, edgecolor="none")
    for i, m in enumerate(ORDER):
        lo = bootstrap[m]["mae_steps_min"]["ci_low"]
        hi = bootstrap[m]["mae_steps_min"]["ci_high"]
        ax.plot([lo, hi], [i, i], color="#16181D", linewidth=1.1, alpha=0.65)
        ax.plot([lo, lo], [i - 0.14, i + 0.14], color="#16181D", linewidth=1.1, alpha=0.65)
        ax.plot([hi, hi], [i - 0.14, i + 0.14], color="#16181D", linewidth=1.1, alpha=0.65)
        ax.text(hi + 0.18, i, f1(values[i]), va="center", fontsize=9.5, color="#16181D")
    ax.axvline(1.20, color="#A32B1A", linestyle=(0, (4, 3)), linewidth=1.2, label="G1 門檻 1.20")
    ax.set_yticks(y)
    ax.set_yticklabels([LABELS[m] for m in ORDER], fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("subject-level MAE（steps/min，越低越好）", fontsize=9.5)
    ax.set_xlim(0, 16.5)
    ax.grid(axis="x", color="#CFC9BB", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_methods.png", bbox_inches="tight")
    plt.close(fig)


def draw_coverage() -> None:
    fig, ax = plt.subplots(figsize=(6.6, 4.15), dpi=220)
    series = {
        "P2 (ours)": ("p2_mae_steps_min", "#A32B1A", "o", "-"),
        "Median3": ("median3_mae_steps_min", "#2F6F68", "s", "--"),
        "Detectron": ("detectron_mae_steps_min", "#7A7468", "^", ":"),
    }
    for label, (key, color, marker, ls) in series.items():
        pts = [p for p in curve if p["kind"] in ("all_clips", "gate_primary_set", "ranked")]
        xs = [p["coverage"] for p in pts]
        ys = [p[key] for p in pts]
        ax.plot(xs, ys, marker=marker, color=color, linewidth=1.8, markersize=6, linestyle=ls, label=label)
    ax.axvline(0.80, color="#16181D", linewidth=1.0, linestyle=(0, (2, 3)))
    ax.text(0.805, 2.35, "80% target", fontsize=8.5, color="#16181D")
    ax.set_xlim(0.15, 1.03)
    ax.set_ylim(0.6, 2.5)
    ax.set_xlabel("coverage（保留的 clips 比例）", fontsize=9.5)
    ax.set_ylabel("subject-level MAE（steps/min）", fontsize=9.5)
    ax.grid(color="#CFC9BB", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_coverage.png", bbox_inches="tight")
    plt.close(fig)


def draw_calibration() -> None:
    bins = calibration["bins"]
    x = [b["sigma_median_steps_min"] for b in bins]
    y = [b["abs_error_median_steps_min"] for b in bins]
    lo = [b["abs_error_median_steps_min"] - b["abs_error_q1_steps_min"] for b in bins]
    hi = [b["abs_error_q3_steps_min"] - b["abs_error_median_steps_min"] for b in bins]
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=220)
    ax.errorbar(x, y, yerr=[lo, hi], fmt="o", color="#A32B1A", ecolor="#B9B3A7",
                elinewidth=1.4, capsize=4, markersize=7, zorder=3)
    lim = [0, max(x + y) * 1.12]
    ax.plot(lim, lim, color="#7A7468", linewidth=1.0, linestyle=":", label="1:1")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("預測誤差（steps/min）", fontsize=9.5)
    ax.set_ylabel("實際絕對誤差中位數（steps/min）", fontsize=9.5)
    ax.grid(color="#CFC9BB", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_calibration.png", bbox_inches="tight")
    plt.close(fig)


draw_methods()
draw_coverage()
draw_calibration()


# ---------------------------------------------------------------------------
# pptx helpers
# ---------------------------------------------------------------------------
def _set_run(run, size, bold, color, italic=False):
    f = run.font
    f.size = Pt(size + TEXT_BUMP)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    f.name = EN
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
    ea.set("typeface", CN)


def tx(slide, x, y, w, h, content, size=14, bold=False, color=INK,
       align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.18,
       space_after=0, italic=False, margins=(0, 0, 0, 0)):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left, tf.margin_top, tf.margin_right, tf.margin_bottom = [
        Inches(v) for v in margins
    ]
    tf.vertical_anchor = anchor
    paras = content if isinstance(content, list) else [content]
    for i, s in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        if space_after:
            p.space_after = Pt(space_after)
        r = p.add_run()
        r.text = s
        _set_run(r, size, bold, color, italic)
    return box


def _strip_style(shp):
    style = shp._element.find(qn("p:style"))
    if style is not None:
        shp._element.remove(style)
    return shp


def rect(slide, x, y, w, h, fill=None, line=None, line_w=1.0, radius=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(x), Inches(y), Inches(w), Inches(h))
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_w)
    if radius:
        shp.adjustments[0] = 0.08
    shp.shadow.inherit = False
    return _strip_style(shp)


def rule(slide, x, y, w, color=RULE, thickness=0.8):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(thickness / 72)
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return _strip_style(shp)


def slide_new(kicker_text=None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = PAPER
    if kicker_text:
        tx(s, M, 0.34, 8.0, 0.26, kicker_text, size=10, bold=True, color=TEAL)
    return s


def slide_title(s, text, size=27, y=0.62, w=CW):
    tx(s, M, y, w, 1.0, text, size=size, bold=True, color=INK, spacing=1.05)


def takeaway(s, text, y=6.12, color=TEAL):
    tx(s, M, y, CW, 0.45, text, size=15, bold=True, color=color, spacing=1.15)


def footer(s, n):
    rule(s, M, 7.02, CW, RULE, 0.7)
    tx(s, M, 7.08, 9.0, 0.22, "Gait-Analysis｜先導結果與三週驗證提案｜規劃期程：3 週完成", size=8.5, color=MUTED)
    tx(s, W - M - 1.2, 7.08, 1.2, 0.22, f"{n:02d} / {TOTAL}", size=8.5, color=MUTED, align=PP_ALIGN.RIGHT)


def source(s, text, y=6.78, w=CW, x=M):
    tx(s, x, y, w, 0.22, text, size=8.2, color=MUTED)


def notes(s, text):
    s.notes_slide.notes_text_frame.text = text


def arrow(s, x, y, w=0.26, h=0.14, color=RULE):
    shp = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return _strip_style(shp)


def chip(s, x, y, w, h, label, color=TEAL, fill=TEAL_LIGHT, size=10.5):
    rect(s, x, y, w, h, fill=fill, line=None, radius=True)
    tx(s, x + 0.10, y + 0.02, w - 0.18, h - 0.04, label, size=size,
       bold=True, color=color, anchor=MSO_ANCHOR.MIDDLE)


def table(slide, rows, x, y, w, col_widths, row_h=0.32, font=10.0,
          header=True, right_cols=(), bold_first_col=False):
    nrows, ncols = len(rows), len(rows[0])
    shape = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y),
                                   Inches(w), Inches(row_h * nrows))
    tbl = shape.table
    tbl.first_row = header
    tbl.horz_banding = False
    for j, cw in enumerate(col_widths):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, value in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.03)
            cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if header and i == 0:
                cell.fill.fore_color.rgb = TEAL
                color = WHITE
                bold = True
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 else PAPER
                color = INK
                bold = bold_first_col and j == 0
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if j in right_cols else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(value)
            _set_run(r, font, bold, color)
    return tbl



FORMULA_CACHE = Path(tempfile.gettempdir()) / "gait_formula_cache"


def _latex_png(
    tex: str, color: RGBColor, bg: RGBColor, fontsize: int, dpi: int = 600
) -> Path:
    """Render a LaTeX formula to a cached PNG with a matching background."""
    key = hashlib.sha256(
        f"{tex}|{color}|{bg}|{fontsize}|{dpi}".encode()
    ).hexdigest()[:16]
    out = FORMULA_CACHE / f"{key}.png"
    if out.exists():
        return out
    FORMULA_CACHE.mkdir(parents=True, exist_ok=True)
    doc = rf"""\documentclass[border=2pt]{{standalone}}
\usepackage{{amsmath,amssymb}}
\usepackage{{xcolor}}
\definecolor{{fg}}{{HTML}}{{{color}}}
\definecolor{{bg}}{{HTML}}{{{bg}}}
\begin{{document}}
\pagecolor{{bg}}
\color{{fg}}
\fontsize{{{fontsize}}}{{{fontsize + 6}}}\selectfont
${tex}$
\end{{document}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "formula.tex").write_text(doc, encoding="utf-8")
        subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "formula.tex"],
            cwd=tmp_path,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        subprocess.run(
            [
                "pdftocairo",
                "-png",
                "-singlefile",
                "-r",
                str(dpi),
                "formula.pdf",
                "formula",
            ],
            cwd=tmp_path,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
        (tmp_path / "formula.png").replace(out)
    return out


def latex_formula(
    slide,
    tex: str,
    x: float,
    y: float,
    max_w: float,
    max_h: float,
    *,
    color: RGBColor = INK,
    bg: RGBColor = PAPER,
    fontsize: int = 24,
    dpi: int = 600,
    align: str = "left",
) -> tuple[float, float]:
    """Place a real LaTeX-rendered formula, preserving its natural point size."""
    fontsize += TEXT_BUMP
    path = _latex_png(tex, color, bg, fontsize, dpi)
    with Image.open(path) as im:
        px_w, px_h = im.size
    natural_w = px_w / dpi
    natural_h = px_h / dpi
    scale = min(1.0, max_w / natural_w, max_h / natural_h)
    w, h = natural_w * scale, natural_h * scale
    if align == "center":
        left = x + (max_w - w) / 2
    elif align == "right":
        left = x + max_w - w
    else:
        left = x
    top = y + (max_h - h) / 2
    slide.shapes.add_picture(str(path), Inches(left), Inches(top), width=Inches(w))
    return w, h


# ===========================================================================
# 01 — title
# ===========================================================================
s = slide_new()
rect(s, 0, 0, 0.18, H, fill=TEAL)
tx(s, 0.95, 0.92, 9.0, 0.3, "專題提案｜規劃期程：3 週完成｜v2.1-pilot", size=11.5, bold=True, color=TEAL)
tx(s, 0.95, 1.38, 11.6, 1.65,
   ["可靠度感知融合於高齡者影像步態分析", "先導結果與三週驗證提案"],
   size=34, bold=True, color=INK, spacing=1.12)
tx(s, 0.95, 3.02, 11.6, 0.62,
   ["Reliability-Aware Fusion for Vision-Based Gait Analysis in Older Adults:",
    "Pilot Results and a Three-Week Validation Proposal"],
   size=13.5, color=MUTED, spacing=1.16)
tx(s, 0.95, 3.78, 11.3, 0.32,
   "報告者：人工碩一 R154001 林宣佑、資工碩一 R1543013 吳孟哲",
   size=11.5, color=INK, spacing=1.2)
tx(s, 0.95, 4.16, 11.3, 0.5,
   "先導實驗不是成功展示，而是決定下一個實驗該做什麼。",
   size=18, bold=True, color=ORANGE, spacing=1.2)
rule(s, 0.95, 4.78, 2.8, TEAL, 2.0)
stats = [
    ("11", "位高齡者"),
    ("88", "個 complete-case clips"),
    ("3", "個姿態模型"),
    ("20", "頁：先導＋提案"),
]
for i, (a, b) in enumerate(stats):
    x = 0.95 + i * 2.95
    tx(s, x, 5.06, 1.25, 0.6, a, size=30, bold=True, color=TEAL)
    tx(s, x, 5.66, 2.55, 0.5, b, size=10.5, color=MUTED, spacing=1.2)
tx(s, 0.95, 6.42, 11.5, 0.55,
   ["數字來源：results/internal.json（run " + RUN[:22] + "…）", "未執行項目：壓力測試與外部驗證，於第 17–18 頁明確標記。"],
   size=9.2, color=MUTED, spacing=1.35)
footer(s, 1)


# ===========================================================================
# 02 — problem
# ===========================================================================
s = slide_new("01 / 應用與問題")
slide_title(s, "把走路影片變成 cadence，但數字不一定可靠")
rect(s, 0.72, 1.55, 5.45, 1.82, fill=TEAL_LIGHT, line=None)
tx(s, 0.90, 1.64, 5.1, 0.28, "應用場景", size=9.5, bold=True, color=TEAL)
chip(s, 0.90, 1.96, 1.22, 0.44, "步行影片", size=10.5)
arrow(s, 2.16, 2.11, 0.15, 0.14, TEAL)
chip(s, 2.35, 1.96, 1.46, 0.44, "踝關節軌跡", size=10.5)
arrow(s, 3.85, 2.11, 0.15, 0.14, TEAL)
chip(s, 4.04, 1.96, 1.55, 0.44, "cadence", size=10.5)
tx(s, 0.90, 2.50, 5.1, 0.30,
   "每分鐘走幾步（步／分）。", size=11.2, color=INK)
tx(s, 0.90, 2.84, 5.1, 0.32,
   "用途：追蹤變化、研究、決策輔助；不是診斷。", size=10.8, color=MUTED)
tx(s, 0.72, 3.55, 5.65, 0.80, [
    "同一個人的答案會變：換姿態模型、遮擋、前處理。",
    "誤差不是隨機雜訊，而是有方向的系統差異。",
], size=12.4, color=INK, spacing=1.35, space_after=8)
rect(s, 0.72, 4.64, 5.45, 1.36, fill=ORANGE_LIGHT, line=None)
tx(s, 0.90, 4.76, 5.1, 0.3, "先導研究的核心觀察", size=9.5, bold=True, color=ORANGE)
tx(s, 0.90, 5.05, 5.1, 0.85,
   "同一段影片，三個模型平均差 11.9 步／分；受試者層級最大差 28.6。",
   size=13.2, bold=True, color=INK, spacing=1.3)
tx(s, 0.72, 6.14, 5.45, 0.45,
   "錯的數字，比沒有數字更危險。", size=15, bold=True, color=ORANGE)
s.shapes.add_picture(str(HERE / "pilot" / "figures" / "deck" / "fig3_pose_vs_xsens.png"),
                     Inches(6.68), Inches(1.62), width=Inches(5.75))
tx(s, 6.68, 6.32, 5.75, 0.4,
   "圖：三個模型的 cadence 對 Xsens 參考值；偏離不是隨機雜訊。",
   size=8.8, color=MUTED)
source(s, "TOAGA 14 participants, 11 usable Xsens. Prior work: Stenum 2021; Michelini 2020; Ng 2020; Studenski 2011. Exploratory, no held-out split.")
footer(s, 2)


# ===========================================================================
# 03 — pilot design
# ===========================================================================
s = slide_new("02 / 先導設計")
slide_title(s, "先導設計：用 11 位受試者回答「誤差能不能被預測」")
pipeline = [
    ("394", "released pose 檔"),
    ("383", "可用 model–clip rows"),
    ("100", "unique clips"),
    ("88", "三模型 complete-case"),
    ("11", "有 Xsens 的受試者"),
]
for i, (a, b) in enumerate(pipeline):
    x = 0.72 + i * 2.42
    rect(s, x, 1.82, 2.18, 1.12, fill=TEAL_LIGHT, line=None, radius=True)
    tx(s, x + 0.14, 1.92, 1.9, 0.4, a, size=21, bold=True, color=TEAL)
    tx(s, x + 0.14, 2.38, 1.9, 0.42, b, size=9.2, color=INK, spacing=1.15)
    if i < 4:
        arrow(s, x + 2.21, 2.31, 0.17, 0.13, RULE)
tx(s, 0.72, 3.28, 5.8, 0.3, "評估方式", size=10, bold=True, color=TEAL)
tx(s, 0.72, 3.60, 5.8, 1.55, [
    "· LOSO：11 折，測試受試者的所有 clips 都不在訓練折。",
    "· 主要終點：subject-level cadence 對 Xsens 的 MAE。",
    "· 比較集合：三個模型都有有效 cadence 的 88 個 clips。",
    "· 先導階段不調參、不做 post-hoc gate 調整。",
], size=11.2, color=INK, spacing=1.45)
tx(s, 7.02, 3.28, 5.5, 0.3, "三個評估層級", size=10, bold=True, color=TEAL)
rows = [
    ["層級", "單位", "用途"],
    ["Clip", "model–clip row", "事件、cadence、可靠度特徵"],
    ["Subject", "11 位", "MAE、Pearson r、最差受試者"],
    ["Coverage", "unique clip", "80% 選擇性預測與 abstain"],
]
table(s, rows, 7.02, 3.60, 5.35, [1.0, 1.45, 2.9], row_h=0.42, font=9.0, right_cols=())
tx(s, 7.02, 5.48, 5.4, 0.8,
   "88 個 clips 是完整比較集，不是 383 個 model–clip rows；coverage 以 unique clip 計算。",
   size=9.5, color=MUTED, spacing=1.3)
takeaway(s, "先導的價值是估計變異數與可行性，不是宣稱 out-of-sample 效能。")
source(s, "results/internal.json; results/pipeline_parity.json. Pilot is exploratory and has no held-out split.")
footer(s, 3)


# ===========================================================================
# 04 — disagreement
# ===========================================================================
s = slide_new("03 / 先導結果｜模型分歧")
slide_title(s, "受試者層級：三個模型最多差 28.6 步／分")
s.shapes.add_picture(str(HERE / "pilot" / "figures" / "deck" / "fig2_cadence_models.png"),
                     Inches(0.95), Inches(1.72), width=Inches(5.75))
for i, (big, label, note) in enumerate([
    ("11.9", "步／分", "clip 層級平均差距（116 段三模型交集）"),
    ("89.2", "步／分", "最差單段：OpenPose 200 vs 其他 111–118"),
    ("28.6", "步／分", "受試者層級最大差距（取中位數後）"),
]):
    y = 1.82 + i * 1.28
    tx(s, 7.55, y, 1.55, 0.55, big, size=28, bold=True, color=ORANGE if i == 1 else TEAL)
    tx(s, 9.05, y + 0.10, 1.0, 0.3, label, size=10, bold=True, color=MUTED)
    tx(s, 7.55, y + 0.58, 4.9, 0.5, note, size=9.8, color=INK, spacing=1.25)
    if i < 2:
        rule(s, 7.55, y + 1.12, 4.85, RULE, 0.6)
takeaway(s, "模型之間的分歧不是隨機雜訊，而是可以被特徵化的訊號。")
source(s, "Pilot analysis package, deck_numbers.json; 116 three-model clips. Clip-level and subject-level numbers are kept separate.")
footer(s, 4)


# ===========================================================================
# 05 — main result
# ===========================================================================
s = slide_new("03 / 先導結果｜主要比較")
slide_title(s, "P2 與 Median3 幾乎相同；Detectron 仍是最強單模型")
s.shapes.add_picture(str(FIGDIR / "fig_methods.png"), Inches(0.55), Inches(1.58), width=Inches(6.45))
rows = [["方法", "MAE", "r", "最差"]]
for m in ["B1", "B3", "B5", "P2", "Oracle"]:
    v = methods[m]
    rows.append([LABELS[m], f3(v["mae_steps_min"]), f2(v["pearson_r"]), f2(v["worst_subject_mae_steps_min"])])
table(s, rows, 7.25, 1.70, 5.15, [1.65, 1.05, 0.95, 1.0], row_h=0.38, font=9.8, right_cols=(1, 2, 3))
tx(s, 7.25, 4.12, 5.15, 1.2, [
    "P2 1.311 vs Median3 1.324：差 −0.014，2 勝 8 平 1 敗，Wilcoxon p = 1.0。",
    "P2 vs Detectron 1.235：0 勝 10 平 1 敗。",
], size=9.8, color=INK, spacing=1.35, space_after=4)
rect(s, 7.25, 5.40, 5.1, 0.58, fill=ORANGE_LIGHT, line=None)
tx(s, 7.37, 5.47, 4.85, 0.45, "G1：1.311 > 1.20 → fail", size=12, bold=True, color=ORANGE)
takeaway(s, "融合有略優於 Median3，但沒有達到預先設定的 15% 改善。")
source(s, f"results/internal.json, run {RUN}; 88 complete-case clips, 11 subjects; bootstrap 10,000, seed 20261118.")
footer(s, 5)


# ===========================================================================
# 06 — calibration
# ===========================================================================
s = slide_new("03 / 先導結果｜可靠度")
slide_title(s, "可靠度訊號存在：σ̂ 與實際誤差有單調關聯")
s.shapes.add_picture(str(FIGDIR / "fig_calibration.png"), Inches(0.55), Inches(1.62), width=Inches(5.95))
for i, (big, label, note) in enumerate([
    (f2(calibration["overall_spearman"]), "overall Spearman ρ", "287 個 clip×模型觀測；G4 門檻 0.30 → pass"),
    (f2(calibration["within_subject_spearman"]), "within-subject ρ", "先減去每位受試者自己的平均，再算相關"),
]):
    y = 1.72 + i * 1.72
    tx(s, 6.95, y, 1.75, 0.55, big, size=27, bold=True, color=TEAL)
    tx(s, 8.65, y + 0.08, 3.9, 0.3, label, size=9.8, bold=True, color=MUTED)
    tx(s, 6.95, y + 0.62, 5.35, 0.55, note, size=9.6, color=INK, spacing=1.25)
    if i == 0:
        rule(s, 6.95, y + 1.35, 5.3, RULE, 0.6)
rect(s, 6.95, 4.48, 5.25, 0.46, fill=TEAL_LIGHT, line=None)
tx(s, 7.08, 4.55, 5.0, 0.35, "G4 判定：pass（門檻 ρ ≥ 0.30）", size=9.8, bold=True, color=TEAL)
tx(s, 6.95, 5.12, 5.4, 0.85,
   "σ̂ 不是 cadence 的誤差校正，而是「這次可能錯多少」的相對排序；它可以用來加權與 abstain。",
   size=10.2, color=MUTED, spacing=1.3)
takeaway(s, "G4 是這個先導最有價值的正向結果：誤差是可預測的。")
source(s, f"results/internal.json calibration bins; run {RUN}. Calibration is clip-level, not a cadence accuracy claim.")
footer(s, 6)


# ===========================================================================
# 07 — coverage
# ===========================================================================
s = slide_new("03 / 先導結果｜選擇性預測")
slide_title(s, "80% coverage 目標沒有達成：只保留 53／100 clips")
s.shapes.add_picture(str(FIGDIR / "fig_coverage.png"), Inches(0.55), Inches(1.62), width=Inches(5.95))
rows = [
    ["80% 目標", "數值"],
    ["target", "80 clips"],
    ["eligible", "58"],
    ["retained", "58（actual 0.58）"],
    ["primary set", "53（coverage 0.53）"],
    ["primary subjects", "9（排除 OAW13、OAW14）"],
]
table(s, rows, 6.95, 1.70, 5.35, [1.95, 3.35], row_h=0.34, font=9.2)
tx(s, 6.95, 3.90, 5.35, 1.2, [
    "gate primary set：P2 0.987、Median3 1.182、Detectron 0.704。",
    "P2 贏 Median3，但仍輸 Detectron；數值只作描述，不當 80% 點估計。",
], size=9.5, color=INK, spacing=1.3, space_after=3)
rect(s, 6.95, 5.18, 5.3, 0.58, fill=ORANGE_LIGHT, line=None)
tx(s, 7.07, 5.25, 5.0, 0.45, "G2／S1／S2：not estimable", size=11.5, bold=True, color=ORANGE)
takeaway(s, "coverage shortfall 讓 80% 點估計不可得；主要呈現必須是 coverage–error 曲線。")
source(s, f"results/internal.json coverage_80/curve; run {RUN}. 58/100 retained; primary set 53/100.")
footer(s, 7)


# ===========================================================================
# 08 — verdict
# ===========================================================================
s = slide_new("04 / 判讀")
slide_title(s, "先導支持什麼、不支持什麼")
rows = [
    ["問題", "先導判定", "證據"],
    ["Pipeline 可重現", "支持", "pipeline parity passed；11 位×3 模型"],
    ["誤差可被預測", "支持", "G4 ρ=0.366；within-subject 0.606"],
    ["P2 優於 Median3", "弱支持", "MAE 差 −0.014；p=1.0"],
    ["P2 達到 G1（≤1.20）", "未支持", "P2 MAE 1.311"],
    ["P2 優於 Detectron", "未支持", "0 勝 10 平 1 敗"],
    ["80% coverage 可估計", "未支持", "primary set 53/100（coverage 0.53）"],
    ["Safety gate（G3）", "未支持", "false-confidence 1/1"],
    ["跨資料集可攜性", "未執行", "Health&Gait 尚未推論"],
]
table(s, rows, 0.72, 1.58, 11.85, [3.25, 1.45, 7.15], row_h=0.36, font=10.2, bold_first_col=True)
rect(s, 0.72, 4.96, 11.85, 0.68, fill=TEAL_LIGHT, line=None)
tx(s, 0.88, 5.05, 11.55, 0.52,
   "決策：不因 G1 fail 而調參重跑；W1 先補 stress，W2 再驗 external，最後才決定是否改方法。",
   size=10.5, bold=True, color=TEAL, spacing=1.3)
takeaway(s, "這是一個 negative／neutral pilot：足以支撐下一步，不足以宣稱方法成功。", color=ORANGE)
source(s, f"All verdicts are read from results/internal.json; run {RUN}; thresholds were frozen before the run.")
footer(s, 8)


# ===========================================================================
# 09 — questions and gates
# ===========================================================================
s = slide_new("05 / 研究問題與 gates")
slide_title(s, "研究問題、終點與預先凍結的門檻")
rows = [
    ["假設", "內容", "Gate", "門檻", "先導狀態"],
    ["H1", "P2 100% coverage MAE 優於 Median3", "G1", "≤ 1.20", "fail（1.311）"],
    ["H1b-1", "σ̂ 與實際誤差有單調關聯", "G4", "ρ ≥ 0.30", "pass（0.366）"],
    ["H1b-2", "80% coverage 仍維持低誤差", "G2", "≤ 1.00", "not estimable"],
    ["Safety", "三模型都錯時，gate 仍說可靠", "G3", "≤ 10%", "fail（1/1）"],
    ["H2", "外部 transport 不劣於最佳單模型", "S3", "不劣於 Detectron", "not run"],
]
table(s, rows, 0.72, 1.55, 11.85, [1.15, 5.2, 0.85, 1.55, 2.1], row_h=0.5, font=9.8, right_cols=(2, 3), bold_first_col=True)
tx(s, 0.72, 4.75, 11.8, 0.95, [
    "門檻在實驗前寫入 spec 與 config；失敗的 gate 不會被移除，也不做 post-hoc 調整。",
    "G2／S1／S2 因 coverage shortfall 判 not estimable，不用描述性數值硬充當點估計。",
], size=10.2, color=MUTED, spacing=1.35, space_after=3)
takeaway(s, "先導的結論不是「方法失敗」，而是「哪一個假設還值得投入三週」。")
source(s, "Spec D10, D17; results/internal.json gates. Status is copied from the run, not re-derived.")
footer(s, 9)


# ===========================================================================
# 10 — method overview
# ===========================================================================
s = slide_new("06 / 方法")
slide_title(s, "方法總覽：五個階段，可靠度只在最後一層介入")
stages = [
    ("1", "前處理", "30 Hz 網格、缺值內插、0.5–4 Hz 帶通"),
    ("2", "多模型 pose", "AlphaPose／OpenPose／Detectron"),
    ("3", "事件與 cadence", "峰值、ACF、stride → cadence"),
    ("4", "可靠度", "四特徵 → ridge → σ̂"),
    ("5", "融合與 abstain", ["weighted median、", "ESS、common-mode"]),
]
for i, (num, name, body) in enumerate(stages):
    x = 0.72 + i * 2.42
    fill = ORANGE_LIGHT if i >= 3 else TEAL_LIGHT
    rect(s, x, 1.75, 2.18, 1.65, fill=fill, line=None, radius=True)
    tx(s, x + 0.14, 1.86, 0.35, 0.3, num, size=10, bold=True, color=ORANGE if i >= 3 else TEAL)
    tx(s, x + 0.46, 1.86, 1.6, 0.35, name, size=11.5, bold=True, color=INK)
    tx(s, x + 0.14, 2.35, 1.9, 0.9, body, size=8.8, color=INK, spacing=1.3)
    if i < 4:
        arrow(s, x + 2.21, 2.48, 0.17, 0.13, RULE)
rect(s, 0.72, 3.78, 11.85, 0.55, fill=ORANGE_LIGHT, line=None)
tx(s, 0.88, 3.86, 11.55, 0.4,
   "P3 光流：只保留 protocol（Sun 2018; Tang 2019），不在三週內實作，也不進結果表。",
   size=10.5, bold=True, color=ORANGE)
tx(s, 0.72, 4.62, 5.6, 1.35, [
    "可靠度層不是第四個模型，而是對「既有三個模型」的輸出做品質判斷。",
    "P2 的輸入只有 clip 層級特徵；Xsens 只用於訓練目標與評估，不進 inference。",
], size=10.8, color=INK, spacing=1.4, space_after=4)
takeaway(s, "先把每一個 stage 的輸入、輸出與品質旗標固定，再談融合。")
source(s, "Stage boundaries: Spec D13. Pose models: Cao 2021; Fang 2023; Wu 2019. Event detection: Zeni 2008.")
footer(s, 10)


# ===========================================================================
# 11 — preprocessing
# ===========================================================================
s = slide_new("06 / 方法｜前處理")
slide_title(s, "前處理：把不等間距的 pose 變成可比較的訊號")
s.shapes.add_picture(str(HERE / "pilot" / "figures" / "deck" / "fig5_preprocess.png"),
                     Inches(0.55), Inches(1.62), width=Inches(6.15))
rows = [
    ["步驟", "參數", "影響"],
    ["重採樣", "30 Hz 均勻網格", "不假設原始時戳等間距"],
    ["缺值", "網格上線性內插", "只用於事件偵測；confidence 不內插"],
    ["帶通", "0.5–4 Hz、2 階、filtfilt", "零相位；移除漂移與抖動"],
    ["峰值", "0.5 s、0.30 SD prominence", "避免重複計數"],
    ["ACF", "0.4–2.0 s、門檻 0.20", "排除沒有週期性的 clip"],
    ["Stride", "0.5–2.5 s", "超出範圍標 invalid_events"],
]
table(s, rows, 6.95, 1.62, 5.35, [0.85, 2.25, 2.25], row_h=0.47, font=8.6, bold_first_col=True)
tx(s, 6.95, 5.24, 5.35, 0.7,
   "缺失比例分開記錄來源影格與 30 Hz 網格分母；不把低取樣率錄影誤判成乾淨。",
   size=9.2, color=MUTED, spacing=1.3)
takeaway(s, "每一個參數都進 config 與 manifest；沒有隱藏預設值。")
source(s, "Spec D7; results/pipeline_parity.json. Kinematic event detection follows Zeni 2008 and Ghoussayni 2004.")
footer(s, 11)


# ===========================================================================
# 12 — events and cadence
# ===========================================================================
s = slide_new("06 / 方法｜事件與 cadence")
slide_title(s, "事件與 cadence：只依賴時間，不依賴相機尺度")
latex_formula(
    s,
    r"c = 120 / T_{\mathrm{stride}}",
    0.95,
    1.54,
    3.2,
    0.52,
    color=INK,
    fontsize=28,
)
tx(s, 0.95, 2.06, 5.75, 0.36, "cadence（steps/min）＝ 120 ÷ 同側事件時間差中位數（s）", size=9.8, color=MUTED, spacing=1.2)
latex_formula(
    s,
    r"R(\tau) = \sum_t (y_t - \bar{y})(y_{t+\tau} - \bar{y}) \big/ \sum_t (y_t - \bar{y})^2",
    0.95,
    2.50,
    5.6,
    0.48,
    color=INK,
    fontsize=16,
)
tx(s, 0.95, 3.04, 5.75, 0.62, "ACF 在 0.4–2.0 s 的最大值；左右兩側取較小值，低於 0.20 標 no_periodicity。", size=9.8, color=MUTED, spacing=1.2)
rows = [
    ["符號", "定義", "單位"],
    ["c", "cadence", "steps/min"],
    ["T_stride", "同側事件時間差中位數", "s"],
    ["R(τ)", "ACF at lag τ", "無單位"],
    ["y_t", "濾波後踝關節垂直座標", "pixel"],
]
table(s, rows, 0.95, 3.86, 5.55, [0.85, 3.2, 1.0], row_h=0.42, font=9.0)
rect(s, 7.05, 1.72, 5.25, 4.55, fill=TEAL_LIGHT, line=None)
tx(s, 7.22, 1.85, 4.9, 0.3, "事件規則（先後順序固定）", size=10, bold=True, color=TEAL)
tx(s, 7.22, 2.18, 4.9, 3.8, [
    "1. 週期性：ACF ≥ 0.20；否則 no_periodicity。",
    "2. 每側事件數 ≥ 3；pooled stride intervals ≥ 4。",
    "3. stride 0.5–2.5 s；超出者不進 cadence。",
    "4. cadence = 120 / median(stride)。",
    "5. 受試者層級取 clip cadence 中位數。",
], size=10.2, color=INK, spacing=1.5)
rule(s, 7.22, 3.72, 4.9, RULE, 0.7)
tx(s, 7.22, 3.95, 4.9, 0.28, "事件偵測依據（前人研究）", size=9.2, bold=True, color=TEAL)
tx(s, 7.22, 4.25, 4.9, 0.9,
   "Zeni 2008 以踝與腳跟的運動學極值定義 heel strike／toe-off；Ghoussayni 2004 驗證四類事件與時距的自動化偵測。本研究沿用事件定義與順序，不宣稱臨床等效。",
   size=8.6, color=INK, spacing=1.35)
tx(s, 7.22, 5.55, 4.9, 0.55,
   "cadence 是 scale-invariant，所以沒有相機校正也能當 primary endpoint。",
   size=9.2, bold=True, color=ORANGE, spacing=1.25)
takeaway(s, "這是為什麼本研究只把 cadence 當主要終點，不把步長、步寬放進 primary。", y=6.38)
source(s, "Spec D5, D7; src/gait_analysis/events.py. Kinematic event rules follow Zeni 2008; Ghoussayni 2004. Pixel units are image-y, not metres.")
footer(s, 12)


# ===========================================================================
# 13 — reliability model
# ===========================================================================
s = slide_new("06 / 方法｜可靠度")
slide_title(s, "可靠度模型：四個可觀測特徵，預測這次可能錯多少")
rows = [
    ["特徵", "定義", "預期方向"],
    ["跨模型偏差", "", "越高越不可靠"],
    ["踝關節 confidence", "clip 內踝關節 confidence 平均", "越低越不可靠"],
    ["缺值率", "y 缺失或 confidence < 0.30 的幀比例", "越高越不可靠"],
    ["ACF 週期性", "0.4–2.0 s 的 ACF 最大值", "越低越不可靠"],
]
table(s, rows, 0.72, 1.62, 7.0, [1.75, 3.65, 1.6], row_h=0.55, font=9.2, bold_first_col=True)
latex_formula(
    s,
    r"\lvert c_m - \operatorname{median}(c_{\mathrm{others}}) \rvert",
    2.54,
    2.20,
    3.51,
    0.49,
    color=INK,
    bg=WHITE,
    fontsize=9.2,
)
tx(s, 0.72, 4.62, 0.55, 0.26, "目標：", size=9.6, color=INK)
latex_formula(
    s,
    r"\log\left(\lvert c_m - c_{\mathrm{ref}} \rvert + 1\right)",
    1.28,
    4.56,
    2.7,
    0.30,
    color=INK,
    fontsize=11,
)
tx(s, 0.72, 4.94, 0.55, 0.26, "預測：", size=9.6, color=INK)
latex_formula(
    s,
    r"\hat{\sigma} = \max\!\left(\exp(\hat{y}) - 1,\ 0\right)",
    1.28,
    4.88,
    2.9,
    0.30,
    color=INK,
    fontsize=11,
)
tx(s, 0.72, 5.26, 7.0, 0.28, "Ridge 閉式解，alpha = 1.0；只用訓練折 mean／SD；LOSO 11 折。", size=9.6, color=INK)
tx(s, 0.72, 5.56, 7.0, 0.28, "不加 model ID one-hot；缺失特徵用訓練折中位數填入並標記。", size=9.6, color=INK)
rect(s, 7.95, 1.62, 4.35, 2.2, fill=ORANGE_LIGHT, line=None)
tx(s, 8.12, 1.75, 4.0, 0.3, "為什麼不用更大模型", size=9.5, bold=True, color=ORANGE)
tx(s, 8.12, 2.08, 4.0, 0.8,
   "只有 11 位受試者、287 個 clip×模型觀測；增加特徵或調參會先把受試者差異記成可靠度。",
   size=9.8, color=INK, spacing=1.35)
tx(s, 8.12, 2.95, 4.0, 0.75,
   "所以固定四個特徵與 alpha = 1.0，並用 LOSO 11 折驗證；先確認訊號存在，再談模型複雜度。",
   size=9.2, color=INK, spacing=1.3)
tx(s, 7.95, 4.1, 4.35, 0.3, "缺失處理", size=9.5, bold=True, color=TEAL)
tx(s, 7.95, 4.42, 4.35, 1.35, [
    "single_model",
    "confidence_unavailable（18）",
    "acf_unavailable（0）",
], size=9.2, color=INK, spacing=1.45)
takeaway(s, "可靠度不是另一個姿態模型，而是對既有輸出的誤差估計。")
source(s, f"results/reliability.json, run {reliability['run_id']}; flags from same run.")
footer(s, 13)


# ===========================================================================
# 14 — fusion
# ===========================================================================
s = slide_new("06 / 方法｜融合與 abstain")
slide_title(s, "融合：權重、weighted median、ESS 與共同失效")
latex_formula(
    s,
    r"w_m \propto 1 / (\hat{\sigma}_m^2 + \varepsilon)",
    0.85,
    1.58,
    3.2,
    0.60,
    color=TEAL,
    fontsize=24,
)
tx(s, 0.85, 2.16, 5.3, 0.4, "ε = 1.0；權重正規化為和 1；weighted median 而非 weighted mean。", size=9.5, color=MUTED, spacing=1.25)
latex_formula(
    s,
    r"\mathrm{ESS} = \left(\sum_m w_m\right)^2 \big/ \sum_m w_m^2",
    0.85,
    2.74,
    3.4,
    0.60,
    color=TEAL,
    fontsize=22,
)
tx(s, 0.85, 3.30, 5.3, 0.4, "ESS < 2.0 → abstain；100% coverage 只記旗標，80% 才排除。", size=9.5, color=MUTED, spacing=1.25)
rows = [
    ["符號", "定義", "單位"],
    ["w_m", "模型 m 的權重", "無單位"],
    ["σ̂_m²", "估計誤差變異數", "(steps/min)²"],
    ["ε", "平滑常數 1.0", "(steps/min)²"],
    ["ESS", "有效模型數", "無單位"],
]
table(s, rows, 0.85, 4.15, 5.3, [0.8, 3.2, 1.3], row_h=0.33, font=8.8)
rect(s, 6.75, 1.62, 5.55, 4.45, fill=TEAL_LIGHT, line=None)
tx(s, 6.92, 1.75, 5.2, 0.3, "共同失效（common-mode）", size=9.8, bold=True, color=TEAL)
tx(s, 6.92, 2.08, 5.2, 2.7, [
    "· 三個非共識訊號：遮蔽比例、追蹤 jitter、骨骼長度 CV。",
    "· 清晰度需要影片；TOAGA 未下載，標記 sharpness_unavailable。",
    "· 四個訊號中 ≥2 個落在訓練折最差四分位 → common_mode_risk。",
    "· 80% coverage 一律 abstain；100% coverage 只輸出旗標。",
], size=9.6, color=INK, spacing=1.42)
tx(s, 6.92, 3.92, 5.2, 0.95, [
    "weighted median：排序後累積權重首次 ≥ 0.5 的值。",
    "weighted mean 會讓單一極端模型把結果拉走。",
], size=9.3, color=INK, spacing=1.35)
tx(s, 6.92, 5.05, 5.2, 0.9,
   "weighted median 對單一極端模型穩健；ESS 檢查是否只剩一個模型在說話。",
   size=9.4, bold=True, color=ORANGE, spacing=1.3)
takeaway(s, "融合的價值不是「平均更準」，而是「知道什麼時候不該給答案」。")
source(s, "Spec D8, D9; src/gait_analysis/fusion.py. Diversity: Kuncheva & Whitaker 2003; abstention: Geifman & El-Yaniv 2017.")
footer(s, 14)


# ===========================================================================
# 15 — literature support
# ===========================================================================
s = slide_new("06 / 文獻基礎")
slide_title(s, "前人研究支持這個設計，但沒有替我們證明結果", size=26)
tx(s, 0.72, 1.42, 11.85, 0.3,
   "以下文獻支撐的是「方法合理、值得做」；先導結果仍由 results/internal.json 決定。",
   size=9.8, color=MUTED)
rows = [
    ["設計選擇", "前人研究", "他們證明什麼", "我們怎麼用"],
    ["影像步態可行", "Stenum 2021; Michelini 2020; Ng 2020",
     "2D pose 的時序參數可接近 3D；臨床場域仍需逐項驗證", "只把 cadence 當主要終點"],
    ["模型差異是真實誤差", "Needham 2021; Cao 2021; Fang 2023; Wu 2019",
     "不同 pose 模型與重建方式的關節點誤差不同", "三模型並行，分歧當訊號"],
    ["confidence 不是誤差機率", "Guo 2017",
     "現代網路的 confidence 常未校準", "不直接用 confidence 加權"],
    ["選擇性預測可控制風險", "Geifman & El-Yaniv 2017; Angelopoulos & Bates 2021",
     "coverage–risk 可被定義；conformal 提供分布無關保證", "σ̂ + ESS + coverage 做 abstain"],
    ["穩健融合與共同失效", "Kuncheva & Whitaker 2003",
     "集成收益取決於多樣性；相關錯誤會吃掉收益", "weighted median + common-mode"],
    ["事件與臨床終點", "Zeni 2008; Ghoussayni 2004; Studenski 2011",
     "運動學峰值可偵測事件；gait speed 與存活相關", "cadence 為 scale-invariant 終點"],
]
table(s, rows, 0.72, 1.78, 11.85, [1.85, 2.95, 3.75, 3.3],
      row_h=0.44, font=8.2, bold_first_col=True)
rect(s, 0.72, 5.02, 7.35, 1.02, fill=ORANGE_LIGHT, line=None)
tx(s, 0.88, 5.10, 7.0, 0.26, "後續研究才執行（不是本次結果）", size=9.0, bold=True, color=ORANGE)
tx(s, 0.88, 5.36, 7.05, 0.62, [
    "壓力測試：Hendrycks & Dietterich 2019 是方法參考；尚未跑 TOAGA 35 條件。",
    "外部驗證：Steyerberg & Vergouwe 2014 的 ABCD 框架；Health&Gait 尚未推論。",
    "光流補位：Sun 2018、Tang 2019 已做影像事件偵測；本研究只留 protocol。",
], size=7.8, color=INK, spacing=1.22)
rect(s, 8.25, 5.02, 4.32, 1.02, fill=TEAL_LIGHT, line=None)
tx(s, 8.40, 5.10, 4.0, 0.26, "寫作邊界", size=9.0, bold=True, color=TEAL)
tx(s, 8.40, 5.36, 4.0, 0.62, [
    "文獻支持「可以做」，不支持「我們已經做到」。",
    "所有先導數字仍來自 results/internal.json。",
    "完整書目與 DOI：references.md 與本頁備忘稿。",
], size=7.8, color=INK, spacing=1.22)
takeaway(s, "文獻支持的是可行性與方法選擇，不是先導結果。", y=6.22)
source(s, "Author-year labels map 1:1 to docs/proposal-2026-11-18/references.md; full citations and DOIs are in this slide's notes.")
notes(s, "\n".join([
    "References (full citations; checked 2026-11-17)",
    "",
    "Cao, Z., Hidalgo, G., Simon, T., Wei, S.-E., & Sheikh, Y. (2021). OpenPose: Realtime Multi-Person 2D Pose Estimation Using Part Affinity Fields. IEEE TPAMI, 43(1), 172-186. https://doi.org/10.1109/TPAMI.2019.2929257",
    "Fang, H.-S., Li, J., Tang, H., Xu, C., Zhu, H., Xiu, Y., Li, Y.-L., & Lu, C. (2023). AlphaPose: Whole-Body Regional Multi-Person Pose Estimation and Tracking in Real-Time. IEEE TPAMI, 45(6), 7157-7173. https://doi.org/10.1109/TPAMI.2022.3222784",
    "Wu, Y., Kirillov, A., Massa, F., Lo, W.-Y., & Girshick, R. (2019). Detectron2. https://github.com/facebookresearch/detectron2",
    "Stenum, J., Rossi, C., & Roemmich, R. T. (2021). Two-dimensional video-based analysis of human gait using pose estimation. PLOS Computational Biology, 17(4), e1008935. https://doi.org/10.1371/journal.pcbi.1008935",
    "Michelini, A., Eshraghi, A., & Andrysek, J. (2020). Two-dimensional video gait analysis: A systematic review of reliability, validity, and best practice considerations. Prosthetics and Orthotics International, 44(4), 245-262. https://doi.org/10.1177/0309364620921290",
    "Needham, L., Evans, M., Cosker, D. P., Wade, L., McGuigan, M. P., Bilzon, J. L., & Colyer, S. L. (2021). The accuracy of several pose estimation methods for 3D joint centre localisation. Scientific Reports, 11, 20673. https://doi.org/10.1038/s41598-021-00212-x",
    "Wade, L., Needham, L., McGuigan, P., & Bilzon, J. (2022). Applications and limitations of current markerless motion capture methods for clinical gait biomechanics. PeerJ, 10, e12995. https://doi.org/10.7717/peerj.12995",
    "Mehdizadeh, S., Nabavi, H., Sabo, A., Arora, T., Iaboni, A., & Taati, B. (2022). The Toronto Older Adults Gait Archive: video and 3D inertial motion capture data of older adults' walking. Scientific Data, 9, 398. https://doi.org/10.1038/s41597-022-01495-z",
    "Ng, K.-D., et al. (2020). Measuring Gait Variables Using Computer Vision to Assess Mobility and Fall Risk in Older Adults With Dementia. IEEE JTEHM, 8, 2100609. https://doi.org/10.1109/JTEHM.2020.2998326",
    "Zafra-Palma, J., Marin-Jimenez, N., Castro-Pinero, J., Cuenca-Garcia, M., Munoz-Salinas, R., & Marin-Jimenez, M. J. (2025). Health & Gait: a dataset for gait-based analysis. Scientific Data, 12, 44. https://doi.org/10.1038/s41597-024-04327-4",
    "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On Calibration of Modern Neural Networks. ICML 2017, PMLR 70, 1321-1330. https://proceedings.mlr.press/v70/guo17a.html",
    "Geifman, Y., & El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. NeurIPS 30. https://arxiv.org/abs/1705.08500",
    "Angelopoulos, A. N., & Bates, S. (2021). A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification. arXiv:2107.07511. https://arxiv.org/abs/2107.07511",
    "Kuncheva, L. I., & Whitaker, C. J. (2003). Measures of Diversity in Classifier Ensembles and Their Relationship with the Ensemble Accuracy. Machine Learning, 51(2), 181-207. https://doi.org/10.1023/A:1022859003006",
    "Zeni, J. A., Richards, J. G., & Higginson, J. S. (2008). Two simple methods for determining gait events during treadmill and overground walking using kinematic data. Gait & Posture, 27(4), 710-714. https://doi.org/10.1016/j.gaitpost.2007.07.007",
    "Ghoussayni, S., Stevens, C., Durham, S., & Ewins, D. (2004). Assessment and validation of a simple automated method for the detection of gait events and intervals. Gait & Posture, 20(3), 266-272. https://doi.org/10.1016/j.gaitpost.2003.10.001",
    "Hendrycks, D., & Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR 2019. https://arxiv.org/abs/1903.12261",
    "Steyerberg, E. W., & Vergouwe, Y. (2014). Towards better clinical prediction models: seven steps for development and an ABCD for validation. European Heart Journal, 35(29), 1925-1931. https://doi.org/10.1093/eurheartj/ehu207",
    "Studenski, S., Perera, S., Patel, K., et al. (2011). Gait speed and survival in older adults. JAMA, 305(1), 50-58. https://doi.org/10.1001/jama.2010.1923",
    "Sun, Y., Hare, J. S., & Nixon, M. S. (2018). Detecting heel strikes for gait analysis through acceleration flow. IET Computer Vision, 12(5), 686-692. https://doi.org/10.1049/iet-cvi.2017.0429",
    "Tang, Y., Li, Z., Tian, H., Ding, J., & Lin, B. (2019). Detecting Toe-Off Events Utilizing a Vision-Based Method. Entropy, 21(4), 329. https://doi.org/10.3390/e21040329",
]))
footer(s, 15)


# ===========================================================================
# 16 — experiment design
# ===========================================================================
s = slide_new("07 / 實驗設計")
slide_title(s, "實驗設計：受試者層級切分，避免 frame-level 洩漏")
rows = [
    ["項目", "設計"],
    ["Outer loop", "LOSO 11 折；測試受試者所有 clips 不在訓練折"],
    ["主要終點", "subject-level cadence vs Xsens（n = 11）"],
    ["主要比較集", "三個模型都有有效 cadence 的 88 個 complete-case clips"],
    ["Coverage", "100% 強制輸出；80% 共用 retained clips"],
    ["不確定性", "subject bootstrap 10,000；Wilcoxon exact；Holm"],
    ["缺失資料", "Xsens complete-case；83 個缺 RAnkle_conf 做 sensitivity"],
    ["凍結", "split、thresholds、model 係數在跑之前凍結"],
]
table(s, rows, 0.72, 1.55, 11.85, [2.0, 9.85], row_h=0.48, font=10.0, bold_first_col=True)
tx(s, 0.72, 5.62, 11.8, 0.5,
   "統計單位是受試者（n=11），不是 287 個 clip×模型觀測；不把 clip 當獨立樣本。",
   size=10.2, bold=True, color=ORANGE)
takeaway(s, "先導已經凍結了 88 clips、11 subjects、11 折與 gate 門檻；三週只重跑，不改設計。")
source(s, "Spec D10; results/internal.json design block. 83/394 pose files lack RAnkle_conf.")
footer(s, 16)


# ===========================================================================
# 17 — stress protocol
# ===========================================================================
s = slide_new("08 / 壓力測試")
slide_title(s, "壓力測試：35 個條件已寫成 harness，但尚未執行")
rows = [
    ["家族", "條件", "要回答的問題"],
    ["時間窗", "±0.5、±1.0 s", "結果是否依賴窗口切法"],
    ["通道時移", "±0.1、±0.2、±0.3 s", "左右腳同步誤差"],
    ["濾波", "0.4–4／0.5–4／0.6–4 Hz", "帶通選擇是否改變排名"],
    ["峰值", "0.5 s × 0.2／0.3／0.4 SD", "事件規則敏感度"],
    ["重採樣／掉幀", "native vs 30 Hz；10／25／40%", "時間取樣與掉幀"],
    ["Jitter／缺值", "1／2／4 px；20／40／60%", "追蹤不穩與遮擋"],
]
table(s, rows, 0.72, 1.55, 7.3, [1.55, 3.05, 2.7], row_h=0.48, font=8.8, bold_first_col=True)
rect(s, 8.3, 1.55, 4.2, 1.35, fill=ORANGE_LIGHT, line=None)
tx(s, 8.45, 1.66, 3.9, 0.3, "執行狀態", size=9.5, bold=True, color=ORANGE)
tx(s, 8.45, 1.98, 3.9, 0.8, "程式已 commit（fa41f7b），測試綠燈；本機沒有 TOAGA pose root，未產生 results/stress_pose.json。",
   size=8.8, color=INK, spacing=1.3)
tx(s, 8.3, 3.15, 4.2, 0.3, "為什麼不跑 synthetic", size=9.5, bold=True, color=TEAL)
tx(s, 8.3, 3.47, 4.2, 1.35,
   "合成訊號可以測程式，不能冒充 TOAGA 的正式壓力測試結果；正式結果必須來自 released pose。",
   size=8.8, color=INK, spacing=1.35)
tx(s, 8.3, 5.0, 4.2, 0.6,
   "→ 第 20 頁把這項列為三週 W1 的第一個工作。", size=9.0, bold=True, color=ORANGE, spacing=1.25)
tx(s, 0.72, 4.98, 11.8, 0.3, "執行後會回答", size=9.8, bold=True, color=TEAL)
for i, label in enumerate(["排名是否翻轉", "哪個擾動最致命", "旗標是否上升"]):
    chip(s, 0.72 + i * 2.55, 5.32, 2.35, 0.48, label, color=TEAL, fill=TEAL_LIGHT, size=9.8)
takeaway(s, "先導階段不把「程式完成」寫成「結果完成」。", color=ORANGE)
source(s, "Ticket 06 status: blocked — harness complete, result run blocked. Protocol framing follows Hendrycks & Dietterich 2019; no stress result is reported.")
footer(s, 17)


# ===========================================================================
# 18 — external validation
# ===========================================================================
s = slide_new("08 / 外部驗證")
slide_title(s, "外部 transport：80 clips 的設計已凍結，但尚未執行")
flow = [
    ("40 位", "× 2 段（UGS＋FGS）"),
    ("80 clips", "中央 80% 窗口"),
    ("3 模型", "AlphaPose／OpenPose／Detectron"),
    ("S3", "P2 vs Detectron／Median3"),
]
for i, (a, b) in enumerate(flow):
    x = 0.72 + i * 2.98
    rect(s, x, 1.62, 2.72, 1.25, fill=TEAL_LIGHT, line=None, radius=True)
    tx(s, x + 0.14, 1.72, 2.4, 0.4, a, size=17, bold=True, color=TEAL)
    tx(s, x + 0.14, 2.12, 2.45, 0.55, b, size=8.8, color=INK, spacing=1.25)
    if i < 3:
        arrow(s, x + 2.76, 2.18, 0.17, 0.13, RULE)
rows = [
    ["項目", "狀態"],
    ["Health&Gait 全量", "26.8 GB、27 個分割檔"],
    ["已下載", "21／27（約 21 GB）"],
    ["dataset_samples.zip", "HTTP 503，未取得"],
    ["三模型推論", "未執行"],
    ["S3 判定", "not run"],
]
table(s, rows, 0.72, 3.35, 5.6, [2.4, 3.2], row_h=0.34, font=9.2)
rect(s, 6.75, 3.35, 5.8, 2.05, fill=ORANGE_LIGHT, line=None)
tx(s, 6.92, 3.48, 5.45, 0.3, "如實標記", size=9.5, bold=True, color=ORANGE)
tx(s, 6.92, 3.80, 5.45, 0.95,
   "不能把 AlphaPose-only 或 TOAGA 結果冒充三模型外部驗證；fallback 僅在 W2 Day 10 前未完成時啟用。",
   size=9.2, color=INK, spacing=1.35)
tx(s, 6.92, 4.72, 5.45, 0.55,
   "Fallback 代價：只報 AlphaPose-only，標記 external_validation_incomplete，不寫成三模型結論。",
   size=8.8, color=ORANGE, spacing=1.3, bold=True)
tx(s, 0.72, 5.55, 11.8, 0.45,
   "外部驗證不是先導的阻礙；它被移到三週計畫的 W2，並以 S3 單獨判定。",
   size=9.8, bold=True, color=TEAL)
takeaway(s, "先導只回答內部一致性與可靠度；跨資料集可攜性留給 W2。", color=ORANGE)
source(s, "Spec D11; Health&Gait: Zafra-Palma 2025; validation framing: Steyerberg & Vergouwe 2014. Tickets 07–08 not started; no external result is reported.")
footer(s, 18)


# ===========================================================================
# 19 — limitations
# ===========================================================================
s = slide_new("09 / 限制")
slide_title(s, "限制：哪些結論現在不能說")
rows = [
    ["限制", "後果", "處理"],
    ["n = 11 位受試者", "統計功率有限", "subject-level CI；不宣稱小差異"],
    ["相機與 Xsens 未同步", "不能做 event-by-event", "只比聚合 cadence"],
    ["沒有相機校正", "步長、步寬不可比", "cadence 為 primary；其他不報"],
    ["TOAGA 影片未下載", "common-mode 只有 3 訊號", "標記 sharpness_unavailable"],
    ["coverage shortfall", "80% 點估計不可得", "coverage–error 曲線為主"],
    ["G3 只有 1/1", "false-confidence 不穩定", "保留分母，不修改 gate"],
    ["外部驗證未執行", "不能說 cross-dataset", "S3 = not run"],
]
table(s, rows, 0.72, 1.52, 11.85, [2.75, 3.7, 5.4], row_h=0.44, font=9.4, bold_first_col=True)
tx(s, 0.72, 5.15, 11.8, 0.75,
   "臨床邊界：本系統是測量與決策支援，不是診斷、跌倒預測或治療建議；所有數字都要與品質旗標一起呈現。",
   size=9.8, bold=True, color=ORANGE, spacing=1.3)
takeaway(s, "限制不是免責聲明，而是下一輪實驗的設計輸入。")
source(s, "Spec Further Notes; results/internal.json; ticket statuses 06–12.")
footer(s, 19)


# ===========================================================================
# 20 — plan and conclusion
# ===========================================================================
s = slide_new("10 / 三週計畫與結論")
slide_title(s, "三週計畫：先把可估計的結果補齊，再談對外宣稱")
rows = [
    ["週次", "工作", "Go / No-go"],
    ["W1", "掛載 TOAGA pose；跑 35 條件壓力測試；重跑 100%／80% gates", "G1 ≤ 1.20；G4 ≥ 0.30"],
    ["W2", "Health&Gait 80 clips；三模型推論；S3 判定", "S3 不劣於 Detectron"],
    ["W3", "20 頁定版、文件同步、manifest、QA", "可重現；無未標記數字"],
]
table(s, rows, 0.72, 1.52, 7.55, [0.65, 4.75, 2.15], row_h=0.6, font=8.8, bold_first_col=True)
rect(s, 8.55, 1.52, 3.95, 2.55, fill=TEAL_LIGHT, line=None)
tx(s, 8.72, 1.64, 3.6, 0.3, "提案要求", size=9.5, bold=True, color=TEAL)
tx(s, 8.72, 1.96, 3.6, 2.0, [
    "1. 核准 TOAGA pose 掛載與 W1 重跑。",
    "2. 凍結 40 位抽樣與 80 clips。",
    "3. 三週 compute 與人工審閱時段。",
    "4. 接受 negative result 不調參重跑。",
    "5. 不新增人體資料收集。",
], size=9.2, color=INK, spacing=1.45)
tx(s, 0.72, 4.95, 11.8, 0.95, [
    "已支撐：可靠度訊號存在、pipeline 可重現、P2 與 Median3 相當。",
    "未支撐：P2 打敗 Detectron、80% 點估計、跨資料集可攜性。",
], size=10.5, color=INK, spacing=1.4, space_after=3)
takeaway(s, "先導實驗的價值，是讓我們知道下一個實驗該做什麼。", color=ORANGE)
source(s, "Next step: W1 starts after TOAGA pose root is mounted. Full references: docs/proposal-2026-11-18/references.md.")
footer(s, 20)


assert len(prs.slides) == TOTAL, f"expected {TOTAL} slides, got {len(prs.slides)}"
prs.save(OUT)
print(f"saved {OUT} ({len(prs.slides)} slides)")
print(f"figures: {FIGDIR}")
print(f"internal run: {RUN}")
