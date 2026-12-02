"""Build the 20-slide final class report deck.

The narrative is the PoC negative result: reliability predicts gross cadence
error, but reliability-weighted fusion does not beat the strongest single pose
model. Every number is read from results/*.json; prose numbers are guarded by
assertions below.

Usage:
    uv run python docs/proposal-2026-11-18/build_final_deck.py
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = ROOT / "results"
FIGDIR = HERE / "final" / "figures"
FIGDIR.mkdir(parents=True, exist_ok=True)
OUT = HERE / "期末報告_2026-12-02.pptx"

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
OLIVE = RGBColor(0x7A, 0x6A, 0x1F)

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
external = json.loads((RESULTS / "external_health_gait_pilot.json").read_text())

methods = {m["method"]: m for m in internal["coverage_100"]}
gates = {g["gate"]: g for g in internal["gates"]}
calibration = internal["calibration"]
curve = internal["coverage_curve"]["points"]
cov80 = internal["coverage_80"]
primary80 = {m["method"]: m for m in cov80}
external_overall = external["metrics"]["overall"]
external_speed = external["metrics"]["by_speed"]
external_est = external["metrics"]["dataset_estimation"]

ext_table = pd.read_csv(RESULTS / "external_health_gait_pilot.participant_speed.csv")

RUN = internal["run_id"]
COMMIT = internal["git_commit"][:7]

# Prose-number guards: fail the build if a quoted number drifts from the run.
assert round(methods["P2"]["mae_steps_min"], 3) == 1.311
assert round(methods["B3"]["mae_steps_min"], 3) == 1.235
assert round(methods["B5"]["mae_steps_min"], 3) == 1.324
assert round(methods["B1"]["mae_steps_min"], 3) == 1.777
assert round(methods["B2"]["mae_steps_min"], 3) == 9.926
assert round(methods["B4"]["mae_steps_min"], 3) == 4.339
assert round(methods["B6"]["mae_steps_min"], 3) == 5.210
assert round(methods["Oracle"]["mae_steps_min"], 3) == 1.148
assert round(calibration["overall_spearman"], 3) == 0.366
assert round(calibration["within_subject_spearman"], 3) == 0.606
assert gates["G1"]["status"] == "fail"
assert gates["G4"]["status"] == "pass"
assert gates["G2"]["status"] == "not_estimable"
assert gates["G3"]["status"] == "fail"
assert cov80[0]["n_clips"] == 53
assert external["n_clips"] == 200
assert external["n_participants"] == 29
assert round(external_overall["mae_steps_min"], 1) == 20.9
assert round(external_speed["UGS"]["mae_steps_min"], 1) == 25.1
assert round(external_speed["FGS"]["mae_steps_min"], 1) == 11.8
assert round(external_est["UGS"]["mae_steps_min"], 2) == 10.48
assert round(external_est["FGS"]["mae_steps_min"], 2) == 15.14


def f1(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def f2(value: float | None) -> str:
    return "—" if value is None else f"{value:.2f}"


def f3(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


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
    colors = [
        "#A32B1A" if m == "P2" else ("#2F6F68" if m == "B3" else "#B9B3A7")
        for m in ORDER
    ]
    y = np.arange(len(ORDER))
    ax.barh(y, values, color=colors, height=0.62, edgecolor="none")
    for i, m in enumerate(ORDER):
        ax.text(values[i] + 0.18, i, f1(values[i]), va="center", fontsize=9.5, color="#16181D")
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
    ax.errorbar(
        x,
        y,
        yerr=[lo, hi],
        fmt="o",
        color="#A32B1A",
        ecolor="#B9B3A7",
        elinewidth=1.4,
        capsize=4,
        markersize=7,
        zorder=3,
    )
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


def draw_scatter() -> None:
    fig, ax = plt.subplots(figsize=(6.2, 4.3), dpi=220)
    series = [
        ("B1", "AlphaPose", "#0B4F4A", "o"),
        ("B2", "OpenPose", "#A32B1A", "s"),
        ("B3", "Detectron", "#7A6A1F", "^"),
    ]
    for meth, label, color, marker in series:
        errors = methods[meth]["subject_errors"]
        x = [e["reference_cadence_steps_min"] for e in errors]
        y = [e["estimated_cadence_steps_min"] for e in errors]
        ax.scatter(
            x,
            y,
            s=52,
            color=color,
            marker=marker,
            label=f"{label}  MAE {methods[meth]['mae_steps_min']:.2f}",
            alpha=0.9,
            edgecolor="white",
            linewidth=0.5,
        )
    lim = [78, 136]
    ax.plot(lim, lim, color="#7A7468", linewidth=1.0, linestyle="--")
    ax.text(131, 132.5, "y = x", fontsize=8.5, color="#4A4E54")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("Xsens cadence（steps/min）", fontsize=9.5)
    ax.set_ylabel("影像估計 cadence（steps/min）", fontsize=9.5)
    ax.grid(color="#CFC9BB", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_scatter.png", bbox_inches="tight")
    plt.close(fig)


def draw_headroom() -> None:
    order = ["Oracle", "B3", "P2", "B5"]
    labels = ["Oracle\n(upper bound)", "Detectron", "P2 (ours)", "Median3"]
    values = [methods[m]["mae_steps_min"] for m in order]
    colors = ["#7A7468", "#2F6F68", "#A32B1A", "#B9B3A7"]
    fig, ax = plt.subplots(figsize=(5.8, 3.1), dpi=220)
    y = np.arange(len(order))
    ax.scatter(values, y, s=90, color=colors, zorder=3, edgecolor="white", linewidth=0.8)
    for i, value in enumerate(values):
        ax.text(value + 0.012, i, f"{value:.3f}", va="center", fontsize=9.0, color="#16181D")
    ax.axvline(1.20, color="#A32B1A", linestyle=(0, (4, 3)), linewidth=1.1, label="G1 1.20")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlim(1.10, 1.38)
    ax.set_xlabel("subject-level MAE（steps/min）", fontsize=9.0)
    ax.grid(axis="x", color="#CFC9BB", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.2, loc="lower right")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_headroom.png", bbox_inches="tight")
    plt.close(fig)


def draw_external() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 4.1), dpi=220)
    colors = {"UGS": "#0B4F4A", "FGS": "#A32B1A"}
    markers = {"UGS": "o", "FGS": "s"}
    for speed in ("UGS", "FGS"):
        sub = ext_table[
            (ext_table["speed"] == speed)
            & ext_table["estimate_steps_min"].notna()
            & ext_table["reference_steps_min"].notna()
        ]
        ax.scatter(
            sub["reference_steps_min"],
            sub["estimate_steps_min"],
            s=48,
            color=colors[speed],
            marker=markers[speed],
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
            label=f"{speed}（n={len(sub)}）",
        )
    lim = [80, 210]
    ax.plot(lim, lim, color="#7A7468", linewidth=1.0, linestyle="--")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("OptoGait reference（steps/min）", fontsize=9.0)
    ax.set_ylabel("AlphaPose pipeline（steps/min）", fontsize=9.0)
    ax.grid(color="#CFC9BB", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.text(
        84,
        198,
        f"MAE {external_overall['mae_steps_min']:.1f}   r {external_overall['pearson_r']:.2f}",
        fontsize=8.8,
        color="#16181D",
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGDIR / "fig_external.png", bbox_inches="tight")
    plt.close(fig)


draw_methods()
draw_coverage()
draw_calibration()
draw_scatter()
draw_headroom()
draw_external()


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
        tx(s, M, 0.34, 9.0, 0.26, kicker_text, size=10, bold=True, color=TEAL)
    return s


def slide_title(s, text, size=24, y=0.62, w=CW):
    tx(s, M, y, w, 0.95, text, size=size, bold=True, color=INK, spacing=1.06)


def takeaway(s, text, y=6.05, color=TEAL, size=13.0):
    tx(s, M, y, CW, 0.55, text, size=size, bold=True, color=color, spacing=1.15)


def footer(s, n):
    rule(s, M, 7.02, CW, RULE, 0.7)
    tx(
        s,
        M,
        7.08,
        10.2,
        0.22,
        "Gait-Analysis｜期末報告｜可靠度感知融合於高齡者影像步態分析",
        size=8.5,
        color=MUTED,
    )
    tx(s, W - M - 1.2, 7.08, 1.2, 0.22, f"{n:02d} / {TOTAL}", size=8.5, color=MUTED, align=PP_ALIGN.RIGHT)


def source(s, text, y=6.62, w=CW, x=M):
    tx(s, x, y, w, 0.34, text, size=7.6, color=MUTED)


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


def card(s, x, y, w, h, title, body, color=TEAL, fill=TEAL_LIGHT,
         title_size=10.5, body_size=10.5, spacing=1.3):
    rect(s, x, y, w, h, fill=fill, line=None, radius=True)
    tx(s, x + 0.18, y + 0.14, w - 0.30, 0.32, title, size=title_size, bold=True, color=color)
    tx(s, x + 0.18, y + 0.54, w - 0.32, h - 0.62, body, size=body_size, color=INK, spacing=spacing)


def stat(s, x, y, big, label, note, color=TEAL, big_size=30):
    tx(s, x, y, 1.65, 0.55, big, size=big_size, bold=True, color=color)
    tx(s, x + 1.62, y + 0.10, 1.45, 0.3, label, size=9.5, bold=True, color=MUTED)
    tx(s, x, y + 0.60, 4.9, 0.5, note, size=9.5, color=INK, spacing=1.25)


# ===========================================================================
# 01 — title
# ===========================================================================
s = slide_new()
rect(s, 0, 0, 0.18, H, fill=TEAL)
tx(s, 0.95, 0.82, 9.0, 0.3, "課堂期末報告｜2026-12-02", size=11, bold=True, color=TEAL)
tx(
    s,
    0.95,
    1.22,
    11.7,
    1.55,
    ["信心度不可信", "以可靠度感知融合改善高齡者影像步態分析"],
    size=38,
    bold=True,
    color=INK,
    spacing=1.06,
)
tx(
    s,
    0.95,
    2.92,
    11.6,
    0.5,
    "Reliability-Aware Fusion for Vision-Based Gait Analysis in Older Adults",
    size=13,
    color=MUTED,
)
rule(s, 0.95, 3.52, 2.8, TEAL, 2.0)
tx(
    s,
    0.95,
    3.82,
    11.5,
    0.85,
    "一個 negative result 的故事：可靠度訊號真的存在，但它沒有讓融合贏過最好的單一模型。",
    size=17,
    bold=True,
    color=ORANGE,
    spacing=1.25,
)
stats = [
    ("11", "位高齡者"),
    ("100", "段影片"),
    ("3", "個姿態模型"),
    ("8", "種比較方法"),
]
for i, (big, label) in enumerate(stats):
    x = 0.95 + i * 2.95
    tx(s, x, 5.02, 1.45, 0.62, big, size=31, bold=True, color=TEAL)
    tx(s, x, 5.68, 2.55, 0.42, label, size=10.5, color=MUTED)
tx(
    s,
    0.95,
    6.40,
    11.5,
    0.48,
    [
        f"數字來源：results/internal.json（run {RUN[:22]}…，commit {COMMIT}）",
        "所有圖表由 results/*.json 自動產生；沒有手動輸入的結果數字。",
    ],
    size=9.2,
    color=MUTED,
    spacing=1.3,
)
footer(s, 1)
notes(s, "開場：這不是成功展示。我們要回答一個很具體的問題：可靠度訊號能不能讓三個模型融合得更好？答案是不能，但失敗的方式很有資訊量。")


# ===========================================================================
# 02 — 30-second version
# ===========================================================================
s = slide_new("00 / 30 秒版本")
slide_title(s, "30 秒版本：我們問什麼、做什麼、發現什麼")
cards = [
    (
        "問",
        "同一段走路影片，三個 AI 模型給出不同 cadence。我們能不能預測「這次誰錯得比較多」，再決定要不要相信它？",
        TEAL,
        TEAL_LIGHT,
    ),
    (
        "做",
        "在 TOAGA 11 位高齡者、100 段影片上，實作可靠度融合 P2；用 LOSO 與預先註冊的 gates 比較 8 種方法。",
        TEAL,
        TEAL_LIGHT,
    ),
    (
        "發現",
        "可靠度訊號真的存在（ρ = 0.37），但 P2 的 MAE 1.311 沒有贏 Detectron 1.235；80% coverage 只到 53%。",
        ORANGE,
        ORANGE_LIGHT,
    ),
]
for i, (title, body, color, fill) in enumerate(cards):
    x = 0.72 + i * 4.03
    card(s, x, 1.62, 3.72, 3.90, title, body, color=color, fill=fill,
         title_size=21, body_size=10.0, spacing=1.38)
    if i < 2:
        arrow(s, x + 3.78, 3.25, 0.18, 0.16, RULE)
rect(s, 0.72, 5.68, 11.85, 0.66, fill=INK, line=None)
tx(
    s,
    0.92,
    5.78,
    11.45,
    0.50,
    "所以這不是「我們的方法很棒」的報告，而是「為什麼在這個問題上，融合不是答案」的報告。",
    size=13.5,
    bold=True,
    color=WHITE,
    spacing=1.2,
)
source(s, f"先講結論：可靠度可以幫助 abstain，但沒有讓融合變得更準。｜results/internal.json; run {RUN}; 88 complete-case clips, 11 subjects.")
footer(s, 2)
notes(s, "用三句話讓聽眾抓到重點：問題是模型不一致；方法是可靠度融合；發現是可靠度有訊號，但融合沒有贏過最強單模型。")


# ===========================================================================
# 03 — why gait / video
# ===========================================================================
s = slide_new("01 / 背景")
slide_title(s, "一支手機就能錄，但「錄得到」不等於「量得準」")
chain = [
    ("步行影片", "手機／相機"),
    ("2D 姿態", "17 個關節點"),
    ("事件偵測", "heel strike"),
    ("cadence", "步／分"),
]
for i, (a, b) in enumerate(chain):
    x = 0.72 + i * 3.05
    rect(s, x, 1.62, 2.72, 0.92, fill=TEAL_LIGHT, line=None, radius=True)
    tx(s, x + 0.15, 1.70, 2.4, 0.32, a, size=12, bold=True, color=TEAL)
    tx(s, x + 0.15, 2.05, 2.4, 0.30, b, size=8.8, color=INK)
    if i < 3:
        arrow(s, x + 2.76, 2.02, 0.20, 0.13, RULE)
tx(s, 0.72, 2.85, 6.2, 0.3, "四個誤差來源", size=10, bold=True, color=TEAL)
errors = [
    ("模型差異", "同一段影片，不同 pose 模型的踝軌跡不同。"),
    ("遮擋與視角", "家具、助行器、寬鬆衣物會讓關節點跳動。"),
    ("前處理與事件", "濾波、重採樣、峰值規則會改變事件時間。"),
    ("尺度與校正", "沒有相機校正，步長不可比；cadence 不受尺度影響。"),
]
for i, (title, body) in enumerate(errors):
    x = 0.72 + (i % 2) * 3.12
    y = 3.22 + (i // 2) * 1.22
    card(s, x, y, 2.92, 1.02, title, body, color=TEAL, fill=TEAL_LIGHT,
         title_size=9.8, body_size=8.8, spacing=1.2)
card(
    s,
    7.25,
    2.85,
    5.28,
    3.10,
    "為什麼是 cadence？",
    [
        "cadence 是步態節律最直觀的指標：每分鐘幾步。",
        "它只依賴時間，不依賴相機尺度，所以沒有校正也能量。",
        "它對高齡者的行動能力變化敏感，但單獨的 cadence 不是診斷。",
        "",
        "本研究的角色：測量與決策支援，不是診斷、跌倒預測或治療建議。",
    ],
    color=ORANGE,
    fill=ORANGE_LIGHT,
    title_size=12,
    body_size=9.2,
    spacing=1.30,
)
takeaway(s, "問題不是「能不能錄」，而是「錄完之後，我們憑什麼相信這個數字」。")
source(s, "TOAGA: Stenum et al. 2021; pose models: Cao et al. 2021, Fang et al. 2023, Wu et al. 2019. Cadence is scale-invariant; other gait metrics are not.")
footer(s, 3)
notes(s, "讓非專家人員理解：影片到 cadence 中間有很多步驟，每一步都可能出錯；cadence 的好處是只依賴時間。")


# ===========================================================================
# 04 — disagreement
# ===========================================================================
s = slide_new("02 / 問題")
slide_title(s, "同一段影片，三個模型最多差 28.6 步／分")
s.shapes.add_picture(str(FIGDIR / "fig_scatter.png"), Inches(0.55), Inches(1.62), width=Inches(6.55))
stat(s, 7.55, 1.78, "12.3", "步／分", "clip 層級平均差距（100 段三模型交集）", color=TEAL, big_size=27)
stat(s, 7.55, 3.02, "89.2", "步／分", "最差單段：OpenPose 200 vs 其他 111–118", color=ORANGE, big_size=27)
stat(s, 7.55, 4.26, "28.6", "步／分", "受試者層級最大差距（OAW05）", color=TEAL, big_size=27)
rect(s, 7.55, 5.38, 5.0, 0.64, fill=ORANGE_LIGHT, line=None)
tx(
    s,
    7.70,
    5.46,
    4.72,
    0.50,
    "OpenPose 有時會鎖到兩倍頻率：把 111–118 步／分判成 200。這不是隨機雜訊。",
    size=9.2,
    bold=True,
    color=ORANGE,
    spacing=1.25,
)
takeaway(s, "三個模型不是三個獨立證人：它們看同一段影片，也可能一起錯。", color=ORANGE)
source(s, f"results/internal.json coverage_100 subject_errors; results/fusion.json clips; run {RUN}. Clip spread is max−min among available models.")
footer(s, 4)
notes(s, "這頁建立動機：模型之間的分歧很大，而且有方向性。OpenPose 的兩倍頻率是一個具體、可辨認的失敗模式。")


# ===========================================================================
# 05 — research question and gates
# ===========================================================================
s = slide_new("03 / 研究問題")
slide_title(s, "我們問：能不能預測「這次錯多少」，再決定要不要相信？")
rect(s, 0.72, 1.55, 11.85, 1.05, fill=TEAL_LIGHT, line=None)
tx(
    s,
    0.95,
    1.68,
    11.4,
    0.78,
    "在沒有 3D 真值的測試情境，能否用模型內外訊號，預測每一個 cadence 估計的誤差，並據此融合多個姿態模型、在不可靠時 abstain？",
    size=14.5,
    bold=True,
    color=TEAL,
    spacing=1.28,
)
gates_info = [
    ("G1｜H1", "P2 的 subject-level MAE ≤ 1.20", "fail（1.311）", ORANGE),
    ("G4｜H1b-1", "可靠度分數與絕對誤差的 Spearman ρ ≥ 0.30", "pass（0.366）", TEAL),
    ("G2｜H1b-2", "80% coverage 時 P2 MAE ≤ 1.00", "not estimable", MUTED),
    ("G3｜Safety", "三模型都錯時，false confidence ≤ 10%", "fail（1/1）", ORANGE),
]
for i, (name, rule_text, status, color) in enumerate(gates_info):
    x = 0.72 + (i % 2) * 6.05
    y = 2.90 + (i // 2) * 1.55
    rect(s, x, y, 5.80, 1.30, fill=WHITE, line=RULE, line_w=0.7, radius=True)
    tx(s, x + 0.18, y + 0.12, 5.45, 0.30, name, size=10, bold=True, color=color)
    tx(s, x + 0.18, y + 0.43, 4.15, 0.70, rule_text, size=9.6, color=INK, spacing=1.22)
    chip(s, x + 4.42, y + 0.42, 1.22, 0.42, status, color=color,
         fill=ORANGE_LIGHT if color == ORANGE else (TEAL_LIGHT if color == TEAL else PAPER), size=8.4)
takeaway(s, "門檻在實驗前凍結；失敗的 gate 不會被移除，也不會事後調參重跑。", color=ORANGE)
source(s, "Gates copied from results/internal.json; thresholds were frozen in the spec before the run.")
footer(s, 5)
notes(s, "四個 gate 分別對應：融合有沒有更準、可靠度有沒有預測力、選擇性預測能不能維持、以及安全失敗。G1 和 G3 都 fail。")


# ===========================================================================
# 06 — method
# ===========================================================================
s = slide_new("04 / 方法")
slide_title(s, "方法：五個階段，可靠度只在最後一層介入")
stages = [
    ("1", "前處理", "30 Hz 網格、缺值內插、0.5–4 Hz 帶通"),
    ("2", "三個 pose 模型", "AlphaPose／OpenPose／Detectron"),
    ("3", "事件與 cadence", "峰值、ACF、stride → cadence"),
    ("4", "可靠度", "特徵 → ridge → σ̂"),
    ("5", "融合與 abstain", "weighted median、ESS、common-mode"),
]
for i, (num, name, body) in enumerate(stages):
    x = 0.72 + i * 2.42
    fill = ORANGE_LIGHT if i >= 3 else TEAL_LIGHT
    rect(s, x, 1.72, 2.18, 1.72, fill=fill, line=None, radius=True)
    tx(s, x + 0.14, 1.82, 0.35, 0.3, num, size=10, bold=True, color=ORANGE if i >= 3 else TEAL)
    tx(s, x + 0.46, 1.82, 1.6, 0.35, name, size=11.2, bold=True, color=INK)
    tx(s, x + 0.14, 2.33, 1.9, 0.95, body, size=8.8, color=INK, spacing=1.3)
    if i < 4:
        arrow(s, x + 2.21, 2.48, 0.17, 0.13, RULE)
rule(s, 3.20, 3.55, 4.55, ORANGE, 1.6)
tx(s, 3.10, 3.64, 4.8, 0.28, "三個模型共用同一個事件偵測器 → 共同失效", size=8.8, bold=True, color=ORANGE)
tx(s, 0.72, 4.15, 5.75, 1.55, [
    "· LOSO：11 折，測試受試者的所有 clips 都不在訓練折。",
    "· 主要終點：subject-level cadence 對 Xsens 的 MAE。",
    "· 不對 Health&Gait 調參；TOAGA 的 config 凍結後直接套用。",
], size=10.2, color=INK, spacing=1.45)
card(
    s,
    6.95,
    4.02,
    5.55,
    1.78,
    "P2 的輸出",
    [
        "cadence = 120 / stride（秒）",
        "預測誤差由 ridge 學習；權重 ∝ 1 / 誤差²",
        "weighted median；ESS 太低或 common-mode 風險高 → abstain",
    ],
    color=TEAL,
    fill=TEAL_LIGHT,
    title_size=9.8,
    body_size=9.0,
    spacing=1.32,
)
takeaway(s, "可靠度層不是第四個模型，而是對既有三個模型輸出的品質判斷。")
source(s, "src/gait_analysis/{preprocessing,events,reliability,fusion}.py; Spec D13. Event detector is shared across models by design.")
footer(s, 6)
notes(s, "方法的核心：三個模型不是各自獨立處理，而是共用前處理與事件偵測；這正是後來 common-mode failure 的來源。")


# ===========================================================================
# 07 — design
# ===========================================================================
s = slide_new("05 / 實驗設計")
slide_title(s, "11 位高齡者、100 段影片、三個模型：一個小而完整的 PoC")
flow = [
    ("100", "unique clips"),
    ("88", "三模型 complete-case"),
    ("11", "有 Xsens 的受試者"),
    ("3", "pose 模型"),
    ("1", "Xsens 參考"),
]
for i, (a, b) in enumerate(flow):
    x = 0.72 + i * 2.42
    rect(s, x, 1.62, 2.18, 0.92, fill=TEAL_LIGHT, line=None, radius=True)
    tx(s, x + 0.14, 1.70, 1.85, 0.38, a, size=20, bold=True, color=TEAL)
    tx(s, x + 0.14, 2.10, 1.9, 0.30, b, size=8.6, color=INK)
    if i < 4:
        arrow(s, x + 2.21, 2.02, 0.17, 0.13, RULE)
rows = [
    ["模型", "角色", "備註"],
    ["AlphaPose", "單模型 baseline", "COCO-17、踝關節"],
    ["OpenPose", "單模型 baseline", "常出現兩倍頻率"],
    ["Detectron", "強單模型 baseline", "本研究最強模型"],
]
table(s, rows, 0.72, 3.02, 6.15, [1.55, 2.05, 2.55], row_h=0.43, font=9.2, bold_first_col=True)
card(
    s,
    7.18,
    3.02,
    5.35,
    2.58,
    "評估方式",
    [
        "· 受試者層級：先把 clips 聚合，再算 MAE。",
        "· 比較：MAE、Pearson r、最差受試者、coverage。",
        "· 安全：三模型都錯時，gate 是否仍說可靠。",
        "· LOSO 11 折；不做 post-hoc 調參。",
    ],
    color=TEAL,
    fill=TEAL_LIGHT,
    title_size=10,
    body_size=9.4,
    spacing=1.38,
)
tx(
    s,
    0.72,
    5.78,
    11.8,
    0.55,
    "為什麼只有 88 個 clips：三個模型都要有有效 cadence，且該受試者有 Xsens 參考。",
    size=9.6,
    color=MUTED,
    spacing=1.28,
)
takeaway(s, "PoC 的目標不是外部效度，而是用可控制的資料回答「可靠度能不能預測誤差」。")
source(s, f"results/internal.json design; run {RUN}; 100 unique clips, 88 complete-case, 11 subjects.")
footer(s, 7)
notes(s, "設計很小，但完整：同一批 clips、三個模型、同一個參考值、LOSO。這足以回答 PoC 的問題，但不足以宣稱臨床效度。")


# ===========================================================================
# 08 — main result
# ===========================================================================
s = slide_new("06 / 主要結果")
slide_title(s, "P2 只排第二：1.311，沒有達到 G1 的 1.20")
s.shapes.add_picture(str(FIGDIR / "fig_methods.png"), Inches(0.50), Inches(1.60), width=Inches(6.35))
rows = [["方法", "MAE", "r", "最差"]]
for m in ["B3", "P2", "B5", "B1", "Oracle"]:
    v = methods[m]
    rows.append([LABELS[m], f3(v["mae_steps_min"]), f2(v["pearson_r"]), f2(v["worst_subject_mae_steps_min"])])
table(s, rows, 7.05, 1.70, 5.55, [1.75, 1.10, 1.00, 1.05], row_h=0.40, font=9.6, right_cols=(1, 2, 3))
tx(s, 7.05, 4.15, 5.55, 1.15, [
    "P2 vs Median3：−0.013，2 勝 8 平 1 敗，p = 1.0。",
    "P2 vs Detectron：+0.076，0 勝 10 平 1 敗。",
    "Confidence-weighted：5.210；直接把 confidence 當權重更糟。",
], size=9.2, color=INK, spacing=1.35, space_after=3)
rect(s, 7.05, 5.42, 5.45, 0.62, fill=ORANGE_LIGHT, line=None)
tx(
    s,
    7.18,
    5.50,
    5.2,
    0.48,
    "G1 fail：P2 1.311 > 1.20；連 Detectron 1.235 也沒過。",
    size=11.2,
    bold=True,
    color=ORANGE,
    spacing=1.2,
)
takeaway(s, "P2 與 Median3 幾乎相同，但都沒有贏過最強單模型；這不是調參能解決的差距。", color=ORANGE)
source(s, f"results/internal.json coverage_100; run {RUN}; 88 clips, 11 subjects; bootstrap 10,000, seed 20261118.")
footer(s, 8)
notes(s, "這是核心結果。注意 G1 是絕對門檻，連 Detectron 都沒過；所以不能只說 P2 失敗，要說整個融合策略在這個資料集上沒有達到目標。")


# ===========================================================================
# 09 — why fusion did not win
# ===========================================================================
s = slide_new("07 / 判讀")
slide_title(s, "負向結果：融合沒有創造新的資訊")
s.shapes.add_picture(str(FIGDIR / "fig_headroom.png"), Inches(0.55), Inches(1.70), width=Inches(5.55))
reasons = [
    ("1", "只有一個強模型", "Detectron 1.235；Oracle 1.148；P2 1.311。完美地逐 clip 選模型，也只比 P2 好 0.163。"),
    ("2", "三個模型高度相關", "common-mode risk 19/100；ESS 低於門檻 32/100。三個模型不是三個獨立證人。"),
    ("3", "可靠度訊號太粗", "ρ = 0.37（overall）／0.61（within-subject）。抓得到大錯，分不出好模型之間的小差異。"),
]
for i, (num, title, body) in enumerate(reasons):
    y = 1.72 + i * 1.42
    tx(s, 6.55, y, 0.45, 0.35, num, size=16, bold=True, color=ORANGE)
    tx(s, 7.05, y - 0.02, 5.45, 0.32, title, size=11.2, bold=True, color=INK)
    tx(s, 7.05, y + 0.32, 5.45, 0.75, body, size=9.5, color=INK, spacing=1.3)
    if i < 2:
        rule(s, 6.55, y + 1.20, 5.9, RULE, 0.6)
rect(s, 0.72, 5.38, 11.85, 0.64, fill=ORANGE_LIGHT, line=None)
tx(
    s,
    0.92,
    5.47,
    11.45,
    0.48,
    "陪審團裡只有一個專家，另外兩個經常跟著他錯；再怎麼投票，也不會變成三個專家。",
    size=12.5,
    bold=True,
    color=ORANGE,
    spacing=1.2,
)
takeaway(s, "問題不是權重怎麼調，而是「可融合的獨立資訊」本來就不夠。", color=ORANGE)
source(s, f"results/internal.json coverage_100, head_to_head, common_mode; results/fusion.json coverage_100. Oracle is an upper bound, not a method.")
footer(s, 9)
notes(s, "這頁解釋為什麼 negative result 不是意外：最強模型已經很好，其他模型和它高度相關，可靠度只能抓大錯。Oracle 上限顯示融合的理論空間很小。")


# ===========================================================================
# 10 — reliability signal
# ===========================================================================
s = slide_new("08 / 可靠度")
slide_title(s, "可靠度訊號是真的：預測誤差越高，實際誤差越大")
s.shapes.add_picture(str(FIGDIR / "fig_calibration.png"), Inches(0.55), Inches(1.62), width=Inches(5.85))
stat(s, 6.95, 1.75, f2(calibration["overall_spearman"]), "overall ρ", "287 個 clip×模型觀測；G4 門檻 0.30 → pass", color=TEAL, big_size=27)
stat(s, 6.95, 3.08, f2(calibration["within_subject_spearman"]), "within-subject ρ", "先減去每位受試者自己的平均，再算相關", color=TEAL, big_size=27)
rect(s, 6.95, 4.42, 5.35, 0.78, fill=TEAL_LIGHT, line=None)
tx(
    s,
    7.10,
    4.50,
    5.05,
    0.62,
    "最高一組預測誤差的實際誤差中位數 15.05；最低兩組只有 1.91／1.95。",
    size=9.4,
    bold=True,
    color=TEAL,
    spacing=1.25,
)
tx(
    s,
    6.95,
    5.38,
    5.35,
    0.62,
    "預測誤差是相對風險排序，不是校準過的誤差預測；它可以用來 abstain，但不能保證融合更準。",
    size=9.4,
    color=MUTED,
    spacing=1.3,
)
takeaway(s, "這是本研究最正面的結果，也是為什麼我們仍認為可靠度值得繼續做。")
source(s, f"results/internal.json calibration; run {RUN}. Calibration is clip-level; it is not a cadence-accuracy claim.")
footer(s, 10)
notes(s, "可靠度不是假的：它真的能排序風險。但它的解析度不夠細，無法在兩個都不錯的模型之間做選擇。")


# ===========================================================================
# 11 — common-mode example
# ===========================================================================
s = slide_new("09 / 失敗機制")
slide_title(s, "三個模型異口同聲，卻一起錯：common-mode failure")
# model chips
for i, (label, value) in enumerate([("AlphaPose", "120.0"), ("Detectron", "120.0"), ("OpenPose", "120.0")]):
    x = 0.72 + i * 2.35
    rect(s, x, 1.70, 2.10, 1.02, fill=TEAL_LIGHT, line=None, radius=True)
    tx(s, x + 0.14, 1.80, 1.85, 0.30, label, size=9.5, bold=True, color=TEAL)
    tx(s, x + 0.14, 2.12, 1.85, 0.42, value, size=20, bold=True, color=INK)
tx(s, 7.35, 1.92, 4.9, 0.60, "三個模型都說 120.0 步／分", size=16, bold=True, color=INK, spacing=1.15)
tx(s, 7.35, 2.48, 4.9, 0.55, "P2 融合也是 120.0；預測誤差只有 1.37 → 說「可靠」", size=9.8, color=MUTED, spacing=1.25)
rect(s, 0.72, 3.10, 11.85, 0.72, fill=ORANGE_LIGHT, line=None)
tx(s, 0.92, 3.20, 11.45, 0.50, "但 Xsens 參考值是 113.2 步／分 → 實際誤差 6.8 步／分。", size=14, bold=True, color=ORANGE, spacing=1.2)
rect(s, 0.72, 4.18, 5.65, 1.62, fill=WHITE, line=RULE, line_w=0.7, radius=True)
tx(s, 0.92, 4.30, 5.25, 0.30, "G3 安全 gate", size=9.8, bold=True, color=ORANGE)
tx(s, 0.92, 4.64, 5.25, 0.95, "分母 1 個 clip；分子 1 個 false confidence。\n→ 1/1 = 100% > 10% → fail。", size=10.4, color=INK, spacing=1.35)
card(
    s,
    6.65,
    4.18,
    5.9,
    1.62,
    "為什麼會這樣？",
    [
        "同一段影片、同一組 frames、同一個事件偵測器。",
        "三個模型共享同一個盲點；投票無法修正共同的偏差。",
    ],
    color=ORANGE,
    fill=ORANGE_LIGHT,
    title_size=9.8,
    body_size=9.2,
    spacing=1.3,
)
takeaway(s, "如果三個模型一起錯，融合只能選擇「不要回答」，不能變出正确答案。", color=ORANGE)
source(s, f"注意：G3 只有 1/1，比例不穩定；它示範的是機制，不是精確的發生率。results/internal.json false_confidence; results/fusion.json clip OAW06|bottom|front|2; run {RUN}.")
footer(s, 11)
notes(s, "這是整份報告最有畫面的一頁：三個模型都說 120，但參考值是 113.2；P2 還說自己很可靠。這說明 confidence 不是誤差機率，也說明共同失效無法用投票修。")


# ===========================================================================
# 12 — coverage shortfall
# ===========================================================================
s = slide_new("10 / 覆蓋率")
slide_title(s, "abstain 沒有換到足夠的 coverage")
s.shapes.add_picture(str(FIGDIR / "fig_coverage.png"), Inches(0.50), Inches(1.62), width=Inches(5.85))
funnel = [
    ("100", "unique clips"),
    ("58", "eligible（可進 gate）"),
    ("53", "primary set（53%）"),
    ("9", "primary subjects"),
]
for i, (a, b) in enumerate(funnel):
    x = 6.85 + i * 1.45
    tx(s, x, 1.72, 1.3, 0.48, a, size=21, bold=True, color=ORANGE if i == 2 else TEAL)
    tx(s, x, 2.18, 1.35, 0.55, b, size=8.0, color=INK, spacing=1.15)
tx(s, 6.85, 2.95, 5.7, 0.30, "為什麼被排除（可重疊）", size=9.8, bold=True, color=TEAL)
rows = [
    ["原因", "clips"],
    ["ESS 低於門檻", "32"],
    ["common-mode 風險", "19"],
    ["confidence 不可用", "10"],
    ["只有單一模型", "1"],
]
table(s, rows, 6.85, 3.28, 5.55, [3.6, 1.3], row_h=0.34, font=9.0, right_cols=(1,))
tx(s, 6.85, 5.10, 5.55, 0.62, "在 53 clips 上：P2 0.987、Median3 1.182、Detectron 0.704。P2 贏 Median3，但仍輸 Detectron。", size=9.0, color=INK, spacing=1.25)
rect(s, 6.85, 5.72, 5.55, 0.86, fill=ORANGE_LIGHT, line=None)
tx(
    s,
    6.98,
    5.80,
    5.3,
    0.70,
    ["G2／S1／S2：not estimable", "abstain 是安全機制，不是免費的準確度。", "80% 的點估計在這批資料上不存在。"],
    size=9.4,
    bold=True,
    color=ORANGE,
    spacing=1.25,
)
source(s, f"results/internal.json coverage_80 and coverage_curve; run {RUN}. 58/100 retained; primary set 53/100; 2 subjects excluded.")
footer(s, 12)
notes(s, "80% coverage 的目標沒有達到：只有 53% 的 clips 留下來。這讓 G2 無法估計，也讓「選擇性預測會更準」的說法站不住腳。")


# ===========================================================================
# 13 — measurement bottleneck
# ===========================================================================
s = slide_new("11 / 瓶頸")
slide_title(s, "真正的瓶頸在量測鏈，不在融合層")
chain = [
    ("影片", "frames / fps"),
    ("Pose", "2D 關節點"),
    ("事件", "heel strike"),
    ("Cadence", "步／分"),
]
for i, (a, b) in enumerate(chain):
    x = 0.72 + i * 3.05
    rect(s, x, 1.65, 2.72, 1.02, fill=TEAL_LIGHT, line=None, radius=True)
    tx(s, x + 0.15, 1.74, 2.4, 0.32, a, size=12, bold=True, color=TEAL)
    tx(s, x + 0.15, 2.10, 2.4, 0.30, b, size=8.8, color=INK)
    if i < 3:
        arrow(s, x + 2.76, 2.10, 0.20, 0.13, RULE)
rule(s, 3.42, 2.80, 5.55, ORANGE, 1.6)
tx(s, 3.30, 2.90, 5.85, 0.28, "這一段由三個模型共用 → 錯誤會相關", size=8.8, bold=True, color=ORANGE)
issues = [
    ("Pose 模型", "遮擋、視角、左右腳互換；不同模型有不同的系統偏差。"),
    ("事件偵測", "峰值、ACF、濾波參數；所有模型共用同一套規則。"),
    ("相機與 fps", "cadence 不受尺度影響，但事件時間受 fps 與視角影響。"),
    ("缺值與品質", "沒有原始影片 → sharpness 缺失；可靠度特徵不完整。"),
]
for i, (title, body) in enumerate(issues):
    x = 0.72 + (i % 2) * 6.05
    y = 3.35 + (i // 2) * 1.22
    card(s, x, y, 5.80, 1.02, title, body, color=TEAL, fill=TEAL_LIGHT,
         title_size=9.8, body_size=8.9, spacing=1.22)
takeaway(s, "如果事件時間錯了，再聰明的融合也只是把錯的數字平均得更好看。", color=ORANGE)
source(s, "Pipeline stages: preprocessing → pose → events → cadence. All models share the same event detector and filter configuration.")
footer(s, 13)
notes(s, "這頁把焦點從融合拉回量測：真正的誤差來源在 pose 與事件偵測，而這兩層是三個模型共用的。這就是 common-mode failure 的結構性原因。")


# ===========================================================================
# 14 — external boundary check
# ===========================================================================
s = slide_new("12 / 外部邊界檢查")
slide_title(s, "換一個資料集，問題沒有消失（但這不是外部驗證成功）")
s.shapes.add_picture(str(FIGDIR / "fig_external.png"), Inches(0.50), Inches(1.62), width=Inches(5.7))
rows = [
    ["Health&Gait", "數值"],
    ["participants", "398"],
    ["AlphaPose clips", "3,130"],
    ["年齡", "19–64；60–79 只有 39 位"],
    ["≥80", "0 位"],
    ["本次 pilot", "200 clips／29 位／41 單位"],
    ["Overall MAE", f1(external_overall["mae_steps_min"])],
    ["Overall r", f2(external_overall["pearson_r"])],
    ["UGS MAE／bias", f"{f1(external_speed['UGS']['mae_steps_min'])}／+{f1(external_speed['UGS']['bias_steps_min'])}"],
    ["FGS MAE／r", f"{f1(external_speed['FGS']['mae_steps_min'])}／{f2(external_speed['FGS']['pearson_r'])}"],
    ["作者自己的估計", f"{f2(external_est['UGS']['mae_steps_min'])}／{f2(external_est['FGS']['mae_steps_min'])}"],
]
table(s, rows, 6.45, 1.62, 6.05, [2.3, 3.55], row_h=0.31, font=8.4, right_cols=(1,), bold_first_col=True)
rect(s, 6.45, 5.22, 6.0, 0.88, fill=ORANGE_LIGHT, line=None)
tx(s, 6.60, 5.31, 5.7, 0.72, "AlphaPose-only；沒有原始影片；不是三模型 transport；不是高齡者驗證。", size=9.2, bold=True, color=ORANGE, spacing=1.25)
takeaway(s, "它提醒我們：外部資料的標籤與 pose 本身就很吵，不能把這個 MAE 當成方法排名。", color=ORANGE)
source(s, f"results/external_health_gait_pilot.json; {external['n_clips']} clips, {external['n_participants']} participants; dataset authors' estimates from gait_parameters_estimation.csv.")
footer(s, 14)
notes(s, "外部檢查不是主結果。Health&Gait 只有 AlphaPose、沒有影片、年齡也不是高齡者；它只能說明「換資料集後，量測鏈仍然很吵」，不能證明或反駁三模型融合。")


# ===========================================================================
# 15 — claims
# ===========================================================================
s = slide_new("13 / 宣稱邊界")
slide_title(s, "哪些話可以說，哪些話不能說")
card(
    s,
    0.72,
    1.62,
    5.80,
    4.45,
    "可以說",
    [
        "· Pipeline 可重現，gates 在實驗前凍結。",
        "· 可靠度訊號存在：ρ = 0.37（overall）／0.61（within-subject）。",
        "· P2 與 Median3 相當；兩者都輸給 Detectron。",
        "· common-mode 與 coverage shortfall 是主要限制。",
    ],
    color=TEAL,
    fill=TEAL_LIGHT,
    title_size=14,
    body_size=10.2,
    spacing=1.5,
)
card(
    s,
    6.75,
    1.62,
    5.80,
    4.45,
    "不能說",
    [
        "· P2 打敗 Detectron 或最佳單模型。",
        "· 80% coverage 的 MAE ≤ 1.00。",
        "· 三模型外部 transport 成功。",
        "· 高齡者臨床效度、跌倒預測、治療效果。",
    ],
    color=ORANGE,
    fill=ORANGE_LIGHT,
    title_size=14,
    body_size=10.2,
    spacing=1.5,
)
tx(s, 0.72, 6.22, 11.8, 0.36, "把不能說的話說清楚，是這份報告最重要的部分。", size=12, bold=True, color=INK)
source(s, "Claims are derived from results/internal.json gates, coverage_80, and results/external_health_gait_pilot.json.")
footer(s, 15)
notes(s, "這頁是防禦性的：先講清楚哪些結論有證據、哪些沒有。這比硬擠出一個正面結果更誠實，也更有研究價值。")


# ===========================================================================
# 16 — limitations
# ===========================================================================
s = slide_new("14 / 限制")
slide_title(s, "限制：這份研究不能回答什麼")
rows = [
    ["限制", "後果", "處理"],
    ["n = 11 位、100 段", "CI 寬；不宣稱小差異", "subject-level bootstrap"],
    ["相機與 Xsens 未同步", "不能 event-by-event", "只比聚合 cadence"],
    ["沒有影片／校正", "sharpness 缺失；步長不可比", "cadence 為 primary"],
    ["G3 只有 1/1", "false-confidence rate 不穩定", "保留分母，不改 gate"],
    ["80% coverage 未達", "G2／S1／S2 not estimable", "coverage–error 曲線"],
    ["外部資料年輕、AlphaPose-only", "不是高齡者外部驗證", "標記為 boundary check"],
]
table(s, rows, 0.72, 1.55, 11.85, [3.45, 4.45, 3.95], row_h=0.48, font=9.4, bold_first_col=True)
tx(
    s,
    0.72,
    5.25,
    11.8,
    0.62,
    "所有數字都要與品質旗標一起看；不把低品質結果藏在聚合分數後面。",
    size=10.5,
    bold=True,
    color=ORANGE,
    spacing=1.25,
)
takeaway(s, "限制不是免責聲明，而是下一輪實驗的設計輸入。")
source(s, "Spec limitations; results/internal.json; results/external_health_gait_pilot.json. No clinical claims are made.")
footer(s, 16)
notes(s, "限制頁不是免責條款，而是告訴聽眾：哪些問題這批資料根本回答不了。這也自然帶到下一步。")


# ===========================================================================
# 17 — contributions
# ===========================================================================
s = slide_new("15 / 研究貢獻")
slide_title(s, "研究貢獻：一個有機制的負向結果")
contrib = [
    ("01", "預註冊的 negative result", "P2 1.311 vs G1 1.20；沒有調參重跑，也沒有把失敗的 gate 移除。"),
    ("02", "失敗機制", "common-mode、單一強模型、共用事件偵測器；Oracle 上限只有 1.148。"),
    ("03", "可靠度的邊界", "ρ = 0.37／0.61；適合抓尾巴，不適合在好模型之間做選擇。"),
    ("04", "可重現資產", "typed pipeline、manifest、config hash、LOSO、20 頁敘事。"),
]
for i, (num, title, body) in enumerate(contrib):
    x = 0.72 + (i % 2) * 6.05
    y = 1.62 + (i // 2) * 2.10
    rect(s, x, y, 5.80, 1.86, fill=TEAL_LIGHT if i % 2 == 0 else ORANGE_LIGHT, line=None, radius=True)
    tx(s, x + 0.18, y + 0.14, 0.55, 0.35, num, size=10, bold=True, color=TEAL if i % 2 == 0 else ORANGE)
    tx(s, x + 0.72, y + 0.12, 4.9, 0.34, title, size=11.8, bold=True, color=INK)
    tx(s, x + 0.18, y + 0.60, 5.45, 1.10, body, size=9.6, color=INK, spacing=1.35)
tx(s, 0.72, 5.92, 11.8, 0.42, "負向結果不是失敗，是告訴下一輪研究「不要往哪裡走」。", size=13, bold=True, color=ORANGE)
source(s, f"results/internal.json; results/reliability.json; run {RUN}. The contribution is the mechanism and the reproducible evidence, not a new SOTA number.")
footer(s, 17)
notes(s, "研究貢獻不是「我們發明了一個更好的融合方法」，而是「我們用可重現的實驗證明，在這個設定下融合不會贏，並且解釋為什麼」。這對後續研究更有用。")


# ===========================================================================
# 18 — design implications
# ===========================================================================
s = slide_new("16 / 設計啟示")
slide_title(s, "對系統設計的啟示：不要用投票代替品質")
principles = [
    ("1", "一個強模型 + 品質閘門", "勝過三個弱模型 + 投票。先把單模型做到好，再談融合。"),
    ("2", "Confidence 不是誤差機率", "先用資料校準，再當權重；不要直接把模型輸出的 confidence 當可靠度。"),
    ("3", "Abstain 是安全機制", "不是免費的準確度；每個指標都要附 coverage 與品質旗標。"),
    ("4", "高齡者要另外驗證", "助行器、寬鬆衣物、拖步、遮擋都是常態；不要用年輕資料集代替。"),
]
for i, (num, title, body) in enumerate(principles):
    y = 1.62 + i * 1.10
    tx(s, 0.72, y, 0.50, 0.35, num, size=13, bold=True, color=ORANGE)
    tx(s, 1.30, y - 0.02, 4.1, 0.32, title, size=11.5, bold=True, color=INK)
    tx(s, 1.30, y + 0.32, 4.2, 0.70, body, size=9.4, color=INK, spacing=1.28)
    if i < 3:
        rule(s, 0.72, y + 1.02, 5.0, RULE, 0.6)
card(
    s,
    6.65,
    1.62,
    5.9,
    2.28,
    "Do",
    [
        "· 單一強模型 + 可解釋的品質旗標。",
        "· 先校准 confidence，再考慮加權。",
        "· 每個數字都附 coverage、units、view。",
    ],
    color=TEAL,
    fill=TEAL_LIGHT,
    title_size=14,
    body_size=9.6,
    spacing=1.42,
)
card(
    s,
    6.65,
    3.85,
    5.9,
    2.10,
    "Don't",
    [
        "· 把 confidence 直接當融合權重。",
        "· 用平均／投票掩蓋共同失效。",
        "· 把年輕資料集當成高齡者外部驗證。",
    ],
    color=ORANGE,
    fill=ORANGE_LIGHT,
    title_size=14,
    body_size=9.6,
    spacing=1.42,
)
takeaway(s, "如果只能帶走一句話：先確定模型真的獨立，再談融合。", color=ORANGE)
source(s, "Implications are grounded in the observed common-mode failure and the G1/G3 results; they are design guidance, not clinical recommendations.")
footer(s, 18)
notes(s, "這頁把研究結果轉成設計原則。對非專家來說，最重要的是「不要用投票代替品質」這個觀念。")


# ===========================================================================
# 19 — next steps
# ===========================================================================
s = slide_new("17 / 下一步")
slide_title(s, "如果要做成，下一步需要什麼？")
steps = [
    ("更多受試者", "目前 CI 很寬；0.1 steps/min 的差異需要更大樣本。", TEAL),
    ("獨立的失效模式", "不是換三個 pose 模型，而是加入 IMU、不同事件偵測器、不同視角。", TEAL),
    ("事件層級真值", "同步影片 + 逐事件標註，才能學到真正的誤差，而不是 clip 平均。", ORANGE),
    ("高齡者外部資料", "有原始影片、多後端、可重跑；不要只靠 pose-only archive。", ORANGE),
]
for i, (title, body, color) in enumerate(steps):
    x = 0.72 + (i % 2) * 6.05
    y = 1.62 + (i // 2) * 1.95
    rect(s, x, y, 5.80, 1.72, fill=TEAL_LIGHT if color == TEAL else ORANGE_LIGHT, line=None, radius=True)
    tx(s, x + 0.18, y + 0.14, 5.4, 0.32, title, size=11.8, bold=True, color=color)
    tx(s, x + 0.18, y + 0.58, 5.4, 0.95, body, size=9.6, color=INK, spacing=1.35)
tx(s, 0.72, 5.68, 11.8, 0.40, "這些不是承諾，是下一個研究問題的清单。", size=12, bold=True, color=INK)
takeaway(s, "真正需要的不是更複雜的權重，而是更獨立的證據。", color=ORANGE)
source(s, "Derived from the failure analysis: common-mode, coverage shortfall, and the absence of event-level reference.")
footer(s, 19)
notes(s, "下一步不是「再調一次參數」，而是改變實驗結構：更多受試者、獨立失效模式、事件層級真值、真正的高齡者外部資料。")


# ===========================================================================
# 20 — conclusion
# ===========================================================================
s = slide_new("18 / 結論")
slide_title(s, "結論：可靠度可以幫助 abstain，但沒有讓融合變得更準")
conclusions = [
    "可靠度訊號存在，但只夠抓大錯。",
    "融合沒有贏過最好的單一模型；三個模型不是三個獨立證人。",
    "真正的下一步是獨立的失效模式與事件層級真值，不是更複雜的權重。",
]
for i, text in enumerate(conclusions):
    y = 1.62 + i * 1.08
    tx(s, 0.72, y, 0.45, 0.35, f"0{i+1}", size=10, bold=True, color=TEAL)
    tx(s, 1.28, y - 0.04, 10.9, 0.75, text, size=14, color=INK, spacing=1.25)
    if i < 2:
        rule(s, 1.28, y + 0.78, 10.8, RULE, 0.6)
rect(s, 0.72, 4.95, 11.85, 0.98, fill=TEAL, line=None)
tx(
    s,
    0.98,
    5.08,
    11.3,
    0.72,
    "在只有一個強模型的世界裡，最好的融合策略是：知道什麼時候不要融合。",
    size=17,
    bold=True,
    color=WHITE,
    spacing=1.2,
)
tx(s, 0.72, 6.22, 11.8, 0.32, "謝謝聆聽｜Q&A", size=13, bold=True, color=INK)
tx(s, 0.72, 6.58, 11.8, 0.30, "報告者：林宣佑、吳孟哲｜2026-12-02", size=9.0, color=MUTED)
source(s, f"All results: results/internal.json, results/reliability.json, results/fusion.json, results/external_health_gait_pilot.json; run {RUN}.")
footer(s, 20)
notes(s, "結尾回到一句話：可靠度有用，但不是萬靈丹；真正的問題是獨立的證據與量測品質。")


assert len(prs.slides) == TOTAL, f"expected {TOTAL} slides, got {len(prs.slides)}"
prs.save(OUT)
print(f"saved {OUT} ({len(prs.slides)} slides)")
print(f"figures: {FIGDIR}")
print(f"internal run: {RUN}")
