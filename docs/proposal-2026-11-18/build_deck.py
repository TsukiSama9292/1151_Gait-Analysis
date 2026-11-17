"""Build the superseded 20-slide proposal deck.

Historical: this builder and its output are retained for reference only. The
current three-week pilot deck is built by build_pilot_deck.py. Slide 19 has been
synced to the three-week validation plan, but the rest of the deck is the older
research-proposal narrative.

Usage:
    PYTHONPATH=/tmp/opencode/pylibs python3 build_deck.py

Design notes:
- Text colours are chosen for at least 4.5:1 contrast against PAPER and the
  two light card fills. Secondary text is neutral dark grey, not warm brown:
  warm browns look muddy on the cream paper even when their contrast ratio
  passes. The old gold is replaced by neutral slate for the same reason.
- Body copy is written in plain Traditional Chinese. Every technical term is
  paired with a short explanation in the same sentence.
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

HERE = Path(__file__).resolve().parent
FIG = HERE / "pilot" / "figures" / "deck"
OUT = HERE / "簡報_2026-11-18.pptx"

W, H = 13.333, 7.5
M = 0.72
CW = W - 2 * M

PAPER = RGBColor(0xF6, 0xF4, 0xEF)
INK = RGBColor(0x16, 0x18, 0x1D)
TEAL = RGBColor(0x0B, 0x4F, 0x4A)      # 8.56:1 on PAPER
ORANGE = RGBColor(0xA3, 0x2B, 0x1A)    # clear deep red, 6.55:1 on PAPER
GOLD = RGBColor(0x4A, 0x4E, 0x54)      # neutral slate, 7.61:1 on PAPER
MUTED = RGBColor(0x3F, 0x43, 0x48)     # neutral dark grey, 9.06:1 on PAPER
RULE = RGBColor(0xCF, 0xC9, 0xBB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TEAL_LIGHT = RGBColor(0xE3, 0xEC, 0xE9)
ORANGE_LIGHT = RGBColor(0xF3, 0xE4, 0xDA)

CN = "Microsoft JhengHei"
EN = "Arial"

# Every text run is enlarged by this amount. Layout boxes are adjusted per
# slide after rendering; do not silently shrink individual runs back down.
TYPE_BUMP = 4

prs = Presentation()
prs.slide_width = Inches(W)
prs.slide_height = Inches(H)
BLANK = prs.slide_layouts[6]


def _set_run(run, size, bold, color, italic=False):
    f = run.font
    f.size = Pt(size)
    f.bold = bold
    f.italic = italic
    f.color.rgb = color
    f.name = EN
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
    ea.set("typeface", CN)


def tx(slide, x, y, w, h, content, size=16, bold=False, color=INK,
       align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.12,
       space_after=0, italic=False, margins=(0, 0, 0, 0)):
    size += TYPE_BUMP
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


def rule(slide, x, y, w, color=RULE, thickness=1.0):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(thickness / 72)
    )
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return _strip_style(shp)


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


def slide_new(kicker_text=None):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = PAPER
    if kicker_text:
        tx(s, M, 0.38, 7.0, 0.28, kicker_text, size=10.5, bold=True, color=TEAL)
    return s


def slide_title(s, text, size=29, y=0.68, w=CW, color=INK):
    tx(s, M, y, w, 1.18, text, size=size, bold=True, color=color, spacing=1.05)


def footer(s, n, total=20):
    rule(s, M, 7.02, CW, RULE, 0.8)
    tx(s, M, 7.08, 8.2, 0.24,
       "Gait-Analysis｜專題提案｜2026.11.18", size=9, color=MUTED)
    tx(s, W - M - 1.2, 7.08, 1.2, 0.24, f"{n:02d} / {total}",
       size=9, color=MUTED, align=PP_ALIGN.RIGHT)


def source(s, text, y=6.72, w=CW, x=M):
    tx(s, x, y, w, 0.26, text, size=9, color=MUTED)


def arrow(s, x, y, w=0.30, h=0.16, color=RULE):
    shp = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    shp.line.fill.background()
    shp.shadow.inherit = False
    return _strip_style(shp)


def chip(s, x, y, w, h, label, color=TEAL, fill=TEAL_LIGHT, size=12):
    rect(s, x, y, w, h, fill=fill, line=None, radius=True)
    tx(s, x + 0.12, y + 0.05, w - 0.24, h - 0.1, label, size=size,
       bold=True, color=color, anchor=MSO_ANCHOR.MIDDLE)


# =====================================================================
# 01 — title
# =====================================================================
s = slide_new()
rect(s, 0, 0, 0.18, H, fill=TEAL)
tx(s, 0.95, 0.95, 8.0, 0.3, "專題提案｜2026.11.18", size=12, bold=True, color=TEAL)
tx(s, 0.95, 1.45, 11.5, 1.9,
   ["以可靠度感知融合", "改善高齡者影像步態分析"],
   size=42, bold=True, color=INK, spacing=1.12)
tx(s, 0.95, 3.52, 11.3, 0.7,
   "Reliability-Aware Fusion for Robust Vision-Based Gait Analysis in Older Adults",
   size=15, color=MUTED, spacing=1.1)
tx(s, 0.95, 4.02, 11.3, 0.6,
   "用多個模型互相檢查，讓影片量出的走路數字更可信。",
   size=18, bold=True, color=TEAL, spacing=1.2)
rule(s, 0.95, 4.78, 2.6, TEAL, 2.2)
tx(s, 0.95, 5.02, 6.2, 0.9,
   ["8 分鐘提案｜20 頁", "兩人團隊｜AI／CV × 臨床評估"], size=12,
   color=MUTED, spacing=1.5)
tx(s, 7.9, 4.92, 4.7, 1.1,
   ["先導研究：383 段影片", "3 個深度學習模型", "11 位感測器答案"], size=12,
   color=TEAL, align=PP_ALIGN.RIGHT, spacing=1.35)
footer(s, 1)


# =====================================================================
# 02 — problem
# =====================================================================
s = slide_new("01 / 問題")
slide_title(s, "影片看得見走路，但算出來的數字不一定可靠", size=28)
rect(s, 0.62, 2.05, 0.05, 3.55, fill=TEAL)
tx(s, 0.95, 2.0, 5.8, 3.8, [
    "一個人沿著走廊走 11 秒，手機就能錄下來。",
    "電腦把影片裡的人變成關節點，再看腳踝上下起伏，算出「每分鐘走幾步」。",
    "但同一個人、同一段影片，換一個模型，答案可能差很多。",
], size=16.5, color=INK, spacing=1.45, space_after=12)
tx(s, 0.95, 5.42, 5.8, 0.55,
   "錯的數字，比沒有數字更危險。",
   size=17, bold=True, color=ORANGE, spacing=1.2)

tx(s, 7.05, 1.95, 5.5, 0.3, "先導研究（Pilot）的第一個警訊", size=10.5, bold=True, color=ORANGE)
tx(s, 7.05, 2.28, 2.4, 1.1, "11.9", size=78, bold=True, color=TEAL, spacing=0.85)
tx(s, 9.55, 3.05, 2.8, 0.5, "步／分", size=20, bold=True, color=TEAL)
tx(s, 7.05, 3.65, 5.3, 0.7,
   "同一段影片，三個模型平均差 11.9 步／分", size=15, bold=True, color=INK, spacing=1.2)
tx(s, 7.05, 4.25, 5.3, 0.8,
   ["最差單段 89.2｜受試者層級最大 28.6", "OpenPose：10/125 段 >140 步／分"],
   size=11.8, color=MUTED, spacing=1.45)
rule(s, 7.05, 5.18, 5.2, RULE, 0.8)
tx(s, 7.05, 5.36, 5.3, 0.7,
   "不是選最好的模型，而是判斷這次該信誰。",
   size=15.5, bold=True, color=ORANGE, spacing=1.25)
source(s, "Pilot study: TOAGA, 14 participants, 383 usable clips, 3 pose models.")
footer(s, 2)


# =====================================================================
# 03 — core technology
# =====================================================================
s = slide_new("02 / 核心技術")
slide_title(s, "把影片變成步態數字：五個階段，五種技術", size=27)
tx(s, 0.72, 1.42, 11.8, 0.35,
   "核心是深度學習（找關節點）與影像處理（清訊號、追像素）。",
   size=12.5, bold=True, color=TEAL)
steps = [
    ("1", "影片輸入", ["2 個機位、1080p、30 fps。", "先把影片拆成一張張畫面。"], "影像處理"),
    ("2", "關節點", ["三個深度學習模型：", "OpenPose", "AlphaPose", "Detectron", "找出肩、髖、膝、踝。"], "深度學習"),
    ("3", "清理訊號", ["把跳動的點接成曲線，", "濾掉雜訊，", "找出每一步。"], "訊號處理"),
    ("4", "可靠度融合", ["三個模型互相檢查；", "誰可靠，就多聽誰。"], "機器學習"),
    ("5", "光流補位", ["被遮住時，", "看像素往哪動，", "補回步伐時間。"], "光流"),
]
for i, (num, name, body, tech) in enumerate(steps):
    x = 0.72 + i * 2.36
    rect(s, x, 1.98, 2.22, 2.55, fill=TEAL_LIGHT if i != 4 else ORANGE_LIGHT, line=None)
    tx(s, x + 0.16, 2.10, 0.3, 0.3, num, size=11, bold=True,
       color=ORANGE if i == 4 else TEAL)
    tx(s, x + 0.45, 2.10, 1.62, 0.35, name, size=12.5, bold=True, color=INK)
    tx(s, x + 0.16, 2.55, 1.9, 1.4, body, size=10.0, color=INK, spacing=1.28)
    tx(s, x + 0.16, 4.08, 1.9, 0.25, tech, size=8.5, bold=True,
       color=ORANGE if i == 4 else TEAL)
    if i < 4:
        arrow(s, x + 2.24, 3.18, 0.11, 0.12, RULE)
tx(s, 0.72, 4.88, 11.8, 0.55,
   "每一步都可能出錯，所以每一步都留下「品質標記」。",
   size=21, bold=True, color=INK, spacing=1.15)
tx(s, 0.72, 5.48, 11.7, 0.55,
   "不是把模型換得更大，而是讓每個數字都帶著一張「可信度標籤」。",
   size=14, color=MUTED, spacing=1.3)
tx(s, 0.72, 6.18, 11.7, 0.35,
   "技術關鍵字：2D 深度學習姿態、梯度提升樹、RAFT 光流；重採樣、帶通濾波、峰值偵測。",
   size=10.2, color=MUTED, spacing=1.2)
footer(s, 3)


# =====================================================================
# 04 — literature
# =====================================================================
s = slide_new("03 / 文獻")
slide_title(s, "四篇關鍵論文：方法可行，但沒人回答「這次錯多少」", size=25)
cards = [
    ("2021 · IEEE TPAMI", "OpenPose",
     "把影片裡的人變成關節點，速度快、可重現。",
     "分數是「看到關節點」的分數，不是錯誤大小。"),
    ("2020 · IEEE JTEHM", "Ng et al.",
     "在長者自然走路的影片上，步態和活動力／跌倒風險有關。",
     "只看相關，沒有回答每次的誤差。"),
    ("2022 · Scientific Data", "TOAGA",
     "14 位長者、兩個視角、三個模型、11 位 Xsens。",
     "樣本小；相機和感測器沒有同步。"),
    ("2026 · IEEE JBHI", "Movement Anywhere",
     "開源平台，用主動學習讓追蹤更穩。",
     "重點是平台，不是跨模型可靠度。"),
]
cw, cgap = 2.83, 0.24
for i, (meta, name, did, left) in enumerate(cards):
    x = M + i * (cw + cgap)
    rect(s, x, 1.96, cw, 3.95, fill=None, line=RULE, line_w=0.8)
    tx(s, x + 0.18, 2.1, cw - 0.36, 0.28, meta, size=9.5, bold=True, color=TEAL)
    tx(s, x + 0.18, 2.42, cw - 0.36, 0.7, name, size=15.5, bold=True, color=INK,
       spacing=1.05)
    rule(s, x + 0.18, 3.12, cw - 0.36, RULE, 0.8)
    tx(s, x + 0.18, 3.24, cw - 0.36, 1.05, did, size=10.5, color=INK, spacing=1.28)
    tx(s, x + 0.18, 4.38, cw - 0.36, 0.22, "留下", size=9, bold=True, color=ORANGE)
    tx(s, x + 0.18, 4.62, cw - 0.36, 1.05, left, size=10.5, color=MUTED, spacing=1.28)
tx(s, M, 6.12, CW, 0.55,
   "共同空白：沒有人把「模型之間的意見不同」當成可靠度訊號。",
   size=16, bold=True, color=TEAL, spacing=1.25)
source(s, "Cao et al. 2021; Ng et al. 2020; Mehdizadeh et al. 2022; Ho & Tseng 2026. 另見 PathoOpenGait (IEEE JBHI 2024).")
footer(s, 4)


# =====================================================================
# 05 — what the literature leaves open
# =====================================================================
s = slide_new("03 / 文獻與缺口")
slide_title(s, "文獻證明「做得到」，但沒有回答「這次錯多少」", size=27)
items = [
    ("01", "自然走路的影片，可以產生有用的步態特徵。",
     "Ng 2020：在失智症長者的居家影片上，步態與活動力／跌倒風險相關。"),
    ("02", "公開資料讓結果可以被重現。",
     "TOAGA 2022：14 位長者、雙視角、三個模型、Xsens 參考。"),
    ("03", "但多數研究只報「平均準不準」。",
     "沒有報「這一段、這個人」的誤差，也沒有把模型分數當成不可靠的訊號。"),
]
for i, (num, head, sub) in enumerate(items):
    y = 2.0 + i * 1.18
    tx(s, 0.75, y, 0.5, 0.4, num, size=16, bold=True, color=TEAL)
    tx(s, 1.35, y - 0.02, 5.9, 0.4, head, size=16.5, bold=True, color=INK, spacing=1.2)
    tx(s, 1.35, y + 0.42, 5.85, 0.6, sub, size=11.8, color=MUTED, spacing=1.3)

rect(s, 7.62, 1.95, 5.0, 4.05, fill=ORANGE_LIGHT, line=None)
tx(s, 7.82, 2.08, 4.6, 0.3, "我們要補的洞", size=10.5, bold=True, color=ORANGE)
tx(s, 7.82, 2.42, 4.6, 1.15,
   "三個模型互相檢查、動作是否合理、畫面有沒有在動，估計每次誤差再合併。",
   size=13.5, bold=True, color=INK, spacing=1.4)
tx(s, 7.82, 3.58, 4.6, 0.5,
   "例：同一段影片，三個模型給 100、110、125 步／分。",
   size=10.2, color=MUTED, spacing=1.25)
tx(s, 7.82, 4.2, 4.6, 1.0,
   "不是選一個最好的模型，而是讓每個模型在它可靠的時候多說話。",
   size=11.8, color=ORANGE, bold=True, spacing=1.35)
tx(s, 7.82, 5.3, 4.6, 0.45,
   "這就是本研究要回答的問題。",
   size=13, bold=True, color=TEAL)
source(s, "Ng et al., IEEE JTEHM 8:2100609, 2020; Mehdizadeh et al., Sci Data 9:398, 2022.")
footer(s, 5)


# =====================================================================
# 06 — dataset
# =====================================================================
s = slide_new("04 / 資料集")
slide_title(s, "TOAGA：一份公開的高齡者走路資料集", size=25)
tx(s, 0.72, 1.48, 11.8, 0.35,
   "14 位長者、2 個視角、3 個深度學習模型、11 位感測器答案。",
   size=12.5, bold=True, color=TEAL)
rows = [
    ("參與者", "14 位，75–99 歲（平均 86.7）；11 女 / 3 男", 0.84),
    ("影片", "2 機位、1080p、30 fps；每人約 10 段，每段 11–12 秒", 0.84),
    ("關節點", "3 個深度學習模型：OpenPose、AlphaPose、Detectron", 0.84),
    ("感測器答案", "Xsens 3D 動作捕捉；11 位可用（3 位校正失敗）", 0.84),
    ("臨床量表", "TUG、POMA、BBS、跌倒史", 0.62),
    ("授權", "資料 CC0；論文 CC BY 4.0", 0.62),
]
y = 1.98
for i, (label, value, rh) in enumerate(rows):
    tx(s, 0.72, y + 0.06, 1.45, 0.32, label, size=11.5, bold=True, color=TEAL)
    tx(s, 2.2, y + 0.02, 5.75, rh - 0.12, value, size=11.2, color=INK, spacing=1.25)
    if i < 5:
        rule(s, 0.72, y + rh - 0.06, 7.2, RULE, 0.6)
    y += rh

rect(s, 8.3, 1.95, 4.25, 4.55, fill=None, line=RULE, line_w=0.8)
tx(s, 8.52, 2.08, 3.8, 0.3, "為什麼是這份資料？", size=10.5, bold=True, color=TEAL)
tx(s, 8.52, 2.4, 3.8, 1.35,
   ["· 公開、可重現", "· 有高齡者，不是年輕成人", "· 有 Xsens 可以當答案"],
   size=10.8, color=INK, spacing=1.55)
rule(s, 8.52, 3.82, 3.75, RULE, 0.6)
tx(s, 8.52, 3.95, 3.8, 0.3, "使用時的邊界", size=10.5, bold=True, color=ORANGE)
tx(s, 8.52, 4.27, 3.8, 1.25,
   ["· 樣本只有 14 位", "· 相機與 Xsens 沒有同步", "· 21% 檔案缺右腳踝信心值"],
   size=10.8, color=INK, spacing=1.55)
tx(s, 8.52, 5.55, 3.75, 0.5,
   "→ 所以我們只宣稱做得到的範圍。", size=10.5, bold=True, color=ORANGE)
source(s, "Mehdizadeh et al., Sci Data 9:398, 2022. DOI 10.1038/s41597-022-01495-z. Data CC0; paper CC BY 4.0.")
footer(s, 6)


# =====================================================================
# 07 — pilot design
# =====================================================================
s = slide_new("05 / 先導研究")
slide_title(s, "先導研究：用 383 段影片，把問題量出來", size=27)
tx(s, 0.72, 2.0, 5.8, 0.3, "我們怎麼做", size=10.5, bold=True, color=TEAL)
pipe = [
    ("394", "關節點資料檔"),
    ("30 Hz", "統一時間、補缺值"),
    ("0.5–4 Hz", "只留走路節奏"),
    ("峰值", "腳踝上下起伏"),
    ("383", "段 cadence（步／分）"),
]
for i, (a, b) in enumerate(pipe):
    y = 2.4 + i * 0.78
    rect(s, 0.72, y, 0.5, 0.5, fill=TEAL_LIGHT, line=None)
    tx(s, 0.72, y + 0.04, 0.5, 0.4, str(i + 1), size=12, bold=True, color=TEAL,
       align=PP_ALIGN.CENTER)
    tx(s, 1.38, y - 0.02, 1.5, 0.3, a, size=14, bold=True, color=INK)
    tx(s, 2.9, y + 0.02, 3.4, 0.35, b, size=11.5, color=MUTED)
    if i < 4:
        tx(s, 1.55, y + 0.45, 0.3, 0.25, "↓", size=12, color=RULE)

tx(s, 7.0, 2.0, 5.5, 0.3, "我們比了什麼", size=10.5, bold=True, color=TEAL)
facts = [
    ("14", "位長者"),
    ("116", "段三個模型都有"),
    ("11", "位有 Xsens 答案"),
    ("11", "段沒有規律步伐，排除"),
]
for i, (a, b) in enumerate(facts):
    y = 2.42 + i * 0.92
    tx(s, 7.0, y, 0.95, 0.4, a, size=20, bold=True, color=ORANGE)
    tx(s, 7.95, y + 0.02, 4.55, 0.6, b, size=11.8, color=INK, spacing=1.25)
    if i < 3:
        rule(s, 7.0, y + 0.76, 5.25, RULE, 0.7)

rect(s, 7.0, 5.92, 5.3, 0.68, fill=ORANGE_LIGHT, line=None)
tx(s, 7.12, 5.99, 5.05, 0.55,
   "先導研究＝正式實驗前的小測試；不切分、不調參。", size=10.2, bold=True,
   color=ORANGE, spacing=1.2)
source(s, "Exclusion reasons and missing-confidence counts are in pilot/results/excluded.csv and deck_numbers.json.")
footer(s, 7)


# =====================================================================
# 08 — result 1: model disagreement
# =====================================================================
s = slide_new("05 / 結果一")
slide_title(s, "同一批人，三個模型最多差 28.6 步／分", size=28)
s.shapes.add_picture(str(FIG / "fig2_cadence_models.png"), Inches(0.55), Inches(1.85),
                     width=Inches(6.55))
tx(s, 7.95, 1.92, 4.5, 0.3, "14 位長者的中位數", size=10.5, bold=True, color=TEAL)
tx(s, 7.95, 2.25, 2.1, 0.8, "9.6", size=46, bold=True, color=TEAL, spacing=0.9)
tx(s, 9.35, 2.5, 3.0, 0.4, "步／分（平均差距）", size=10.8, color=MUTED)
tx(s, 7.95, 3.02, 2.1, 0.8, "28.6", size=46, bold=True, color=ORANGE, spacing=0.9)
tx(s, 9.35, 3.27, 3.0, 0.4, "步／分（最大差距）", size=10.8, color=MUTED)
rule(s, 7.95, 3.88, 4.4, RULE, 0.8)
tx(s, 7.95, 4.0, 4.4, 1.7, [
    "逐段：平均差 11.9，最差 89.2。",
    "OpenPose 10/125 段 >140 步／分，最高 200。",
    "4 位受試者一直被某模型拉開 >10 步／分。",
], size=11.8, color=INK, spacing=1.35, space_after=8)
tx(s, 7.95, 5.82, 4.4, 0.4, "這不是隨機雜訊，是系統性偏差。",
   size=12.5, bold=True, color=ORANGE, spacing=1.2)
source(s, "n = 14 subject medians; clip-level n = 116.", y=6.42, w=4.4, x=7.95)
footer(s, 8)


# =====================================================================
# 09 — result 2: Xsens
# =====================================================================
s = slide_new("05 / 結果二")
slide_title(s, "和感測器一比，錯的不是亂跳，而是每次都多算一點", size=25)
s.shapes.add_picture(str(FIG / "fig3_pose_vs_xsens.png"), Inches(0.55), Inches(1.9),
                     width=Inches(5.7))
rows = [
    ("AlphaPose", "r = .988", "MAE 1.9", TEAL),
    ("Detectron", "r = .995", "MAE 0.9", GOLD),
    ("OpenPose", "r = .312", "MAE 11.0", ORANGE),
]
for i, (name, r, mae, col) in enumerate(rows):
    y = 1.98 + i * 0.6
    tx(s, 6.65, y, 1.6, 0.35, name, size=13, bold=True, color=col)
    tx(s, 8.35, y, 1.15, 0.35, r, size=13, color=INK)
    tx(s, 9.65, y, 1.3, 0.35, mae, size=13, bold=True, color=INK)
    rule(s, 6.65, y + 0.46, 4.85, RULE, 0.6)
tx(s, 6.65, 3.8, 5.1, 0.55,
   "r 越接近 1，排序越一致；MAE 是平均差幾步。",
   size=11, color=MUTED, spacing=1.2)
tx(s, 6.65, 4.35, 5.1, 0.95,
   "OpenPose 不是亂跳，而是每次都把步數算多，連排名都亂了。",
   size=14, bold=True, color=INK, spacing=1.3)
rect(s, 6.65, 5.35, 5.25, 1.1, fill=TEAL_LIGHT, line=None)
tx(s, 6.8, 5.42, 5.0, 0.95,
   ["三個模型平均 4.44｜中位數 1.41｜事後最好 0.89",
    "0.89 是事後知道誰最好，實務做不到，只能當上限。",
    "白話：平均會被最差的拉走，中位數不會。"],
   size=10.2, bold=True, color=TEAL, spacing=1.22)
source(s, "Subject-level cadence vs Xsens, n = 11. Oracle = best single model per participant (not deployable).")
footer(s, 9)


# =====================================================================
# 10 — result 3: confidence
# =====================================================================
s = slide_new("05 / 結果三")
slide_title(s, "模型自己給的分數，和它錯多少無關", size=28)
s.shapes.add_picture(str(FIG / "fig4_confidence_vs_error.png"), Inches(0.55), Inches(1.9),
                     width=Inches(6.25))
tx(s, 7.3, 1.9, 4.8, 0.3, "OPENPOSE", size=10.5, bold=True, color=ORANGE)
tx(s, 7.3, 2.2, 3.7, 0.8, "ρ = 0.07", size=46, bold=True, color=ORANGE, spacing=0.9)
tx(s, 7.3, 3.02, 4.8, 0.4, "p = 0.45｜n = 116 段", size=11.8, color=MUTED)
tx(s, 7.3, 3.42, 4.75, 0.8,
   "分數高，只代表「看到關節點」，不代表答對。", size=14.5, bold=True, color=INK,
   spacing=1.3)
rule(s, 7.3, 4.28, 4.6, RULE, 0.8)
tx(s, 7.3, 4.4, 4.6, 0.3, "平均踝關節信心度", size=9.5, bold=True, color=TEAL)
conf_rows = [("AlphaPose", "0.76", TEAL), ("OpenPose", "0.85", ORANGE), ("Detectron", "0.26", INK)]
for i, (name, val, col) in enumerate(conf_rows):
    y = 4.74 + i * 0.38
    tx(s, 7.3, y, 1.7, 0.3, name, size=10.8, color=col, bold=True)
    tx(s, 9.15, y, 0.9, 0.3, val, size=10.8, bold=True, color=INK)
tx(s, 7.3, 5.98, 4.65, 0.6,
   "0.85 最不準；0.26 最準。",
   size=10.5, bold=True, color=ORANGE, spacing=1.2)
source(s, "OpenPose confidence vs |OpenPose − mean(AlphaPose, Detectron)|, clip level, n = 116.")
footer(s, 10)


# =====================================================================
# 11 — research question and hypotheses
# =====================================================================
s = slide_new("06 / 研究問題")
slide_title(s, "我們想回答的問題", size=28)
rect(s, 0.72, 1.9, 11.85, 1.55, fill=TEAL_LIGHT, line=None)
tx(s, 0.95, 2.0, 1.0, 0.3, "RQ", size=10.5, bold=True, color=TEAL)
tx(s, 0.95, 2.28, 11.3, 1.05,
   "如果沒有標準答案，我們能不能用三個模型彼此檢查、用動作合不合理、用畫面有沒有在動，猜出「這一次誰可能錯」，再把答案合成一個更可靠的數字？",
   size=14.5, bold=True, color=INK, spacing=1.3)
hyps = [
    ("H1", "主要：cadence 更準", "MAE 11.0 → ≤3.0；r .31 → ≥.90；不劣於最佳單模型 0.6 以內。", TEAL),
    ("H1b", "可靠度真的有用", "預測誤差 vs 實際誤差 ρ ≥ .60（原始信心只有 .07）。", TEAL),
    ("H2", "光流補時間", "低可靠度窗口的 step-time interval 誤差 ↓ ≥20%。", GOLD),
    ("H3", "臨床關聯還在", "與 TUG／POMA 的 |ρ| ≥ .50 或非劣性；BBS 探索性。", MUTED),
]
for i, (tag, head, body, col) in enumerate(hyps):
    x = 0.72 + (i % 2) * 6.0
    y = 3.72 + (i // 2) * 1.22
    tx(s, x, y, 0.7, 0.4, tag, size=15, bold=True, color=col)
    tx(s, x + 0.75, y - 0.02, 5.15, 0.35, head, size=13.5, bold=True, color=INK)
    tx(s, x + 0.75, y + 0.33, 5.1, 0.75, body, size=11.8, color=MUTED, spacing=1.3)
tx(s, 0.72, 6.18, 11.8, 0.4,
   "白話：MAE 是平均差幾步，r 是排序像不像，ρ 是猜誤差準不準；cadence 對鏡頭遠近最不敏感。",
   size=10.5, color=TEAL, bold=True)
source(s, "H1 target is bounded by the preliminary study fusion ceiling: median3 = 1.41, oracle = 0.89 MAE.", y=6.66)
footer(s, 11)


# =====================================================================
# 12 — method overview
# =====================================================================
s = slide_new("07 / 方法")
slide_title(s, "四個模組，像四位專家互相檢查", size=28)
mods = [
    ("A", "分數校正", "把三個模型的分數，換算成同一把尺。", "H1b", TEAL),
    ("B", "動作檢查", "步時間、左右差、速度連續性；不合理就降權。", "H1b / H1", TEAL),
    ("C", "共識模型", "用模型差異、訊號週期性、缺值率，估計誰可能錯。", "H1", TEAL),
    ("D", "光流補位", "姿勢消失時，用畫面移動補回步伐時間。", "H2", GOLD),
]
for i, (tag, name, body, hyp, col) in enumerate(mods):
    x = 0.72 + i * 3.0
    rect(s, x, 2.1, 2.75, 1.75, fill=None, line=RULE, line_w=0.9)
    tx(s, x + 0.18, 2.22, 0.4, 0.35, tag, size=18, bold=True, color=col)
    tx(s, x + 0.58, 2.22, 2.0, 0.35, name, size=13.5, bold=True, color=INK)
    tx(s, x + 0.18, 2.66, 2.4, 0.95, body, size=10.5, color=MUTED, spacing=1.3)
    tx(s, x + 0.18, 3.56, 1.6, 0.25, hyp, size=9.5, bold=True, color=col)
    if i < 3:
        arrow(s, x + 2.8, 2.88, 0.13, 0.12, RULE)
rect(s, 0.72, 4.12, 11.85, 0.02, fill=RULE)
tx(s, 0.72, 4.28, 3.0, 0.35, "P1 = A + B", size=12, bold=True, color=TEAL)
tx(s, 2.8, 4.28, 3.0, 0.35, "P2 = P1 + C", size=12, bold=True, color=TEAL)
tx(s, 5.1, 4.28, 4.5, 0.35, "P3 = P2 + D（條件式啟用）", size=12, bold=True, color=GOLD)
tx(s, 0.72, 4.82, 11.8, 0.85,
   "B0–B3 都用同一套前處理與找步伐的方法，只換「用哪個模型」與「怎麼合併」。這樣比的才是方法，不是運氣。",
   size=13, color=INK, spacing=1.4)
rect(s, 0.72, 5.92, 11.85, 0.02, fill=RULE)
tx(s, 0.72, 6.02, 5.9, 0.3, "主要終點：每位長者的 cadence（對感測器答案）", size=10.5, bold=True, color=ORANGE)
tx(s, 7.0, 6.02, 5.5, 0.3, "不宣稱每一幀的 3D 正確答案", size=10.5, bold=True, color=ORANGE)
tx(s, 0.72, 6.38, 11.8, 0.35,
   "「降權」就是少聽它一點，不是把它刪掉。", size=10.5, color=MUTED)
footer(s, 12)


# =====================================================================
# 13 — preprocessing
# =====================================================================
s = slide_new("07 / 方法｜前處理")
slide_title(s, "同一個前處理，會讓一個模型變好、另一個變壞", size=25)
s.shapes.add_picture(str(FIG / "fig5_preprocess.png"), Inches(0.5), Inches(1.9),
                     width=Inches(6.7))
tx(s, 7.55, 1.95, 4.8, 0.3, "Cadence MAE（步／分）", size=10, bold=True, color=TEAL)
tx(s, 9.45, 2.25, 1.2, 0.3, "B0", size=10, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
tx(s, 10.75, 2.25, 1.2, 0.3, "B1", size=10, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
rows = [
    ("OpenPose", "10.36", "11.00", ORANGE),
    ("AlphaPose", "3.16", "1.92", TEAL),
    ("Detectron", "2.62", "0.93", GOLD),
]
for i, (name, b0, b1, col) in enumerate(rows):
    y = 2.6 + i * 0.52
    tx(s, 7.55, y, 1.65, 0.3, name, size=11.2, bold=True, color=col)
    tx(s, 9.45, y, 1.2, 0.3, b0, size=11.2, color=INK, align=PP_ALIGN.CENTER)
    tx(s, 10.75, y, 1.2, 0.3, b1, size=11.2, bold=True, color=INK, align=PP_ALIGN.CENTER)
    rule(s, 7.55, y + 0.36, 4.25, RULE, 0.6)
tx(s, 7.55, 4.3, 4.55, 1.0,
   ["B0：把曲線抹平（移動平均 + 4 Hz 低通）",
    "B1：只留走路節奏（0.5–4 Hz 帶通）+ 找峰值"],
   size=10.2, color=MUTED, spacing=1.35, space_after=5)
tx(s, 7.55, 5.35, 4.5, 1.05,
   "所以沒有「一種前處理適用所有人」；我們讓模型學會它什麼時候會失準。",
   size=11.5, bold=True, color=ORANGE, spacing=1.3)
source(s, "B0/B1 comparison on the 11 participants with Xsens; same event logic, different filter chain.", y=6.76)
footer(s, 13)


# =====================================================================
# 14 — P1 calibration and kinematic checks
# =====================================================================
s = slide_new("07 / 方法｜P1")
slide_title(s, "先把三個模型的分數，換算成同一把尺", size=27)
tx(s, 0.72, 1.95, 5.5, 0.3, "A｜分數校正", size=10.5, bold=True, color=TEAL)
tx(s, 0.72, 2.28, 5.5, 0.85,
   "像把三位老師的評分，對照同一份標準答案，換算成可比較的分數。",
   size=14, color=INK, spacing=1.35)
tx(s, 0.72, 3.12, 5.5, 0.3, "怎麼做？", size=10.5, bold=True, color=TEAL)
tx(s, 0.72, 3.42, 5.5, 1.0,
   "每次留一位長者當測試，用其他位長者學一條「分數 → 誤差」的對照表（isotonic regression）。",
   size=11.5, color=INK, spacing=1.35)
tx(s, 0.72, 4.5, 5.5, 0.3, "沒有標準答案怎麼辦？", size=10.5, bold=True, color=ORANGE)
tx(s, 0.72, 4.8, 5.45, 0.95,
   "先看三個模型是否同意、動作是否合理；再用 11 位感測器資料做外部檢查。",
   size=11.5, color=INK, spacing=1.35)
tx(s, 0.72, 5.8, 5.4, 0.4,
   "輸出 0–1 的可靠度：0.8 代表「這次可以比較相信」。",
   size=10.5, bold=True, color=TEAL, spacing=1.25)

rect(s, 6.55, 1.98, 0.008, 3.9, fill=RULE)
tx(s, 6.85, 1.95, 5.5, 0.3, "B｜動作檢查", size=10.5, bold=True, color=TEAL)
checks = [
    ("步時間", "0.5–2.5 秒"),
    ("Cadence", "48–240 步／分"),
    ("左右差", "步時間差 <20%"),
    ("連續性", "腳踝軌跡沒有跳點"),
]
for i, (a, b) in enumerate(checks):
    y = 2.35 + i * 0.58
    tx(s, 6.85, y, 1.35, 0.3, a, size=11.2, bold=True, color=INK)
    tx(s, 8.2, y, 3.9, 0.3, b, size=11.2, color=MUTED)
    rule(s, 6.85, y + 0.38, 5.2, RULE, 0.6)
tx(s, 6.85, 4.85, 5.2, 0.85,
   "不是丟掉，而是降權並標記，避免只留下好看的片段。",
   size=11.2, color=ORANGE, bold=True, spacing=1.3)
tx(s, 6.85, 5.65, 5.2, 0.55,
   "例：OpenPose 260 步／分的段會被標記，而不是消失。",
   size=10.5, color=MUTED, spacing=1.3)
tx(s, 0.72, 6.35, 11.8, 0.35,
   "P1 = 分數校正 + 動作檢查 + 可靠度加權融合（先不加光流）。",
   size=11, bold=True, color=TEAL)
source(s, "P1 = calibration + kinematic validation + reliability-weighted fusion; no optical flow yet.", y=6.76)
footer(s, 14)


# =====================================================================
# 15 — P2 consensus reliability
# =====================================================================
s = slide_new("07 / 方法｜P2")
slide_title(s, "不是挑最自信的，而是估計每個模型這次錯多少", size=25)
tx(s, 0.72, 1.95, 5.4, 0.3, "輸入特徵", size=10.5, bold=True, color=TEAL)
feats = ["校正後信心", "跨模型 cadence 差異", "踝訊號的週期性", "缺值率／遮擋", "動作合理性分數"]
for i, f in enumerate(feats):
    chip(s, 0.72, 2.35 + i * 0.58, 3.45, 0.42, f, color=TEAL, fill=TEAL_LIGHT, size=10.8)

tx(s, 4.55, 1.95, 3.6, 0.3, "預測目標", size=10.5, bold=True, color=ORANGE)
tx(s, 4.55, 2.32, 3.4, 0.45, "這次偏離共識多少", size=17, bold=True, color=ORANGE)
tx(s, 4.55, 2.8, 3.4, 0.3, "| cadence_i − 共識 |", size=10.5, color=MUTED)
tx(s, 4.55, 3.12, 3.35, 0.9,
   "共識 = 另外兩個模型都同意的答案，當作臨時裁判。",
   size=10.8, color=INK, spacing=1.35)
tx(s, 4.55, 4.1, 3.4, 0.3, "模型", size=10.5, bold=True, color=TEAL)
tx(s, 4.55, 4.42, 3.35, 0.85,
   "梯度提升樹（一種機器學習）＋ 每次留一位長者測試。",
   size=11, color=INK, spacing=1.3)

rect(s, 8.2, 1.95, 0.02, 4.45, fill=RULE)
tx(s, 8.45, 1.95, 4.2, 0.3, "合併規則", size=10.5, bold=True, color=TEAL)
tx(s, 8.45, 2.3, 4.2, 0.55, "w_i ∝ 1 / (σ̂_i² + ε)", size=21, bold=True, color=TEAL)
tx(s, 8.45, 2.86, 4.2, 0.3, "越不確定，權重越小。", size=10.5, color=MUTED)
tx(s, 8.45, 3.2, 4.2, 1.2,
   ["用加權中位數，不是加權平均。", "像 OpenPose 這種特別離譜的答案，不會因為還有一點權重就把結果拉走。"],
   size=11.2, color=INK, spacing=1.35, space_after=6)
rect(s, 8.45, 4.55, 4.1, 1.35, fill=ORANGE_LIGHT, line=None)
tx(s, 8.6, 4.64, 3.8, 1.15,
   "安全閥：如果三個模型都很不確定，就退回三個模型的中位數，標記「這次不可靠」，不給單一數字。",
   size=10.5, bold=True, color=ORANGE, spacing=1.3)
tx(s, 0.72, 6.1, 11.8, 0.35,
   "P2 = P1 + C；B3（三個模型中位數，MAE 1.41）是必須打敗的強對照。",
   size=11.5, bold=True, color=INK)
source(s, "Features are computed per clip; the reliability target is cross-model deviation, then validated against Xsens error.")
footer(s, 15)


# =====================================================================
# 16 — P3 optical flow
# =====================================================================
s = slide_new("07 / 方法｜P3")
slide_title(s, "姿勢消失時，畫面還在動", size=29)
flow = [
    ("1", "腳踝小框", "以腳踝為中心，框出附近一小塊畫面"),
    ("2", "看像素流動", "RAFT（深度學習）＋ Farnebäck（古典）"),
    ("3", "只看上下", "看腳部區域的週期性"),
    ("4", "對回步伐", "把光流的節奏對回關節點的步伐"),
]
for i, (n, name, sub) in enumerate(flow):
    x = 0.72 + i * 2.95
    rect(s, x, 2.12, 2.6, 1.42, fill=ORANGE_LIGHT if i == 3 else TEAL_LIGHT, line=None)
    tx(s, x + 0.16, 2.23, 0.3, 0.3, n, size=12, bold=True, color=ORANGE if i == 3 else TEAL)
    tx(s, x + 0.48, 2.23, 2.0, 0.3, name, size=13, bold=True, color=INK)
    tx(s, x + 0.16, 2.68, 2.3, 0.7, sub, size=10, color=INK, spacing=1.2)
    if i < 3:
        arrow(s, x + 2.68, 2.78, 0.18, 0.13, RULE)
tx(s, 0.72, 3.95, 5.7, 0.3, "為什麼只補時間？", size=10.5, bold=True, color=ORANGE)
tx(s, 0.72, 4.27, 5.55, 1.6,
   ["光流就是「畫面裡每個像素往哪裡移動」。", "它沒有絕對尺度，不能給 cadence 的絕對值；但能回答「什麼時候發生」。", "像看影子猜腳步：知道節奏，但不知道實際幾公分。"],
   size=12, color=INK, spacing=1.4, space_after=8)
tx(s, 0.72, 6.08, 5.5, 0.4,
   "光流是「時間的備援」，不是「尺度的來源」。",
   size=11.5, bold=True, color=TEAL)
tx(s, 6.65, 3.95, 5.5, 0.3, "什麼時候啟動？", size=10.5, bold=True, color=TEAL)
conds = ["pose 缺幀或被遮住", "可靠度 < 0.4", "兩個模型的事件時間差 > 0.15 秒"]
for i, c in enumerate(conds):
    tx(s, 6.65, 4.3 + i * 0.42, 5.4, 0.35, "· " + c, size=11.5, color=INK)
tx(s, 6.65, 5.62, 5.45, 0.8,
   "H2：低可靠度窗口的 step-time interval 誤差 ↓ ≥20%；不改 cadence 的絕對值。",
   size=11.2, bold=True, color=TEAL, spacing=1.3)
source(s, "P3 = P2 + flow rescue; optical flow is a timing prior, never a scale source.")
footer(s, 16)


# =====================================================================
# 17 — experimental design
# =====================================================================
s = slide_new("08 / 實驗")
slide_title(s, "四個對照組、三個提案版本，同一批人比", size=25)
tx(s, 0.72, 1.95, 5.6, 0.3, "對照組（BASELINES）", size=10.5, bold=True, color=MUTED)
base = [
    ("B0", "只用 OpenPose", "照原始程式：抹平 + 低通", "重現原始流程"),
    ("B1", "OpenPose + 帶通", "只留走路節奏 + 找峰值", "我們的前處理"),
    ("B2", "AlphaPose / Detectron", "各自單獨使用", "最強單一模型"),
    ("B3", "三個模型取中位數", "median3", "最強融合對照"),
]
for i, (tag, name, desc, role) in enumerate(base):
    y = 2.3 + i * 0.95
    tx(s, 0.72, y, 0.55, 0.3, tag, size=13, bold=True, color=MUTED)
    tx(s, 1.35, y - 0.02, 2.6, 0.3, name, size=11.5, bold=True, color=INK)
    tx(s, 1.35, y + 0.31, 3.0, 0.5, desc, size=9.5, color=MUTED, spacing=1.2)
    tx(s, 4.55, y + 0.02, 1.6, 0.3, role, size=9.5, color=MUTED, align=PP_ALIGN.RIGHT)
    rule(s, 0.72, y + 0.78, 5.45, RULE, 0.6)

rect(s, 6.55, 1.9, 0.02, 4.5, fill=RULE)
tx(s, 6.85, 1.95, 5.5, 0.3, "提案版本（PROPOSED）", size=10.5, bold=True, color=TEAL)
prop = [
    ("P1", "分數校正 + 動作檢查", "先讓三個模型的分數可比，再排除不合理", "H1b, H1"),
    ("P2", "+ 共識可靠度", "估計每個模型這次錯多少，再加權中位數", "H1"),
    ("P3", "+ 光流補位", "低可靠度時，補回步伐時間", "H2"),
]
for i, (tag, name, desc, hyp) in enumerate(prop):
    y = 2.32 + i * 1.05
    tx(s, 6.85, y, 0.55, 0.3, tag, size=13, bold=True, color=TEAL)
    tx(s, 7.48, y - 0.02, 3.7, 0.3, name, size=12, bold=True, color=INK)
    tx(s, 7.48, y + 0.31, 4.0, 0.5, desc, size=9.8, color=MUTED, spacing=1.2)
    tx(s, 11.6, y + 0.02, 0.9, 0.3, hyp, size=9.3, bold=True, color=TEAL, align=PP_ALIGN.RIGHT)

rect(s, 6.85, 5.58, 5.45, 0.95, fill=TEAL_LIGHT, line=None)
tx(s, 7.0, 5.66, 5.15, 0.8,
   "驗證方式：每次留一位長者當測試，11 位有感測器答案的長者輪流。",
   size=10.2, bold=True, color=TEAL, spacing=1.25)
tx(s, 0.72, 6.5, 5.5, 0.3, "主要終點：每位長者的 cadence（每分鐘幾步）", size=9.5, color=ORANGE)
footer(s, 17)


# =====================================================================
# 18 — evaluation
# =====================================================================
s = slide_new("08 / 評估")
slide_title(s, "先把「成功」說清楚", size=29)
headers = [("終點", 0.72, 2.4), ("怎麼量", 3.15, 2.5), ("目標", 5.7, 6.8)]
for h, x, w in headers:
    tx(s, x, 1.95, w, 0.28, h, size=9.5, bold=True, color=TEAL)
rule(s, 0.72, 2.26, 11.8, INK, 1.2)
rows = [
    ("主要｜cadence", "MAE、排序 r（Xsens）", "MAE ≤ 3.0；r ≥ .90；不劣於最佳單模型 0.6 以內", ORANGE),
    ("H1b｜可靠度", "猜的誤差 vs 實際誤差的 ρ", "ρ ≥ .60（原始信心 vs 共識偏離只有 .07）", TEAL),
    ("H2｜事件時間", "步伐時間差的 MAE", "較 P2 ↓ ≥20%", GOLD),
    ("H3｜臨床關聯", "TUG／POMA 相關 |ρ|", "≥ .50 或非劣性；BBS 探索性", MUTED),
]
for i, (a, b, c, col) in enumerate(rows):
    y = 2.4 + i * 0.92
    tx(s, 0.72, y, 2.3, 0.35, a, size=11.2, bold=True, color=col)
    tx(s, 3.15, y, 2.5, 0.65, b, size=10.2, color=INK, spacing=1.2)
    tx(s, 5.7, y, 6.8, 0.7, c, size=11.2, color=INK, spacing=1.25)
    rule(s, 0.72, y + 0.76, 11.8, RULE, 0.6)
tx(s, 0.72, 6.02, 11.8, 0.3,
   "統計：配對 Wilcoxon、bootstrap 95% CI（10,000 次）、LOO。",
   size=9.5, color=MUTED, spacing=1.0)
tx(s, 0.72, 6.34, 11.8, 0.3,
   "決策：H1 未達但 H1b 成立 → 可靠度仍有貢獻；皆未達 → 退回 median3 + 品質標記。",
   size=9.5, color=MUTED, spacing=1.0)
tx(s, 0.72, 6.66, 11.8, 0.3,
   "白話：MAE 越小越準；r 越接近 1 排序越一致；ρ 越高越能猜中誤差。",
   size=9.5, color=TEAL, bold=True, spacing=1.0)
footer(s, 18)


# =====================================================================
# 19 — timeline and risks
# =====================================================================
s = slide_new("09 / 時程與風險")
slide_title(s, "3 週，兩個人的驗證路徑", size=29)
phases = [
    ("W1", "掛載 pose root", "TOAGA pose 掛載；stress harness 可跑"),
    ("W1", "35 條件壓力測試", "時間窗、時移、濾波、峰值、掉幀"),
    ("W1", "重跑 100%／80%", "G1 ≤ 1.20；G4 ≥ 0.30"),
    ("W2", "Health&Gait 80 clips", "40 位 × 2 段；中央 80%"),
    ("W2", "三模型推論與 S3", "S3 不劣於 Detectron"),
    ("W3", "20 頁定版與 QA", "文件同步、manifest、QA"),
]
for i, (week, name, desc) in enumerate(phases):
    y = 1.98 + i * 0.75
    tx(s, 0.72, y, 0.8, 0.3, week, size=11, bold=True, color=TEAL)
    tx(s, 1.6, y - 0.02, 2.3, 0.3, name, size=11, bold=True, color=INK)
    tx(s, 3.9, y + 0.01, 2.35, 0.4, desc, size=9.2, color=MUTED)
    if i < 5:
        rule(s, 0.72, y + 0.58, 5.45, RULE, 0.5)
tx(s, 6.65, 1.95, 5.5, 0.3, "風險與對策", size=10.5, bold=True, color=ORANGE)
risks = [
    ("感測器答案只有 11 位", "每次留一位驗證；不做次族群宣稱"),
    ("影片和感測器沒有對時", "只比整體步數與步時間分布"),
    ("外部驗證下載不完整", "Day 10 前未完成只報 AlphaPose-only，標記 incomplete"),
]
for i, (a, b) in enumerate(risks):
    y = 2.35 + i * 1.12
    tx(s, 6.65, y, 5.35, 0.35, a, size=12, bold=True, color=INK)
    tx(s, 6.65, y + 0.34, 5.3, 0.55, b, size=10.2, color=MUTED, spacing=1.25)
    rule(s, 6.65, y + 0.92, 5.3, RULE, 0.6)
tx(s, 0.72, 6.5, 11.8, 0.3,
   "每個工作包一個檢查點：能跑、能重現、能解釋，才往下走。", size=10.5, bold=True, color=TEAL)
footer(s, 19)


# =====================================================================
# 20 — conclusion
# =====================================================================
s = slide_new("10 / 結論")
slide_title(s, "我們想讓「不確定」變成方法的一部分", size=30)
takeaways = [
    ("01", "問題是真的",
     "同一批人，三個模型最多差 28.6 步／分；模型分數和錯誤無關（ρ = 0.07）。"),
    ("02", "方法說得通",
     "用三個深度學習模型互相檢查、動作檢查、光流，估計每次誤差，再加權合併。"),
    ("03", "目標很清楚",
     "cadence MAE ≤ 3.0（平均差 ≤3 步／分）、r ≥ .90，且不劣於最佳單模型。"),
]
for i, (num, head, body) in enumerate(takeaways):
    y = 1.98 + i * 1.08
    tx(s, 0.75, y, 0.65, 0.4, num, size=16, bold=True, color=TEAL)
    tx(s, 1.5, y - 0.02, 10.9, 0.35, head, size=17, bold=True, color=INK)
    tx(s, 1.5, y + 0.38, 10.9, 0.6, body, size=11.8, color=MUTED, spacing=1.3)
rect(s, 0.72, 5.35, 11.85, 0.95, fill=TEAL, line=None)
tx(s, 0.95, 5.47, 11.4, 0.7,
   "如果成功，臨床拿到的不是一個漂亮的數字，而是一個「附帶可信度」的數字。",
   size=15, bold=True, color=WHITE, spacing=1.2)
tx(s, 0.72, 6.5, 11.8, 0.3,
   "先導研究已經證明問題存在；接下來是三週驗證，再進入正式實驗。謝謝，歡迎挑戰我們的 H1b。",
   size=11.5, bold=True, color=TEAL)
footer(s, 20)


prs.save(OUT)
print("saved", OUT, "slides:", len(prs.slides))
