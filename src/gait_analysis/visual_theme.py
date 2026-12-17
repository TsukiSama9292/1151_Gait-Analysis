"""簡報與圖表的單一視覺主題模組。

所有顏色、字級、間距與圖表語意都集中在這裡；``visuals.py`` 與 ``deck.py``
只透過本模組取用 token，不在各頁各自hard-code色碼或字級。

主題原則（研究手稿方向）：純白底、近黑文字、深墨藍主色與少量暗紅強調；
標題用襯線字、正文用黑體，靠留白與字級分層，不靠頂部色條或標題底線。
墨綠色框、米白色底、深橘黃輔助色、紫色漸層、奶油色加陶土色、裝飾光暈、
卡片牆、無意義編號與 emoji 圖示都不屬於這套語彙。
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

FONT_NAME = "Noto Sans CJK TC"
HEADING_FONT_NAME = "Noto Serif CJK TC"
# DejaVu 不含 CJK 字形；先把具 CJK 覆蓋的後備字型排在前面，避免 Noto
# 缺字重時默默漏掉繁體中文。圖表內文維持黑體，只有簡報標題用襯線字。
FALLBACK_FONTS = ("Noto Sans CJK TC", "Droid Sans Fallback", "DejaVu Sans")

# 基礎色票：純白底、近黑文字、深墨藍主色與少量暗紅強調（研究手稿方向）。
PALETTE: Mapping[str, str] = MappingProxyType(
    {
        "canvas": "#FFFFFF",
        "surface": "#FFFFFF",
        "surface_alt": "#F3F3F1",
        "ink": "#191919",
        "ink_muted": "#4F5B66",
        "line": "#D8DDE3",
        "line_soft": "#E8ECEF",
        "primary": "#23405E",
        "primary_mid": "#637D99",
        "primary_soft": "#DDE5EE",
        "accent": "#8C3B2E",
        "accent_soft": "#F3E2DC",
    }
)

# 模型色彩語意：AlphaPose／Detectron／OpenPose 各有獨立色與標記形狀。
MODEL_COLORS: Mapping[str, str] = MappingProxyType(
    {
        "AlphaPose": "#2A9D8F",
        "Detectron": "#3D5A80",
        "OpenPose": "#7D6E63",
    }
)

MODEL_MARKERS: Mapping[str, str] = MappingProxyType(
    {
        "AlphaPose": "o",
        "Detectron": "s",
        "OpenPose": "^",
    }
)

# 左右側色彩語意：只用在側別標示，不與模型或品質旗標共用色碼。
SIDE_COLORS: Mapping[str, str] = MappingProxyType(
    {
        "left": "#9C3D6B",
        "right": "#6B6B2E",
    }
)

# 品質旗標色彩語意：通過／謹慎／停止，永遠搭配文字標籤與不同符號。
QUALITY_COLORS: Mapping[str, str] = MappingProxyType(
    {
        "pass": "#166534",
        "caution": "#7A5C00",
        "stop": "#7F1D1D",
    }
)

# 覆蓋結果（命中／未命中）語意，與模型、左右側、品質旗標分開。
OUTCOME_COLORS: Mapping[str, str] = MappingProxyType(
    {
        "hit": "#1C6B4A",
        "miss": "#7A4A12",
    }
)

# 相機視角語意：同相機與跨相機對照（cross 與主色相同，屬同語意）。
CAMERA_COLORS: Mapping[str, str] = MappingProxyType(
    {
        "same": "#4B5563",
        "cross": "#23405E",
    }
)

# 資料集就緒語意（可以／不可以／待執行），不共用測量品質旗標色彩。
READINESS_COLORS: Mapping[str, str] = MappingProxyType(
    {
        "ready": "#2563EB",
        "blocked": "#B91C1C",
        "pending": "#6B7280",
    }
)

# 單色系順序色階（避免紫色或多色漸層），由淺到深的墨藍階。
SEQUENTIAL_COLORS: tuple[str, ...] = (
    "#EEF3F9",
    "#B7CDE8",
    "#6E9BD3",
    "#23405E",
    "#123B6D",
)

# 匯出選用的禁用色票指紋，測試與文件共用同一份清單。
BANNED_HEX_COLORS: tuple[str, ...] = (
    "#0B6E5B",  # 舊版墨綠主色
    "#1F3A5F",  # 舊版深藍墨框
    "#A85D12",  # 舊版深橘黃輔助色
    "#B26A00",  # 深橘黃變體
    "#F7F7F4",  # 舊版米白紙色
    "#F5F0E6",  # 奶油色
    "#C96F53",  # 陶土色
    "#7C3AED",  # 紫色漸層起點
    "#4C1D95",  # 紫色漸層終點
    "#1D5FBF",  # 舊版亮藍主色（模板藍）
    "#C0392B",  # 舊版亮紅強調
    "#F7F9FC",  # 舊版冷白底（帶藍灰色偏）
)

BANNED_MOTIFS: tuple[str, ...] = (
    "墨綠色框",
    "米白色底",
    "深橘黃輔助色",
    "紫色漸層",
    "奶油色加陶土色",
    "裝飾性光暈",
    "卡片牆",
    "無意義編號",
    "emoji 圖示",
)

# 圖表字級（以 10×5.625 吋、200 dpi 畫布為基準）。單張視覺在標準頁
# 實際顯示寬約 8.53 吋（約 85% 縮放），內文 11.5–13pt 仍約 9.8–11pt；
# 並排圖表每張實際寬約 6.08 吋（約 61% 縮放），封面視覺約 5.65 吋
# （約 57% 縮放），兩者另備 PAIR_CHART_TYPE 放大字級。數字與下限見
# docs/design-directions.md 與測試。
CHART_TYPE: Mapping[str, float] = MappingProxyType(
    {
        "figure_title_pt": 19.0,
        "panel_title_large_pt": 18.0,
        "panel_title_medium_pt": 16.0,
        "panel_title_pt": 15.0,
        "axis_label_pt": 13.5,
        "tick_strong_pt": 13.5,
        "tick_large_pt": 13.0,
        "tick_medium_pt": 12.5,
        "tick_pt": 12.0,
        "tick_soft_pt": 11.5,
        "tick_small_pt": 11.0,
        "body_large_pt": 13.0,
        "body_strong_pt": 12.5,
        "body_medium_pt": 12.0,
        "body_pt": 11.5,
        "body_soft_pt": 11.0,
        "annotation_medium_pt": 12.0,
        "annotation_pt": 11.5,
        "annotation_soft_pt": 11.0,
        "annotation_small_pt": 10.0,
        "annotation_tiny_pt": 9.5,
        "legend_pt": 11.0,
        "legend_small_pt": 10.5,
        "footer_pt": 9.5,
    }
)

# 並排圖表（雙欄版面，每張約 6.075 吋寬）的放大字級。倍率讓最內層的
# 小字在投影片上仍有約 8.66pt 的實際大小，主要內文約 10–12pt，而不是
# 原尺寸縮到 60% 後難以閱讀。
PAIR_CHART_SCALE = 1.5
PAIR_CHART_TYPE: Mapping[str, float] = MappingProxyType(
    {key: round(value * PAIR_CHART_SCALE, 2) for key, value in CHART_TYPE.items()}
)

# 窄欄直幅面板（provenance，槽位寬 3.083 吋，但四行圖說佔高後實際顯示
# 寬約 2.82 吋、縮放約 44%），以 6.4×11.2 吋畫布輸出；倍率 2.0 讓面板
# 內文在投影片上仍約 10pt 以上、最小註解與頁尾約 8.4pt。只用於非資料
# 圖表的窄欄面板。
PANEL_CHART_SCALE = 2.0
PANEL_CHART_TYPE: Mapping[str, float] = MappingProxyType(
    {key: round(value * PANEL_CHART_SCALE, 2) for key, value in CHART_TYPE.items()}
)

# 簡報字級：投影可讀性優先，正文至少 18pt（參考文獻例外 11pt）。
DECK_TYPE: Mapping[str, int] = MappingProxyType(
    {
        "title_pt": 30,
        "title_min_pt": 28,
        "takeaway_pt": 18,
        "body_pt": 18,
        "body_min_pt": 18,
        "pair_body_pt": 18,
        "caption_pt": 12,
        "footer_pt": 12,
        "footnote_min_pt": 12,
        "backup_tag_pt": 16,
        "cover_kicker_pt": 18,
        "cover_title_pt": 40,
        "cover_subtitle_pt": 22,
        "cover_takeaway_pt": 18,
        "cover_presenter_pt": 16,
        "toc_entry_pt": 24,
        "toc_page_pt": 14,
        "toc_note_pt": 14,
        "closing_kicker_pt": 24,
        "closing_title_pt": 48,
        "closing_question_pt": 28,
        "closing_takeaway_pt": 22,
        "closing_extra_pt": 18,
        "closing_contact_pt": 16,
        "bullet_space_after_pt": 5,
        "pair_bullet_space_after_pt": 3,
        "references_pt": 11,
    }
)

# 版面間距與畫布規格：圖表槽位與簡報頁面文字框座標集中於此。
SPACING: Mapping[str, float] = MappingProxyType(
    {
        "figure_width_in": 10.0,
        "figure_height_in": 5.625,
        "provenance_panel_width_in": 6.4,
        "provenance_panel_height_in": 11.2,
        "dpi": 200,
        "slide_width_in": 13.333,
        "slide_height_in": 7.5,
        "text_frame_margin_vertical_in": 0.01,
        "caption_gap_in": 0.03,
        "min_visual_image_height_in": 0.8,
        "standard_x_in": 0.65,
        "standard_top_in": 1.42,
        "standard_bottom_in": 7.06,
        "standard_title_y_in": 0.14,
        "standard_title_width_in": 11.8,
        "standard_title_height_in": 0.62,
        "standard_backup_x_in": 11.45,
        "standard_backup_y_in": 0.22,
        "standard_backup_width_in": 1.23,
        "standard_backup_height_in": 0.36,
        "standard_takeaway_x_in": 0.65,
        "standard_takeaway_y_in": 0.80,
        "standard_takeaway_width_in": 11.7,
        "standard_takeaway_height_in": 0.52,
        "standard_body_visual_gap_in": 0.15,
        "bullet_indent_in": 0.22,
        "pair_body_top_in": 1.38,
        "pair_body_height_in": 1.80,
        "pair_visual_left_in": 0.55,
        "pair_visual_top_in": 3.18,
        "pair_visual_bottom_in": 7.09,
        "pair_visual_width_in": 12.23,
        "pair_body_width_in": 12.03,
        "pair_gap_in": 0.08,
        "cover_text_x_in": 0.65,
        "cover_text_width_in": 6.35,
        "cover_kicker_y_in": 0.72,
        "cover_kicker_height_in": 0.45,
        "cover_title_y_in": 1.25,
        "cover_title_height_in": 1.65,
        "cover_subtitle_y_in": 3.0,
        "cover_subtitle_height_in": 0.95,
        "cover_takeaway_y_in": 4.1,
        "cover_takeaway_height_in": 1.55,
        "cover_presenter_y_in": 6.15,
        "cover_presenter_height_in": 0.35,
        "cover_visual_left_in": 7.35,
        "cover_visual_top_in": 1.20,
        "cover_visual_width_in": 5.65,
        "cover_visual_height_in": 4.75,
        "toc_title_x_in": 0.65,
        "toc_title_y_in": 0.22,
        "toc_title_width_in": 11.8,
        "toc_title_height_in": 0.65,
        "toc_takeaway_x_in": 0.65,
        "toc_takeaway_y_in": 0.98,
        "toc_takeaway_width_in": 11.5,
        "toc_takeaway_height_in": 1.3,
        "toc_left_x_in": 0.65,
        "toc_right_x_in": 6.85,
        "toc_column_width_in": 5.83,
        "toc_first_block_y_in": 1.95,
        "toc_block_pitch_in": 1.18,
        "toc_entry_height_in": 0.50,
        "toc_page_offset_y_in": 0.52,
        "toc_page_height_in": 0.35,
        "toc_rule_offset_y_in": 0.95,
        "toc_rule_height_in": 0.016,
        "toc_note_y_in": 5.56,
        "toc_note_height_in": 0.35,
        "closing_x_in": 1.2,
        "closing_width_in": 10.9,
        "closing_kicker_y_in": 1.2,
        "closing_kicker_height_in": 0.55,
        "closing_title_y_in": 1.9,
        "closing_title_height_in": 1.4,
        "closing_question_y_in": 3.5,
        "closing_question_height_in": 0.8,
        "closing_takeaway_y_in": 4.5,
        "closing_takeaway_height_in": 0.9,
        "closing_extra_y_in": 5.45,
        "closing_extra_height_in": 0.45,
        "closing_contact_y_in": 5.95,
        "closing_contact_height_in": 0.4,
        "references_title_x_in": 0.65,
        "references_title_y_in": 0.16,
        "references_title_width_in": 11.8,
        "references_title_height_in": 0.62,
        "references_takeaway_x_in": 0.72,
        "references_takeaway_y_in": 0.82,
        "references_takeaway_width_in": 11.8,
        "references_takeaway_height_in": 0.4,
        "references_body_left_x_in": 0.65,
        "references_body_right_x_in": 5.13,
        "references_body_y_in": 1.26,
        "references_body_width_in": 4.4,
        "references_body_height_in": 5.8,
        "references_column_width_in": 4.34,
        "references_visual_left_in": 9.6,
        "references_visual_top_in": 1.26,
        "references_visual_width_in": 3.083,
        "references_visual_height_in": 5.8,
        "footer_x_in": 0.65,
        "footer_y_in": 7.12,
        "footer_width_in": 10.6,
        "footer_height_in": 0.25,
        "page_number_x_in": 11.5,
        "page_number_y_in": 7.12,
        "page_number_width_in": 1.15,
        "page_number_height_in": 0.25,
        "caption_height_in": 0.42,
        "slide_content_padding_in": 0.03,
    }
)

# 標準頁內文欄可選寬度（由窄到寬，配合內文高度挑選）。
STANDARD_BODY_WIDTHS: tuple[float, ...] = (3.35, 3.45, 3.6, 3.8, 4.0)


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    """把 ``#RRGGBB`` 轉成整數 RGB 三元組。"""

    text = value.strip().lstrip("#")
    if len(text) != 6:
        raise ValueError(f"expected #RRGGBB color, got {value!r}")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def hex_to_rgb_floats(value: str) -> tuple[float, float, float]:
    """把 ``#RRGGBB`` 轉成 0–1 的 RGB 三元組，供 matplotlib 使用。"""

    red, green, blue = hex_to_rgb(value)
    return red / 255.0, green / 255.0, blue / 255.0


def palette_color(token: str) -> str:
    """依 token 取得基礎色票色碼。"""

    try:
        return PALETTE[token]
    except KeyError as exc:
        raise KeyError(f"unknown palette token: {token}") from exc


def model_color(model: str) -> str:
    """統一回傳模型色；忽略大小寫差異（例如 Alphapose → AlphaPose）。"""

    normalized = _normalize_model_name(model)
    if normalized in MODEL_COLORS:
        return MODEL_COLORS[normalized]
    return PALETTE["primary_mid"]


def model_marker(model: str) -> str:
    normalized = _normalize_model_name(model)
    return MODEL_MARKERS.get(normalized, "o")


def _normalize_model_name(model: str) -> str:
    cleaned = model.strip().replace("_", "")
    lowered = cleaned.lower()
    for known in MODEL_COLORS:
        if known.lower() == lowered:
            return known
    return cleaned


def chart_rc() -> dict[str, Any]:
    """回傳 matplotlib 的共用 rc 設定。"""

    return {
        "font.family": "sans-serif",
        "font.sans-serif": list(FALLBACK_FONTS),
        "axes.unicode_minus": False,
        "font.size": CHART_TYPE["tick_pt"],
        "axes.titlesize": CHART_TYPE["panel_title_pt"],
        "axes.titleweight": "bold",
        "axes.labelsize": CHART_TYPE["axis_label_pt"],
        "axes.labelcolor": PALETTE["ink"],
        "axes.edgecolor": PALETTE["line"],
        "axes.linewidth": 0.8,
        "axes.facecolor": PALETTE["surface"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": PALETTE["line_soft"],
        "grid.linewidth": 0.7,
        "xtick.labelsize": CHART_TYPE["tick_pt"],
        "ytick.labelsize": CHART_TYPE["tick_pt"],
        "xtick.color": PALETTE["ink_muted"],
        "ytick.color": PALETTE["ink_muted"],
        "text.color": PALETTE["ink"],
        "figure.facecolor": PALETTE["canvas"],
        "savefig.facecolor": PALETTE["canvas"],
        "legend.frameon": False,
        "legend.fontsize": CHART_TYPE["legend_pt"],
    }


def register_colormaps() -> None:
    """註冊單色系順序色階，避免 matplotlib 預設的紫色／多色漸層。"""

    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    if "gait_blue" not in colormaps:
        cmap = LinearSegmentedColormap.from_list(
            "gait_blue", [hex_to_rgb_floats(color) for color in SEQUENTIAL_COLORS]
        )
        colormaps.register(cmap, name="gait_blue")


def _require_hex(value: str) -> str:
    if not isinstance(value, str) or len(value) != 7 or value[0] != "#":
        raise ValueError(f"color must be #RRGGBB: {value!r}")
    int(value[1:], 16)
    return value.upper()


def validate_theme() -> None:
    """檢查主題色票格式、禁用色不存在與語意色彩彼此分離。"""

    all_colors = list(PALETTE.values())
    for mapping in (
        MODEL_COLORS,
        SIDE_COLORS,
        QUALITY_COLORS,
        OUTCOME_COLORS,
        CAMERA_COLORS,
        READINESS_COLORS,
    ):
        all_colors.extend(mapping.values())
    all_colors.extend(SEQUENTIAL_COLORS)
    normalized = {_require_hex(color) for color in all_colors}
    banned = {_require_hex(color) for color in BANNED_HEX_COLORS}
    overlap = normalized & banned
    if overlap:
        raise ValueError(f"theme uses banned colors: {sorted(overlap)}")

    model = {_require_hex(c) for c in MODEL_COLORS.values()}
    side = {_require_hex(c) for c in SIDE_COLORS.values()}
    quality = {_require_hex(c) for c in QUALITY_COLORS.values()}
    outcome = {_require_hex(c) for c in OUTCOME_COLORS.values()}
    camera = {_require_hex(c) for c in CAMERA_COLORS.values()}
    readiness = {_require_hex(c) for c in READINESS_COLORS.values()}
    if model & side or model & quality or side & quality:
        raise ValueError("model, side, and quality color semantics must be disjoint")
    if len(model) != len(MODEL_COLORS) or len(side) != len(SIDE_COLORS):
        raise ValueError("semantic color maps must use distinct colors per meaning")
    if outcome & model or outcome & quality or outcome & side:
        raise ValueError("outcome colors must not reuse model, quality, or side colors")
    if camera & model or camera & side or camera & quality or camera & outcome:
        raise ValueError("camera colors must not reuse model, side, quality, or outcome colors")
    if readiness & (model | side | quality | outcome | camera):
        raise ValueError("readiness colors must not reuse other semantic colors")


validate_theme()
