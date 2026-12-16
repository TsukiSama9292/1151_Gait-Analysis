"""集中式視覺主題與圖表語彙的測試。"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from matplotlib import colormaps
from matplotlib.colors import to_rgb

from gait_analysis.visual_theme import (
    BANNED_HEX_COLORS,
    BANNED_MOTIFS,
    CAMERA_COLORS,
    CHART_TYPE,
    DECK_TYPE,
    FALLBACK_FONTS,
    FIGURE_SOURCES,
    MODEL_COLORS,
    MODEL_MARKERS,
    OUTCOME_COLORS,
    PAIR_CHART_SCALE,
    PAIR_CHART_TYPE,
    PALETTE,
    PANEL_CHART_SCALE,
    PANEL_CHART_TYPE,
    QUALITY_COLORS,
    READINESS_COLORS,
    SEQUENTIAL_COLORS,
    SIDE_COLORS,
    SPACING,
    chart_rc,
    figure_source,
    hex_to_rgb,
    model_color,
    model_marker,
    palette_color,
    register_colormaps,
    validate_theme,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = REPO_ROOT / "results" / "visual_assets.json"
SEMANTIC_MAPS = {
    "model": MODEL_COLORS,
    "side": SIDE_COLORS,
    "quality": QUALITY_COLORS,
    "outcome": OUTCOME_COLORS,
    "camera": CAMERA_COLORS,
    "readiness": READINESS_COLORS,
}


def _relative_luminance(color: str) -> float:
    channels = []
    for value in hex_to_rgb(color):
        channel = value / 255.0
        channels.append(
            channel / 12.92 if channel <= 0.03928 else ((channel + 0.055) / 1.055) ** 2.4
        )
    red, green, blue = channels
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def _contrast_ratio(foreground: str, background: str) -> float:
    first = _relative_luminance(foreground)
    second = _relative_luminance(background)
    lighter, darker = max(first, second), min(first, second)
    return (lighter + 0.05) / (darker + 0.05)


def _normalized(colors: object) -> set[str]:
    return {str(color).upper() for color in colors}  # type: ignore[union-attr]


def test_palette_is_bright_neutral_with_one_cool_primary_and_warm_accent() -> None:
    assert _relative_luminance(PALETTE["canvas"]) > 0.9
    assert _relative_luminance(PALETTE["surface"]) == pytest.approx(1.0)
    assert _relative_luminance(PALETTE["ink"]) < 0.02
    primary = hex_to_rgb(PALETTE["primary"])
    accent = hex_to_rgb(PALETTE["accent"])
    assert primary[2] > primary[1] > primary[0]
    assert accent[0] > accent[2]
    assert len(set(PALETTE.values())) == len(PALETTE)


def test_theme_uses_no_banned_colors_or_motifs() -> None:
    used = list(PALETTE.values()) + list(SEQUENTIAL_COLORS)
    for mapping in SEMANTIC_MAPS.values():
        used.extend(mapping.values())
    assert not (_normalized(used) & _normalized(BANNED_HEX_COLORS))
    assert "墨綠色框" in BANNED_MOTIFS
    assert "米白色底" in BANNED_MOTIFS
    assert "深橘黃輔助色" in BANNED_MOTIFS
    assert "紫色漸層" in BANNED_MOTIFS
    assert "奶油色加陶土色" in BANNED_MOTIFS
    assert "裝飾性光暈" in BANNED_MOTIFS
    assert "卡片牆" in BANNED_MOTIFS
    assert "無意義編號" in BANNED_MOTIFS
    assert "emoji 圖示" in BANNED_MOTIFS
    validate_theme()


def test_semantic_maps_are_disjoint_and_shape_coded() -> None:
    validate_theme()
    maps = {
        name: {value.upper() for value in mapping.values()}
        for name, mapping in SEMANTIC_MAPS.items()
    }
    names = list(maps)
    for index, first in enumerate(names):
        assert len(maps[first]) == len(SEMANTIC_MAPS[first])
        for second in names[index + 1 :]:
            assert not (maps[first] & maps[second]), (first, second)
    assert set(MODEL_COLORS) == {"AlphaPose", "Detectron", "OpenPose"}
    assert len(set(MODEL_MARKERS.values())) == len(MODEL_MARKERS)
    assert set(SIDE_COLORS) == {"left", "right"}
    assert set(QUALITY_COLORS) == {"pass", "caution", "stop"}
    assert set(OUTCOME_COLORS) == {"hit", "miss"}
    assert set(CAMERA_COLORS) == {"same", "cross"}
    assert set(READINESS_COLORS) == {"ready", "blocked", "pending"}
    primary_ramp = [hex_to_rgb(color) for color in SEQUENTIAL_COLORS]
    assert len(set(SEQUENTIAL_COLORS)) == len(SEQUENTIAL_COLORS)
    assert all(blue >= red for red, _green, blue in primary_ramp)


def test_model_lookups_are_normalized_and_have_safe_fallbacks() -> None:
    assert model_color("Alphapose") == MODEL_COLORS["AlphaPose"]
    assert model_color(" detectron ") == MODEL_COLORS["Detectron"]
    assert model_color("OPENPOSE") == MODEL_COLORS["OpenPose"]
    assert model_color("OtherPose") == PALETTE["primary_mid"]
    assert model_marker("Alphapose") == MODEL_MARKERS["AlphaPose"]
    assert model_marker("detectron") == MODEL_MARKERS["Detectron"]
    assert model_marker("OpenPose") == MODEL_MARKERS["OpenPose"]
    assert model_marker("OtherPose") == "o"
    assert palette_color("canvas") == PALETTE["canvas"]
    with pytest.raises(KeyError, match="unknown palette token"):
        palette_color("missing")


def test_typography_meets_projection_and_accessibility_floors() -> None:
    assert DECK_TYPE["title_pt"] >= 28
    assert DECK_TYPE["title_min_pt"] >= 28
    assert DECK_TYPE["body_pt"] >= 18
    assert DECK_TYPE["body_min_pt"] >= 18
    assert DECK_TYPE["pair_body_pt"] >= 18
    assert DECK_TYPE["takeaway_pt"] >= 18
    assert DECK_TYPE["caption_pt"] >= 12
    assert DECK_TYPE["footer_pt"] >= 12
    assert DECK_TYPE["references_pt"] >= 11
    assert CHART_TYPE["figure_title_pt"] >= 18
    assert CHART_TYPE["panel_title_pt"] >= 15
    assert CHART_TYPE["axis_label_pt"] >= 13
    assert CHART_TYPE["tick_pt"] >= 12
    assert CHART_TYPE["annotation_pt"] >= 11
    assert CHART_TYPE["legend_pt"] >= 11
    assert CHART_TYPE["footer_pt"] >= 9
    assert PAIR_CHART_SCALE == 1.5
    assert PANEL_CHART_SCALE == 2.0
    assert {
        key: round(value * PAIR_CHART_SCALE, 2) for key, value in CHART_TYPE.items()
    } == PAIR_CHART_TYPE
    assert {
        key: round(value * PANEL_CHART_SCALE, 2) for key, value in CHART_TYPE.items()
    } == PANEL_CHART_TYPE
    # A single visual displays at ~8.533in wide in the 13.33in slide body.
    single_scale_on_slide = 8.533 / SPACING["figure_width_in"]
    assert CHART_TYPE["tick_pt"] * single_scale_on_slide >= 10.0
    assert CHART_TYPE["annotation_pt"] * single_scale_on_slide >= 9.5
    assert CHART_TYPE["annotation_small_pt"] * single_scale_on_slide >= 8.5
    assert CHART_TYPE["annotation_tiny_pt"] * single_scale_on_slide >= 8.0
    assert CHART_TYPE["footer_pt"] * single_scale_on_slide >= 8.0
    # Two 16:9 visuals share the paired area defined by the spacing tokens.
    pair_scale_on_slide = (
        (SPACING["pair_visual_width_in"] - SPACING["pair_gap_in"]) / 2
    ) / SPACING["figure_width_in"]
    for key in (
        "tick_pt",
        "body_pt",
        "annotation_pt",
        "annotation_medium_pt",
        "legend_pt",
    ):
        assert PAIR_CHART_TYPE[key] * pair_scale_on_slide >= 10.0, key
    for key in ("annotation_tiny_pt", "footer_pt"):
        assert PAIR_CHART_TYPE[key] * pair_scale_on_slide >= 8.5, key
    # The cover visual uses the enlarged type in its narrower slot.
    cover_scale_on_slide = SPACING["cover_visual_width_in"] / SPACING["figure_width_in"]
    for key in (
        "tick_pt",
        "body_pt",
        "annotation_pt",
        "annotation_medium_pt",
        "annotation_soft_pt",
        "legend_pt",
    ):
        assert PAIR_CHART_TYPE[key] * cover_scale_on_slide >= 9.0, key
    assert PAIR_CHART_TYPE["annotation_small_pt"] * cover_scale_on_slide >= 8.4
    for key in ("annotation_tiny_pt", "footer_pt"):
        assert PAIR_CHART_TYPE[key] * cover_scale_on_slide >= 8.0, key
    # The portrait provenance panel shares the references slot with a 4-line
    # caption, so its actual draw width is the width left by the remaining
    # height (~2.823in, ~44%), not the full slot width.
    panel_caption_height = max(
        SPACING["caption_height_in"],
        4 * DECK_TYPE["caption_pt"] * 1.2 / 72 + 0.06,
    )
    panel_image_height = SPACING["references_visual_height_in"] - panel_caption_height
    panel_display_width = min(
        SPACING["references_visual_width_in"],
        panel_image_height
        * SPACING["provenance_panel_width_in"]
        / SPACING["provenance_panel_height_in"],
    )
    assert panel_display_width == pytest.approx(2.823, abs=0.002)
    panel_scale_on_slide = panel_display_width / SPACING["provenance_panel_width_in"]
    for key in (
        "figure_title_pt",
        "panel_title_pt",
        "body_pt",
        "annotation_pt",
        "annotation_medium_pt",
    ):
        assert PANEL_CHART_TYPE[key] * panel_scale_on_slide >= 10.0, key
    for key in ("annotation_tiny_pt", "footer_pt"):
        assert PANEL_CHART_TYPE[key] * panel_scale_on_slide >= 8.3, key
    assert FALLBACK_FONTS[0] == "Noto Sans CJK TC"
    for foreground in ("ink", "ink_muted", "primary", "accent"):
        for background in ("canvas", "surface", "surface_alt"):
            ratio = _contrast_ratio(PALETTE[foreground], PALETTE[background])
            assert ratio >= 4.5, (foreground, background, ratio)
    assert SPACING["slide_width_in"] == pytest.approx(13.333)
    assert SPACING["slide_height_in"] == 7.5
    assert SPACING["dpi"] == 200
    assert SPACING["pair_visual_left_in"] == pytest.approx(0.55)
    assert SPACING["pair_visual_width_in"] == pytest.approx(12.23)
    assert SPACING["pair_visual_bottom_in"] > SPACING["pair_visual_top_in"]
    assert SPACING["pair_visual_top_in"] >= SPACING["pair_body_top_in"]


def test_every_spacing_token_is_used_by_renderers() -> None:
    source = "\n".join(
        (REPO_ROOT / "src" / "gait_analysis" / name).read_text(encoding="utf-8")
        for name in ("deck.py", "visuals.py")
    )
    unused = [key for key in SPACING if f'"{key}"' not in source]
    assert unused == []
    assert (
        SPACING["cover_visual_left_in"] + SPACING["cover_visual_width_in"]
        < SPACING["slide_width_in"]
    )
    assert (
        SPACING["references_visual_left_in"] + SPACING["references_visual_width_in"]
        < (SPACING["slide_width_in"])
    )


def test_chart_rc_and_colormap_use_theme_tokens() -> None:
    rc = chart_rc()
    assert rc["font.sans-serif"] == list(FALLBACK_FONTS)
    assert rc["font.size"] == CHART_TYPE["tick_pt"]
    assert rc["axes.labelsize"] == CHART_TYPE["axis_label_pt"]
    assert rc["axes.titlesize"] == CHART_TYPE["panel_title_pt"]
    assert rc["legend.fontsize"] == CHART_TYPE["legend_pt"]
    assert rc["figure.facecolor"] == PALETTE["canvas"]
    assert rc["axes.facecolor"] == PALETTE["surface"]
    assert rc["axes.edgecolor"] == PALETTE["line"]
    assert rc["grid.color"] == PALETTE["line_soft"]
    assert rc["axes.spines.top"] is False
    assert rc["axes.spines.right"] is False
    assert rc["legend.frameon"] is False

    register_colormaps()
    cmap = colormaps["gait_blue"]
    assert cmap(0.0)[:3] == pytest.approx(to_rgb(SEQUENTIAL_COLORS[0]))
    assert cmap(1.0)[:3] == pytest.approx(to_rgb(SEQUENTIAL_COLORS[-1]))
    assert "gait_blue" in colormaps


def test_figure_sources_cover_the_committed_registry() -> None:
    payload = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    assets = payload["assets"]
    basenames = {Path(asset["path"]).name for asset in assets}
    assert len(assets) == 25
    assert len(basenames) == 25
    assert set(FIGURE_SOURCES) == basenames
    assert len(set(FIGURE_SOURCES.values())) == 25
    assert all(source.strip() for source in FIGURE_SOURCES.values())
    sample = next(iter(FIGURE_SOURCES))
    assert figure_source(f"results/visuals/{sample}") == FIGURE_SOURCES[sample]
    assert figure_source("unknown.png") == "彙總報告"


def test_visual_builders_delegate_palette_and_type_to_the_theme_module() -> None:
    emoji = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF]")
    chart_type_arithmetic = re.compile(
        r"(?:CHART_TYPE|PAIR_CHART_TYPE|PANEL_CHART_TYPE)\[[^\]]+\]\s*[+\-*/]\s*\d"
    )
    deck_type_offset = re.compile(r"DECK_TYPE\[[^\]]+\]\s*[+\-]\s*\d")
    for name in ("visuals.py", "deck.py"):
        source = (REPO_ROOT / "src" / "gait_analysis" / name).read_text(encoding="utf-8")
        assert not re.search(r"#[0-9A-Fa-f]{3,8}\b", source), name
        assert not re.search(r"\brgba?\(", source), name
        assert not re.search(r"fontsize\s*=\s*\d", source), name
        assert not re.search(r"font_pt\s*=\s*\d", source), name
        assert chart_type_arithmetic.search(source) is None, name
        assert deck_type_offset.search(source) is None, name
        assert emoji.search(source) is None, name
        assert "visual_theme" in source
