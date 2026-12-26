"""研究論文與簡報共用的圖：量測流程、修復的步頻損失變化、公開影片的修復對照。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from .conditions import CLASSICAL, DEGRADED_CONDITIONS, network_restoration
from .errors import StageError
from .visual_theme import FALLBACK_FONTS, PALETTE

RESTORATION_LABELS = {
    CLASSICAL: "傳統方法",
    network_restoration(1.0, 0): "自有網路",
    network_restoration(0.0, 0): "拿掉動作目標",
}
CONDITION_LABELS = {
    "noise-moderate": "雜訊・中",
    "noise-severe": "雜訊・重",
    "dark-moderate": "變暗・中",
    "dark-severe": "變暗・重",
    "blur-moderate": "模糊・中",
    "blur-severe": "模糊・重",
}
FIGURES_MANIFEST = "figures.manifest.json"
EXAMPLE_COLUMNS = ("清晰影片", "變差後", "傳統方法", "自有網路")
# 顏色之外再用標記形狀區分，黑白列印也看得出來。
_STYLES = {
    name: {"color": color, "marker": marker}
    for name, color, marker in zip(
        RESTORATION_LABELS, ("#2A9D8F", PALETTE["primary"], PALETTE["accent"]), "sod", strict=True
    )
}
_STYLE = {
    "font.family": list(FALLBACK_FONTS),
    "font.size": 8,
    "axes.unicode_minus": False,
    "axes.edgecolor": PALETTE["line"],
    "text.color": PALETTE["ink"],
    "axes.labelcolor": PALETTE["ink"],
    "xtick.color": PALETTE["ink"],
    "ytick.color": PALETTE["ink"],
}
_WIDTH_IN = 3.4
_DPI = 400


def draw_measurement_flow(out: Path) -> None:
    """由影片到步頻誤差的流程；左右兩條路線分別是骨架與光流。"""

    with plt.rc_context(_STYLE):
        figure, axes = plt.subplots(figsize=(_WIDTH_IN, 2.35))
        axes.set(xlim=(0, 100), ylim=(5, 74))
        axes.axis("off")
        _box(axes, 50, 68, 88, "走路影片（原始或變差：雜訊、變暗、模糊）")
        _box(axes, 50, 52, 94, "修復：不修復／傳統方法／自有網路／拿掉動作目標")
        _box(axes, 25, 33, 44, "四個姿態模型\n→ 腳踝位置 → 步頻")
        _box(axes, 75, 33, 44, "RAFT 光流（不用關節點）\n→ 腿部移動 → 步頻")
        _box(axes, 25, 12, 44, "和感測器的步頻比較\n→ 步頻損失", strong=True)
        _box(axes, 75, 12, 44, "兩個步頻差太多\n→ 提醒可能量錯", strong=True)
        for start, end in (
            ((50, 64), (50, 56)),
            ((25, 48), (25, 39)),
            ((75, 48), (75, 39)),
            ((25, 27), (25, 18)),
            ((75, 27), (75, 18)),
            ((47, 30), (58, 18)),
        ):
            axes.annotate(
                "", end, start, arrowprops={"arrowstyle": "->", "color": PALETTE["ink_muted"]}
            )
        _save(figure, out)


def draw_loss_changes(comparison: Mapping[str, Any], out: Path) -> None:
    """步頻損失的配對差距與 95% 信賴區間；負值表示變好。

    最上面兩列是 S3 的判定依據，其餘是三種修復各自和不修復比較。
    """

    pairs, rows = s3_differences(comparison), loss_changes(comparison)
    labels = [*pairs, *(label for label, _ in rows)]
    with plt.rc_context(_STYLE):
        figure, axes = plt.subplots(figsize=(_WIDTH_IN, 4.1))
        for row, change in enumerate(pairs.values()):
            _interval(axes, change, row, color=PALETTE["ink"], marker="^")
        for row, (_, own) in enumerate(rows, start=len(pairs)):
            for index, (name, change) in enumerate(own.items()):
                _interval(axes, change, row + (index - 1) * 0.24, **_STYLES[name])
        axes.axvline(0, color=PALETTE["ink_muted"], lw=0.8)
        for divider in (len(pairs) - 0.5, len(pairs) + 0.5):
            axes.axhline(divider, color=PALETTE["line"], lw=0.8)
        axes.set_yticks(range(len(labels)), labels)
        axes.invert_yaxis()
        axes.grid(axis="x", color=PALETTE["line_soft"], lw=0.6)
        axes.set_axisbelow(True)
        axes.tick_params(length=0)
        axes.spines[["top", "right", "left"]].set_visible(False)
        axes.set_xlabel("步頻損失的差距（步/分）　← 變好｜變差 →")
        handles = [
            plt.Line2D([], [], label=label, lw=1.3, ms=4.5, **_STYLES[name])
            for name, label in RESTORATION_LABELS.items()
        ]
        figure.legend(handles=handles, loc="upper center", ncols=3, frameon=False, fontsize=7.5)
        figure.subplots_adjust(top=0.93)
        _save(figure, out)


def loss_changes(comparison: Mapping[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """（條件, {修復: 損失變化}）：六種平均在前，接著是各種劣化；都是修復後減不修復。"""

    try:
        rows = [
            (
                "六種平均",
                {
                    name: comparison["restorations"][name]["loss_change_from_unrestored"]
                    for name in RESTORATION_LABELS
                },
            )
        ]
        for condition in DEGRADED_CONDITIONS:
            kind = condition.split("-")[0]
            own = {
                name: comparison["results"][
                    f"{condition}/{name}/{kind}" if name == CLASSICAL else f"{condition}/{name}"
                ]["loss_change_over_pose_models"]
                for name in RESTORATION_LABELS
            }
            rows.append((CONDITION_LABELS[condition], own))
    except KeyError as exc:
        raise StageError("paper", f"沒有 {exc} 的結果") from exc
    return rows


def s3_differences(comparison: Mapping[str, Any]) -> dict[str, Any]:
    """S3 的兩個配對差距：自有網路減傳統方法、減拿掉動作目標的同一網路。"""

    verdict = comparison.get("s3")
    if verdict is None:
        raise StageError("paper", "S3 還沒有判定")
    return {
        f"自有網路\n−{RESTORATION_LABELS[pair.split('_minus_')[1]]}": change
        for pair, change in verdict["differences"].items()
    }


def _interval(axes: Any, change: Mapping[str, float], y: float, *, color: str, marker: str) -> None:
    axes.plot([change["low"], change["high"]], [y, y], color=color, lw=1.3)
    axes.plot(change["mean"], y, ms=4.5, ls="", color=color, marker=marker)


def draw_example_grid(rows: Sequence[tuple[str, Sequence[np.ndarray]]], out: Path) -> None:
    """每列一種劣化，欄位依 ``EXAMPLE_COLUMNS``；影格為 BGR。"""

    height, width = rows[0][1][0].shape[:2]
    cell = _WIDTH_IN / len(EXAMPLE_COLUMNS)
    with plt.rc_context(_STYLE):
        figure, grid = plt.subplots(
            len(rows),
            len(EXAMPLE_COLUMNS),
            figsize=(_WIDTH_IN, cell * height / width * len(rows) + 0.2),
            squeeze=False,
            gridspec_kw={"wspace": 0.03, "hspace": 0.05},
        )
        for row, (label, frames) in enumerate(rows):
            for axes, frame in zip(grid[row], frames, strict=True):
                axes.imshow(frame[..., ::-1])
                axes.set(xticks=[], yticks=[])
                axes.spines[:].set_visible(False)
            grid[row][0].set_ylabel(label, fontsize=7)
        for axes, column in zip(grid[0], EXAMPLE_COLUMNS, strict=True):
            axes.set_title(column, fontsize=7.5, pad=3)
        _save(figure, out)


def crop_lower_middle(frame: np.ndarray, *, width: int, height: int) -> np.ndarray:
    """畫面下緣中央的範圍，也就是行人腿部的位置，不會拍到臉。"""

    left = (frame.shape[1] - width) // 2
    return frame[-height:, left : left + width]


def _box(axes: Any, x: float, y: float, width: float, text: str, *, strong: bool = False) -> None:
    height = 11 if "\n" in text else 8
    axes.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0,rounding_size=1.5",
            facecolor=PALETTE["primary_soft"] if strong else PALETTE["surface"],
            edgecolor=PALETTE["primary"],
            lw=0.8,
        )
    )
    axes.text(x, y, text, ha="center", va="center", fontsize=6.6, linespacing=1.35)


def _save(figure: Any, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    # 不寫入建立時間與套件版本，相同資料重畫時檔案完全相同。
    figure.savefig(out, dpi=_DPI, bbox_inches="tight", pad_inches=0.02, metadata={"Software": None})
    plt.close(figure)
