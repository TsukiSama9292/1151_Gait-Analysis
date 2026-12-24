"""用光流修正左右腳標反（工單 19）。

骨架在相鄰兩格之間，同一隻腳踝應該出現在「上一格的位置加上那裡的光流移動量」附近。如果左右
互換之後明顯更近，就判定標記在這兩格之間換了邊。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .config_checks import require_positive
from .errors import StageError
from .flow_methods import FlowMethod
from .video import DecodedVideo
from .walker import Walker

REASON_FRAMES_DIFFER = "pose_and_video_frames_differ"
_ANKLES = ("LAnkle", "RAnkle")


@dataclass(frozen=True)
class LabelRepairConfig:
    """長度以身高的倍數表示，所以和解析度無關。

    ``patch_heights`` 是讀取光流的範圍半徑；``max_gap_s`` 內的缺值用光流接續，更久就不比較。
    """

    patch_heights: float = 0.02
    window_margin_heights: float = 0.25
    max_gap_s: float = 0.25

    def __post_init__(self) -> None:
        require_positive(self, "patch_heights", "window_margin_heights", "max_gap_s")


@dataclass(frozen=True, eq=False)
class AnkleLinks:
    """相鄰兩個完整影格之間，兩種解釋的距離（身高的倍數）；``frames`` 是完整影格的編號。

    ``kept[i]``、``crossed[i]`` 屬於第 i 與第 i+1 個完整影格；隔太久時兩者都是 0，等於沒有證據。
    """

    n_frames: int
    frames: np.ndarray
    kept: np.ndarray
    crossed: np.ndarray


def link_ankles(
    walker: Walker,
    video: DecodedVideo,
    frame_height_px: int,
    method: FlowMethod | None,
    config: LabelRepairConfig,
) -> AnkleLinks:
    """``method`` 為 None 時假設腳踝不動，當作沒有光流的對照。"""

    real_s = walker.time_s - walker.time_s[0]
    if len(real_s) != video.n_frames or np.abs(real_s - video.time_s).max() > 1e-3:
        raise StageError("flow", REASON_FRAMES_DIFFER)
    scale = video.frames.shape[1] / frame_height_px
    columns = [walker.keypoint_names.index(name) for name in _ANKLES]
    ankles = walker.keypoints_px[:, columns] * scale
    rows = walker.keypoints_px[..., 1] * scale
    frames = np.flatnonzero(np.isfinite(ankles).all(axis=(1, 2)))
    if frames.size == 0:
        raise StageError("flow", "no_complete_ankles")
    height = float(np.median(np.ptp(rows[frames], axis=1)))
    kept, crossed = np.zeros(frames.size - 1), np.zeros(frames.size - 1)
    for number, (now, following) in enumerate(zip(frames, frames[1:], strict=False)):
        if video.time_s[following] - video.time_s[now] > config.max_gap_s:
            continue
        expected = ankles[now].copy()
        if method is not None:
            for index in range(now, following):
                expected = expected + _flow_at(video, index, expected, height, method, config)
        kept[number] = np.linalg.norm(ankles[following] - expected, axis=1).sum() / height
        crossed[number] = np.linalg.norm(ankles[following][::-1] - expected, axis=1).sum() / height
    return AnkleLinks(walker.time_s.size, frames, kept, crossed)


def _flow_at(
    video: DecodedVideo,
    index: int,
    points: np.ndarray,
    height: float,
    method: FlowMethod,
    config: LabelRepairConfig,
) -> np.ndarray:
    """兩個點附近光流的中位數；只在兩腳踝周圍計算。"""

    margin = max(24, round(config.window_margin_heights * height))
    limits = np.array(video.frames.shape[2:0:-1])
    # 預測位置可能超出畫面；移回邊緣，範圍才不會小到讓光流套件崩潰。
    points = np.clip(points, 0, limits - 1)
    low = np.clip(np.floor(points.min(axis=0)).astype(int) - margin, 0, limits - 1)
    high = np.clip(np.ceil(points.max(axis=0)).astype(int) + margin + 1, low + 1, limits)
    flow = method.between(video, index, (slice(low[1], high[1]), slice(low[0], high[0])))
    radius = max(2, round(config.patch_heights * height))
    moved = []
    for x, y in np.rint(points - low).astype(int):
        x = int(np.clip(x, 0, flow.shape[1] - 1))
        y = int(np.clip(y, 0, flow.shape[0] - 1))
        patch = flow[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
        moved.append(np.median(patch.reshape(-1, 2), axis=0))
    return np.array(moved)


def find_switches(links: AnkleLinks, switch_cost_heights: float) -> np.ndarray:
    """每一對相鄰的完整影格之間，標記是否換了邊；證據剛好等於代價時視為沒換。"""

    return links.kept - links.crossed > switch_cost_heights


def detectable(links: AnkleLinks, switch_cost_heights: float) -> np.ndarray:
    """如果標記在這裡換邊，找不找得到。

    人工對調只會讓兩種距離互換，所以不必真的對調就能知道結果。
    """

    return links.crossed - links.kept > switch_cost_heights


def find_swaps(links: AnkleLinks, switch_cost_heights: float) -> np.ndarray:
    """每格是否左右對調；缺值的影格不判定（False）。

    只看得出標記在哪裡換邊，看不出哪一邊才是真的左腳，所以取對調較少的那一種。整趟左右相反
    不影響步頻。
    """

    changes = np.cumsum(find_switches(links, switch_cost_heights)) % 2
    return _fewest(links.n_frames, links.frames, np.concatenate(([0], changes)).astype(bool))


def find_swaps_by_side(walker: Walker) -> np.ndarray:
    """不用影像的對照：正面影片中，假設左腳踝整趟都在右腳踝的同一側。"""

    left, right = (walker.keypoints_px[:, walker.keypoint_names.index(name), 0] for name in _ANKLES)
    frames = np.flatnonzero(np.isfinite(left) & np.isfinite(right))
    return _fewest(left.size, frames, left[frames] > right[frames])


def _fewest(n_frames: int, frames: np.ndarray, swapped: np.ndarray) -> np.ndarray:
    result = np.zeros(n_frames, dtype=bool)
    result[frames] = ~swapped if 2 * np.count_nonzero(swapped) > swapped.size else swapped
    return result


def swap_ankles(walker: Walker, swapped: np.ndarray) -> Walker:
    """只對調腳踝的座標與信心，其他關節點不變。"""

    left, right = (walker.keypoint_names.index(name) for name in _ANKLES)
    keypoints, confidence = walker.keypoints_px.copy(), walker.confidence.copy()
    for values in (keypoints, confidence):
        values[swapped, left], values[swapped, right] = (
            values[swapped, right].copy(),
            values[swapped, left].copy(),
        )
    return replace(walker, keypoints_px=keypoints, confidence=confidence)
