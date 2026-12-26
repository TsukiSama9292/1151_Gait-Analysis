"""左右腳修正的判斷規則：以手算得出答案的腳踝位置與固定的光流檢查。"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")
pytest.importorskip("av", reason="需要影像套件：uv run --group vision pytest")

import numpy as np  # noqa: E402

from gait_analysis.errors import StageError  # noqa: E402
from gait_analysis.flow_methods import DisFlow  # noqa: E402
from gait_analysis.label_repair import (  # noqa: E402
    LabelRepairConfig,
    detectable,
    find_swaps,
    find_swaps_by_side,
    link_ankles,
    swap_ankles,
)
from gait_analysis.video import DecodedVideo  # noqa: E402
from gait_analysis.walker import Walker  # noqa: E402

NAMES = ("Nose", "LAnkle", "RAnkle")
HEIGHT_PX, WIDTH_PX = 400, 600


class CrossingFlow:
    """畫面 x = 110 左側的像素往右移 ``step`` 像素，右側的往左移相同距離。"""

    name, settings, packages = "dis", {}, {}

    def __init__(self, step: float, *, vertical: bool = False) -> None:
        self._step, self._axis = step, int(vertical)

    def between(self, video, index, window) -> np.ndarray:
        rows, columns = window
        flow = np.zeros((rows.stop - rows.start, columns.stop - columns.start, 2))
        flow[..., self._axis] = np.where(np.arange(columns.start, columns.stop) < 110, 1, -1)
        return flow * self._step


def scene(
    left: np.ndarray, right: np.ndarray, *, scale: float = 1.0, late_s: float = 0.0
) -> tuple[Walker, DecodedVideo]:
    """頭在腳踝上方 200 像素；``scale`` 是骨架座標相對影片的倍數。"""

    n = len(left)
    head = (left + right) / 2.0
    head[:, 1] = np.nanmax([left[:, 1], right[:, 1]], axis=0) - 200.0
    points = np.stack([head, left, right], axis=1) * scale
    time_s = np.arange(n) / 30.0
    walker = Walker("RTMPose", NAMES, time_s, points, np.tile([0.9, 0.8, 0.7], (n, 1)), ())
    frames = np.random.default_rng(0).integers(0, 255, (n, HEIGHT_PX, WIDTH_PX), dtype=np.uint8)
    video = DecodedVideo(Path("one.mp4"), frames, time_s * (1 + late_s), WIDTH_PX, HEIGHT_PX, n)
    return walker, video


def standing(n: int, apart: tuple[float, float] = (20.0, 0.0)):
    left = np.tile([100.0, 250.0], (n, 1))
    return left, left + apart


def swaps(walker: Walker, video: DecodedVideo, method, *, scale: float = 1.0, cost: float = 0.03):
    links = link_ankles(walker, video, round(HEIGHT_PX * scale), method, LabelRepairConfig())
    return find_swaps(links, cost)


def crossing(n: int) -> tuple[np.ndarray, np.ndarray]:
    """兩腳每格互相越過：x 為 100 與 118、120 與 102 輪流。"""

    odd = np.arange(n) % 2
    left = np.column_stack([100.0 + 18.0 * odd, np.full(n, 250.0)])
    return left, np.column_stack([120.0 - 18.0 * odd, np.full(n, 250.0)])


def test_feet_that_pass_each_other_need_flow() -> None:
    # 假設腳踝不動時，下一格的右腳離這一格的左腳只有 2 像素，會誤判成標記換邊。
    walker, video = scene(*crossing(12))

    assert not swaps(walker, video, CrossingFlow(18.0)).any()
    assert swaps(walker, video, None).any()
    # 方向相反或 x、y 對調的光流都會判斷錯誤。
    assert swaps(walker, video, CrossingFlow(-18.0)).any()
    assert swaps(walker, video, CrossingFlow(18.0, vertical=True)).any()


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.5])
def test_pose_and_video_may_have_different_sizes(scale: float) -> None:
    left, right = crossing(12)
    left[4:9], right[4:9] = right[4:9].copy(), left[4:9].copy()
    walker, video = scene(left, right, scale=scale)

    found = swaps(walker, video, CrossingFlow(18.0), scale=scale)

    assert np.flatnonzero(found).tolist() == [4, 5, 6, 7, 8]


def test_cost_decides_how_much_closer_the_swapped_ankles_must_be() -> None:
    # 身高 200 像素、兩腳相距 5 像素：換邊時兩腳合計差 10 像素，也就是身高的 0.05 倍。
    left, right = standing(10, apart=(5.0, 0.0))
    left[3:6], right[3:6] = right[3:6].copy(), left[3:6].copy()
    walker, video = scene(left, right)

    assert swaps(walker, video, None, cost=0.04).sum() == 3
    assert swaps(walker, video, None, cost=0.06).sum() == 0
    links = link_ankles(walker, video, HEIGHT_PX, None, LabelRepairConfig())
    # 9 對中有 2 對已經換邊，其餘 7 對如果換邊就找得到。
    assert (detectable(links, 0.04).sum(), detectable(links, 0.06).sum()) == (7, 0)


@pytest.mark.parametrize(("missing", "expected"), [(3, 5), (12, 0)])
def test_labels_are_not_compared_across_a_long_gap(missing: int, expected: int) -> None:
    # 每秒 30 格，最長比較 0.25 秒（7 格）。缺口之後的 5 格左右相反。
    n = 10 + missing + 5
    left, right = standing(n)
    left[-5:], right[-5:] = right[-5:].copy(), left[-5:].copy()
    left[10 : 10 + missing] = np.nan
    walker, video = scene(left, right)

    assert swaps(walker, video, None).sum() == expected


def test_video_with_other_frame_times_is_refused() -> None:
    walker, video = scene(*standing(10), late_s=0.05)

    with pytest.raises(StageError, match="pose_and_video_frames_differ"):
        swaps(walker, video, None)


@pytest.mark.parametrize("ankle_y", [390.0, 399.0, 420.0, 520.0])
def test_ankles_at_or_below_the_frame_edge_do_not_stop_the_run(ankle_y: float) -> None:
    left, right = standing(6)
    left[:, 1] = right[:, 1] = ankle_y
    walker, video = scene(left, right)

    assert swaps(walker, video, DisFlow()).shape == (6,)


def test_side_control_and_swapping_move_position_and_confidence_together() -> None:
    left, right = standing(9)
    left[2:5], right[2:5] = right[2:5].copy(), left[2:5].copy()
    walker, _ = scene(left, right)

    swapped = find_swaps_by_side(walker)
    repaired = swap_ankles(walker, swapped)

    assert np.flatnonzero(swapped).tolist() == [2, 3, 4]
    assert (repaired.keypoints_px[:, 1, 0] == 100.0).all()
    assert repaired.confidence[:, 1].tolist() == [0.8, 0.8, 0.7, 0.7, 0.7, 0.8, 0.8, 0.8, 0.8]
