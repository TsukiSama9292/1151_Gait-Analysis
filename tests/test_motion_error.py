"""動作誤差：以已知位移檢查光流指標的數值與方向。"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cv2", reason="需要影像套件：uv run --group vision pytest")

import cv2  # noqa: E402

from gait_analysis.motion_error import flow_between, motion_error, warping_error  # noqa: E402


@pytest.fixture(scope="module")
def texture() -> np.ndarray:
    """像自然影像一樣，同時有細小與大片的結構；光流法由縮小的影像開始找大位移。"""

    rng = np.random.default_rng(0)
    scales = []
    for size_px in (3.0, 10.0, 30.0):
        noise = rng.integers(0, 256, (320, 400, 3)).astype(np.float32)
        smooth = cv2.GaussianBlur(noise, (0, 0), size_px)
        scales.append((smooth - smooth.mean()) / smooth.std())
    return cv2.normalize(sum(scales), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def shifted(texture: np.ndarray, x: int, y: int) -> np.ndarray:
    """內容往右 ``x``、往下 ``y`` 像素；只取中間，沒有補邊。"""

    return texture[40 - y : 280 - y, 40 - x : 360 - x]


@pytest.mark.parametrize("estimator", ["farneback", "dis"])
def test_flow_recovers_a_known_shift(texture: np.ndarray, estimator: str) -> None:
    flow = flow_between(shifted(texture, 0, 0), shifted(texture, 4, -3), estimator)

    centre = flow[40:-40, 40:-40]
    assert np.median(centre[..., 0]) == pytest.approx(4.0, abs=0.2)
    assert np.median(centre[..., 1]) == pytest.approx(-3.0, abs=0.2)


@pytest.mark.parametrize("estimator", ["farneback", "dis"])
def test_lost_motion_costs_its_length(texture: np.ndarray, estimator: str) -> None:
    clean = (shifted(texture, 0, 0), shifted(texture, 4, -3))

    kept = motion_error(clean, clean, estimator)
    frozen = motion_error(clean, (clean[0], clean[0]), estimator)

    # 原本移動（4, -3），長度 5；修復後靜止，誤差就是 5 像素。
    assert kept.all_px == 0.0
    assert frozen.moving_px == pytest.approx(5.0, abs=0.4)


@pytest.mark.parametrize("shift_px", [16, 32])
def test_the_main_flow_method_follows_large_motion(texture: np.ndarray, shift_px: int) -> None:
    # REDS 相鄰兩格的移動中位數約 16 像素；主要的光流法必須量得到。
    still, moved = texture[:, 40:360], texture[:, 40 - shift_px : 360 - shift_px]
    flow = flow_between(still, moved, "dis")
    assert np.median(flow[40:-40, 60:-60, 0]) == pytest.approx(shift_px, abs=0.5)


def test_still_video_has_no_moving_pixels(texture: np.ndarray) -> None:
    still = (shifted(texture, 0, 0),) * 2
    assert motion_error(still, still, "dis").moving_px is None


def test_blurring_lowers_the_warping_error(texture: np.ndarray) -> None:
    # 說明為什麼變形誤差不能單獨當成動作指標。
    clean = (shifted(texture, 0, 0), shifted(texture, 4, -3))
    flow = np.zeros((*clean[0].shape[:2], 2), np.float32)

    blurred = tuple(cv2.GaussianBlur(image, (0, 0), 15.0) for image in clean)

    assert warping_error(flow, blurred) < 0.5 * warping_error(flow, clean)


def test_warping_with_the_true_shift_leaves_nothing(texture: np.ndarray) -> None:
    clean = (shifted(texture, 0, 0), shifted(texture, 4, -3))
    flow = np.zeros((*clean[0].shape[:2], 2), np.float32)
    flow[...] = (4.0, -3.0)
    assert warping_error(flow, clean) == pytest.approx(0.0, abs=1e-3)
