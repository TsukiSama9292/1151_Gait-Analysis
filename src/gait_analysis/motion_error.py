"""動作誤差：修復後影片的光流，和乾淨影片光流的差距（tOF，Chu 等人，ACM TOG 2020）。

單位是像素，差距取向量長度（原論文是兩個方向各取絕對值）。原論文用 Farneback 光流，但它在
大位移時不準：REDS 相鄰兩格的移動中位數約 16 像素，移動 32 像素時誤差可達數像素。因此以 DIS
為主，Farneback 只用來對照。兩者都和訓練時使用的 RAFT 不同。

變形誤差是另一個常用指標：把後一格依乾淨影片的光流移回前一格後的差距。畫面變糊也會讓它變小，所以必須
和乾淨影片自己的數值一起看。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

import cv2
import numpy as np

FlowEstimator = Literal["farneback", "dis"]


@dataclass(frozen=True)
class MotionError:
    """``moving_px`` 只計算乾淨影片中移動超過門檻的像素；整張都沒有移動時為 None。"""

    all_px: float
    moving_px: float | None


def motion_error(
    clean: tuple[np.ndarray, np.ndarray],
    restored: tuple[np.ndarray, np.ndarray],
    estimator: FlowEstimator,
    *,
    moving_threshold_px: float = 0.5,
) -> MotionError:
    """兩組相鄰影格（BGR）之間光流的平均距離。"""

    reference = flow_between(*clean, estimator)
    distance = np.linalg.norm(flow_between(*restored, estimator) - reference, axis=-1)
    moving = np.linalg.norm(reference, axis=-1) > moving_threshold_px
    return MotionError(
        float(distance.mean()), float(distance[moving].mean()) if moving.any() else None
    )


def flow_between(first: np.ndarray, second: np.ndarray, estimator: FlowEstimator) -> np.ndarray:
    """第一格到第二格的移動量（像素），形狀為（高, 寬, 2），順序是 x、y。"""

    if estimator not in get_args(FlowEstimator):
        raise ValueError(f"unknown flow estimator: {estimator}")
    grey = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (first, second)]
    if estimator == "dis":
        return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(*grey, None)
    return cv2.calcOpticalFlowFarneback(*grey, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def warping_error(reference_flow: np.ndarray, frames: tuple[np.ndarray, np.ndarray]) -> float:
    """後一格依 ``reference_flow`` 移回前一格後，平均的亮度差（0 到 255）；移出畫面的像素不計。"""

    height, width = reference_flow.shape[:2]
    x, y = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    source_x, source_y = x + reference_flow[..., 0], y + reference_flow[..., 1]
    inside = (source_x >= 0) & (source_x <= width - 1) & (source_y >= 0) & (source_y <= height - 1)
    first, second = (image.astype(np.float32) for image in frames)
    moved = cv2.remap(second, source_x, source_y, cv2.INTER_LINEAR)
    difference = np.abs(moved - first).mean(axis=-1)[inside]
    if difference.size == 0:
        raise ValueError("the flow moves every pixel out of the frame")
    return float(difference.mean())
