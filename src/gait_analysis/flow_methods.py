"""光流方法：一種傳統（DIS）、一種深度學習（RAFT）。

兩種方法看到相同的影格與相同的範圍，輸出也相同：每個像素到下一格的移動量（像素）。DIS
只能用灰階；RAFT 依官方設定使用彩色。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Protocol

import cv2
import numpy as np

from .errors import StageError
from .manifest import package_versions
from .video import DecodedVideo
from .weights_files import WeightsFile, fetch_weights

FlowMethodName = Literal["dis", "raft"]
Window = tuple[slice, slice]

RAFT_WEIGHTS = WeightsFile(
    "raft_large_C_T_SKHT_V2-ff5fadd5.pth",
    "https://download.pytorch.org/models/raft_large_C_T_SKHT_V2-ff5fadd5.pth",
    "ff5fadd56d26b40647388883af1547351ea17868b765c05b27231e72dd16a322",
)
# RAFT 先縮成八分之一再建四層金字塔，太小的影像要補邊。
_RAFT_MIN_SIDE_PX = 128
_RAFT_UPDATES = 12


class FlowMethod(Protocol):
    """``settings`` 是影響光流結果的全部設定，寫入執行紀錄。"""

    name: FlowMethodName
    settings: dict[str, Any]
    packages: dict[str, str]

    def between(self, video: DecodedVideo, index: int, window: Window) -> np.ndarray:
        """第 ``index`` 格到下一格的移動量，形狀為（高, 寬, 2），順序是 x、y。"""
        ...


class DisFlow:
    name: FlowMethodName = "dis"

    def __init__(self) -> None:
        self._flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.settings = {"preset": "medium"}
        self.packages = package_versions(("opencv-python-headless",))

    def between(self, video: DecodedVideo, index: int, window: Window) -> np.ndarray:
        first, second = (np.ascontiguousarray(video.frames[i][window]) for i in (index, index + 1))
        return self._flow.calc(first, second, None)


class RaftFlow:
    name: FlowMethodName = "raft"

    def __init__(self, weights_dir: Path, *, device: str) -> None:
        import torch
        from torchvision.models.optical_flow import raft_large

        if device == "cuda" and not torch.cuda.is_available():
            raise StageError("flow", "GPU requested but torch cannot use it")
        self._torch, self._device = torch, device
        weights = fetch_weights(RAFT_WEIGHTS, weights_dir, stage="flow")
        model = raft_large(weights=None)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self._model = model.eval().to(device)
        self.settings = {
            "weights": RAFT_WEIGHTS.filename,
            "weights_sha256": RAFT_WEIGHTS.sha256,
            "device": device,
            "updates": _RAFT_UPDATES,
            "min_side_px": _RAFT_MIN_SIDE_PX,
        }
        self.packages = package_versions(("torch", "torchvision"))

    def between(self, video: DecodedVideo, index: int, window: Window) -> np.ndarray:
        if video.colour is None:
            raise ValueError("RAFT needs colour frames")
        torch = self._torch
        # BGR 轉成 RGB，數值換到 -1 到 1，和官方前處理相同。
        pair = np.stack([video.colour[i][window][..., ::-1] for i in (index, index + 1)])
        images = torch.from_numpy(np.ascontiguousarray(pair)).to(self._device)
        images = images.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        height, width = images.shape[-2:]
        padded = [max(_RAFT_MIN_SIDE_PX, -(-side // 8) * 8) for side in (height, width)]
        images = torch.nn.functional.pad(
            images, (0, padded[1] - width, 0, padded[0] - height), mode="replicate"
        )
        with torch.inference_mode():
            flow = self._model(images[:1], images[1:], num_flow_updates=_RAFT_UPDATES)[-1][0]
        return flow[:, :height, :width].permute(1, 2, 0).cpu().numpy()


def make_flow_method(name: FlowMethodName, weights_dir: Path, *, device: str) -> FlowMethod:
    return DisFlow() if name == "dis" else RaftFlow(weights_dir, device=device)
