"""自有網路：由連續五格修復中間一格（規格 D6）。

小型編碼解碼結構，沒有正規化層。輸出分成兩部分：整段視窗共用的亮度倍率，以及對中間那格的細節
修正。兩者分開，是因為只看畫面無法確定原本有多亮；混在一起學時，亮度的誤差會蓋過去雜訊與去模糊。
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from itertools import chain
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .config_checks import require_positive
from .errors import StageError
from .manifest import sha256_file

WINDOW_FRAMES = 5
# 亮度倍率的自然對數上下限；最暗的訓練樣本只剩原本的 0.1 倍，約需 10 倍。
LOG_GAIN_LIMITS = (-1.0, 3.0)
_CENTRE = WINDOW_FRAMES // 2


@dataclass(frozen=True)
class NetworkConfig:
    """``width`` 是最外層的特徵數；32 約有 110 萬個參數。"""

    width: int = 32

    def __post_init__(self) -> None:
        require_positive(self, "width")


class RestorationNet(nn.Module):
    """輸入（批次, 5, 3, 高, 寬），數值 0 到 1；輸出（批次, 3, 高, 寬）。高寬須為 4 的倍數。"""

    def __init__(self, config: NetworkConfig) -> None:
        super().__init__()
        w = config.width
        self.enter = nn.Sequential(_conv(3 * WINDOW_FRAMES, w), _conv(w, w))
        self.down1 = nn.Sequential(_conv(w, 2 * w, stride=2), _Residual(2 * w))
        self.down2 = nn.Sequential(_conv(2 * w, 4 * w, stride=2), _Residual(4 * w))
        self.context = nn.Sequential(
            nn.Linear(4 * w, 4 * w), _activation(), nn.Linear(4 * w, 4 * w)
        )
        self.middle = _Residual(4 * w)
        self.up1 = _upsample(4 * w, 2 * w)
        self.merge1 = _Residual(2 * w)
        self.up2 = _upsample(2 * w, w)
        self.leave = nn.Sequential(_conv(w, w), nn.Conv2d(w, 3, 3, padding=1))
        self.gain = nn.Sequential(nn.Linear(6, w), _activation(), nn.Linear(w, 1))
        # 一開始就等於「原樣輸出」，訓練較穩定。
        for last in (self.leave[-1], self.gain[-1]):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def log_gain(self, frames: torch.Tensor) -> torch.Tensor:
        """每段視窗一個亮度倍率的自然對數，由各色的平均與標準差估計；形狀（批次,）。

        這裡不限制範圍，超出時訓練才拉得回來；``forward`` 使用時才限制。
        """

        frames = frames.float()
        spread = torch.cat([frames.mean(dim=(1, 3, 4)), frames.std(dim=(1, 3, 4))], dim=1)
        # 加上約 5 個灰階，全黑的畫面才不會變成負無限大。
        return self.gain(torch.log(spread + 0.02))[:, 0].float()

    def forward(self, frames: torch.Tensor, log_gain: torch.Tensor | None = None) -> torch.Tensor:
        """``log_gain`` 只在訓練時提供，是由乾淨影格算出的正確倍率；平常由網路自己估。"""

        log_gain = self.log_gain(frames) if log_gain is None else log_gain
        gain = log_gain.clamp(*LOG_GAIN_LIMITS).exp()[:, None, None, None]
        full = self.enter(frames.flatten(1, 2))
        half = self.down1(full)
        quarter = self.down2(half)
        scale = torch.sigmoid(self.context(quarter.mean(dim=(2, 3))))
        quarter = self.middle(quarter * 2.0 * scale[..., None, None])
        half = self.merge1(half + self.up1(quarter))
        return gain * (frames[:, _CENTRE] + self.leave(full + self.up2(half)).float())


class _Residual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.body = nn.Sequential(_conv(width, width), nn.Conv2d(width, width, 3, padding=1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


def _activation() -> nn.Module:
    """負值保留一成斜率；一般的 ReLU 曾在訓練中全部變成 0，之後就再也學不動。"""

    return nn.LeakyReLU(0.1, inplace=True)


def _conv(inputs: int, outputs: int, *, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1), _activation())


def _upsample(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(inputs, 4 * outputs, 3, padding=1), nn.PixelShuffle(2))


def save_network(path: Path, network: RestorationNet, config: NetworkConfig) -> None:
    torch.save({"network": asdict(config), "weights": network.state_dict()}, path)


def load_network(path: Path, *, device: str) -> RestorationNet:
    try:
        saved: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
        network = RestorationNet(NetworkConfig(**saved["network"]))
        network.load_state_dict(saved["weights"])
    except (OSError, KeyError, TypeError, RuntimeError) as exc:
        raise StageError("restoration", f"unreadable network {path.name}: {exc}") from exc
    # 通道排在最後：RTX 3050 上快兩成、每份少用 0.5 GB；和原本的排列相比，少數像素差 1 個灰階。
    return network.eval().to(device, memory_format=torch.channels_last)


def read_training(folder: Path) -> dict[str, Any]:
    """訓練紀錄；沒有訓練完，或 ``network.pt`` 不是那次訓練的輸出時丟出 ``StageError``。"""

    run = json.loads((folder / "training.manifest.json").read_text(encoding="utf-8"))
    if run["finished_at_utc"] is None:
        raise StageError("restoration", f"training in {folder.name} has not finished")
    recorded = {Path(output["path"]).name: output["sha256"] for output in run["outputs"]}
    if recorded.get("network.pt") != sha256_file(folder / "network.pt"):
        raise StageError("restoration", f"the network in {folder.name} is not the trained one")
    return run


def training_settings(run: dict[str, Any], *, without: tuple[str, ...]) -> list[Any]:
    """除了 ``without`` 以外，所有會影響訓練結果的設定；相同才能公平比較兩個網路。"""

    config = run["config"]
    training = {k: v for k, v in config["training"].items() if k not in without}
    training["samples"] = {k: v for k, v in training["samples"].items() if k not in without}
    return [training, config["videos"], config["device"], run["git_commit"], run["packages"]]


def restore_with_network(
    frames: Iterable[np.ndarray], network: RestorationNet
) -> Iterator[np.ndarray]:
    """依序輸出修復後的 8 位元 BGR 影格，數量與尺寸不變；頭尾以最近的影格補齊視窗。"""

    window: deque[torch.Tensor] = deque(maxlen=WINDOW_FRAMES)
    device = next(network.parameters()).device
    source = iter(frames)
    first = next(source, None)
    if first is None:
        return
    height, width = first.shape[:2]
    padding = (0, -width % 4, 0, -height % 4)

    def prepare(frame: np.ndarray) -> torch.Tensor:
        image = torch.from_numpy(np.ascontiguousarray(frame)).to(device)
        image = image.permute(2, 0, 1)[None].float() / 255.0
        return nn.functional.pad(image, padding, mode="replicate")

    start = prepare(first)
    window.extend([start] * (_CENTRE + 1))
    pending = 1
    for tensor in chain((prepare(frame) for frame in source), [None] * _CENTRE):
        window.append(window[-1] if tensor is None else tensor)
        pending += tensor is not None
        if len(window) < WINDOW_FRAMES:
            continue
        if pending == 0:
            break
        with torch.inference_mode(), torch.autocast(device.type, enabled=device.type == "cuda"):
            output = network(torch.stack(list(window), dim=1))
        pending -= 1
        image = output[0, :, :height, :width].float().clamp(0.0, 1.0) * 255.0
        yield image.round().byte().permute(1, 2, 0).cpu().numpy()
