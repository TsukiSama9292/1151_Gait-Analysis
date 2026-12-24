"""訓練自有網路（規格 D6）：畫面接近乾淨影格，加上可以拿掉的動作目標。

動作目標是已發表的做法：修復後相鄰兩格的光流，要接近乾淨影片的光流。光流由固定不動的小型 RAFT
計算；評估時用另外的光流法。兩個版本只差 ``motion_weight``，其餘設定、樣本與初始權重都相同。
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from .config_checks import require_positive
from .errors import StageError
from .restoration_data import SAMPLE_KINDS, SampleConfig
from .restoration_net import LOG_GAIN_LIMITS, WINDOW_FRAMES, NetworkConfig, RestorationNet
from .weights_files import WeightsFile, fetch_weights

RAFT_SMALL = WeightsFile(
    "raft_small_C_T_V2-01064c6d.pth",
    "https://download.pytorch.org/models/raft_small_C_T_V2-01064c6d.pth",
    "01064c6dba73b0fc9fc8edf772248560a00a3acfd62ac6677e9eeebad9680e27",
)
_MAX_SKIPPED_IN_A_ROW = 10
# 兩批影像（批次, 3, 高, 寬），RGB，數值 0 到 1；輸出（批次, 2, 高, 寬），單位是像素。
MotionEstimator = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class TrainingConfig:
    """``motion_weight`` 為 0 就是拿掉動作目標的對照組。

    ``motion_limit_px`` 限制每個像素的光流差距，避免少數估錯的光流主導訓練。
    ``sequences_per_step`` 乘上 ``samples.crops_per_sequence`` 是批次大小。
    """

    steps: int
    motion_weight: float
    seed: int = 0
    sequences_per_step: int = 2
    learning_rate: float = 3e-4
    final_learning_rate: float = 1e-6
    warmup_steps: int = 500
    weight_decay: float = 1e-4
    gradient_limit: float = 1.0
    motion_limit_px: float = 10.0
    motion_updates: int = 6
    network: NetworkConfig = field(default_factory=NetworkConfig)
    samples: SampleConfig = field(default_factory=SampleConfig)

    def __post_init__(self) -> None:
        require_positive(
            self,
            "steps",
            "sequences_per_step",
            "learning_rate",
            "final_learning_rate",
            "warmup_steps",
            "weight_decay",
            "gradient_limit",
            "motion_limit_px",
            "motion_updates",
        )
        if not math.isfinite(self.motion_weight) or self.motion_weight < 0.0:
            raise ValueError("motion_weight must be finite and non-negative")


@dataclass(frozen=True)
class StepLoss:
    """``image_by_kind`` 只含這一步出現過的劣化種類；``gradient_norm`` 是細節分支限制之前的長度。

    ``image`` 使用正確的亮度倍率計算；``log_gain`` 是網路自己估的倍率和它的差距（自然對數）。
    ``updated`` 為 False 時，誤差或梯度不是有限值，這一步沒有更新權重。
    """

    step: int
    image: float
    image_by_kind: dict[str, float]
    motion_px: float | None
    log_gain: float
    gradient_norm: float
    updated: bool


def load_motion_estimator(weights_dir: Path, *, device: str, updates: int) -> MotionEstimator:
    """固定不動的小型 RAFT；梯度仍會經過它傳回影像。"""

    from torchvision.models.optical_flow import raft_small

    path = fetch_weights(RAFT_SMALL, weights_dir, stage="restoration")
    model = raft_small(weights=None)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model = model.eval().requires_grad_(False).to(device)

    def estimate(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
        return model(first * 2.0 - 1.0, second * 2.0 - 1.0, num_flow_updates=updates)[-1]

    return estimate


def _true_log_gain(degraded: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """乾淨與劣化視窗平均亮度比值的自然對數，加上半個灰階避免除以 0。"""

    half_level = 0.5 / 255.0
    means = [window.mean(dim=(1, 2, 3, 4)) + half_level for window in (clean, degraded)]
    return torch.log(means[0] / means[1]).clamp(*LOG_GAIN_LIMITS)


class Training:
    """訓練狀態；``state`` 與 ``resume`` 讓訓練中斷後接續。

    接續後看到的資料與學習率和不中斷時相同。CPU 上的權重逐位元相同；顯示卡的運算順序不固定，
    所以同一設定跑兩次也會有很小的差異，這個差異由換種子的版本一起涵蓋。

    混合精度偶爾會溢位，那一步不更新權重；``skipped_updates`` 記錄次數，連續太多次就停止。
    """

    def __init__(
        self, config: TrainingConfig, *, device: str, motion: MotionEstimator | None
    ) -> None:
        if (motion is None) != (config.motion_weight == 0.0):
            raise ValueError("a motion estimator is needed exactly when motion_weight is above 0")
        torch.manual_seed(config.seed)
        self.config, self._motion, self._device = config, motion, device
        self.network = RestorationNet(config.network).to(device)
        self.step = 0
        self.skipped_updates = 0
        self._skipped_in_a_row = 0
        self._optimizer = torch.optim.AdamW(
            self.network.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
        )
        self._schedule = torch.optim.lr_scheduler.LambdaLR(self._optimizer, self._rate)
        self._scaler = torch.amp.GradScaler(device, enabled=device == "cuda")

    def run(
        self, batches: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]
    ) -> Iterator[StepLoss]:
        """``batches`` 是 ``RestorationSamples`` 的數組樣本，最前面多一個「組」的維度。"""

        self.network.train()
        for degraded, clean, kinds in batches:
            yield self._learn(self._prepare(degraded), self._prepare(clean), kinds.flatten())

    def state(self) -> dict[str, Any]:
        return {
            "config": asdict(self.config),
            "step": self.step,
            "skipped_updates": self.skipped_updates,
            "weights": self.network.state_dict(),
            "optimizer": self._optimizer.state_dict(),
            "schedule": self._schedule.state_dict(),
            "scaler": self._scaler.state_dict(),
        }

    def resume(self, state: dict[str, Any]) -> None:
        if state["config"] != asdict(self.config):
            raise StageError("restoration", "the checkpoint was trained with other settings")
        self.network.load_state_dict(state["weights"])
        self._optimizer.load_state_dict(state["optimizer"])
        self._schedule.load_state_dict(state["schedule"])
        self._scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        self.skipped_updates = state["skipped_updates"]

    def _prepare(self, frames: torch.Tensor) -> torch.Tensor:
        return frames.flatten(0, 1).to(self._device, non_blocking=True).float() / 255.0

    def _learn(self, degraded: torch.Tensor, clean: torch.Tensor, kinds: torch.Tensor) -> StepLoss:
        config = self.config
        # 每段六格切成兩個相鄰的五格視窗，得到相鄰兩格的修復結果。
        windows = torch.cat([degraded[:, :WINDOW_FRAMES], degraded[:, 1:]])
        targets = (clean[:, WINDOW_FRAMES // 2], clean[:, WINDOW_FRAMES // 2 + 1])
        true_gain = _true_log_gain(windows, torch.cat([clean[:, :WINDOW_FRAMES], clean[:, 1:]]))
        with torch.autocast(self._device, enabled=self._device == "cuda"):
            restored = self.network(windows, true_gain)
            gain_loss = (self.network.log_gain(windows) - true_gain).abs().mean()
        restored = restored.float()
        per_sample = (restored - torch.cat(targets)).abs().mean(dim=(1, 2, 3))
        image_loss = per_sample.mean()
        motion_loss = None
        if self._motion is not None:
            motion_loss = self._motion_loss(restored, targets)
        # 倍率只由自己的小分支學，兩個目標沒有共用的參數，所以不需要調權重。
        loss = image_loss + gain_loss
        if motion_loss is not None:
            loss = loss + config.motion_weight * motion_loss
        self._optimizer.zero_grad(set_to_none=True)
        self._scaler.scale(loss).backward()
        self._scaler.unscale_(self._optimizer)
        # 兩個分支各自限制，亮度的梯度才不會壓低細節的更新。
        gain = list(self.network.gain.parameters())
        detail = [p for name, p in self.network.named_parameters() if not name.startswith("gain.")]
        gain_norm = float(nn.utils.clip_grad_norm_(gain, config.gradient_limit))
        norm = float(nn.utils.clip_grad_norm_(detail, config.gradient_limit))
        updated = math.isfinite(norm + gain_norm) and bool(torch.isfinite(loss))
        if updated:
            self._scaler.step(self._optimizer)
            self._skipped_in_a_row = 0
        else:
            self.skipped_updates += 1
            self._skipped_in_a_row += 1
            if self._skipped_in_a_row >= _MAX_SKIPPED_IN_A_ROW:
                raise StageError("restoration", f"training diverged at step {self.step}")
        self._scaler.update()
        self._schedule.step()
        self.step += 1
        errors = per_sample.detach().reshape(2, -1).mean(dim=0).cpu()
        return StepLoss(
            self.step,
            float(errors.mean()),
            {
                SAMPLE_KINDS[kind]: float(errors[kinds == kind].mean())
                for kind in kinds.unique().tolist()
            },
            None if motion_loss is None else float(motion_loss.detach()),
            float(gain_loss.detach()),
            norm,
            updated,
        )

    def _motion_loss(
        self, restored: torch.Tensor, targets: tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        # RAFT 用 RGB 訓練，影格是 BGR。
        first, second = (image.flip(1) for image in restored.chunk(2))
        with torch.no_grad():
            wanted = self._motion(*(image.flip(1) for image in targets))
        difference = torch.linalg.vector_norm(self._motion(first, second) - wanted, dim=1)
        return difference.clamp(max=self.config.motion_limit_px).mean()

    def _rate(self, step: int) -> float:
        """先線性升高，再依餘弦降到最後的學習率；回傳相對於起始學習率的倍數。"""

        config = self.config
        if step < config.warmup_steps:
            return (step + 1) / config.warmup_steps
        progress = (step - config.warmup_steps) / max(1, config.steps - config.warmup_steps)
        floor = config.final_learning_rate / config.learning_rate
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
