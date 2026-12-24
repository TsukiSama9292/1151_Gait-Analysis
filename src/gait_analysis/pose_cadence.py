"""由影片姿態檔算一趟走路的步頻：選出走路的人，再走期末報告的前處理與事件偵測。"""

from __future__ import annotations

from dataclasses import dataclass, field

from .errors import StageError
from .events import ClipCadence, EventConfig, detect_gait_events, summarize_clip
from .health_gait import FROZEN_EVENTS, FROZEN_PREPROCESS
from .pose import PoseSequence
from .preprocessing import PreprocessConfig, preprocess
from .video_poses import VideoPoses
from .walker import ClipIdentity, Walker, WalkerConfig, select_walker

PRIMARY_SIGNAL = "ankle"
# 主要結果只用腳踝；其餘足部關節點只在姿態模型有提供時另外列出。
SIGNAL_JOINTS = {
    "ankle": ("LAnkle", "RAnkle"),
    "heel": ("LHeel", "RHeel"),
    "toe": ("LBigToe", "RBigToe"),
}
REASON_NOT_ALIGNED = "clip_not_aligned_to_video"
FLAG_LOW_CONFIDENCE = "low_confidence_joints"


@dataclass(frozen=True)
class PoseCadenceConfig:
    """前處理與事件偵測固定使用期末報告的參數。

    ``max_low_confidence_frac``：任一腳的低信心影格超過這個比例就示警。
    """

    walker: WalkerConfig = field(default_factory=WalkerConfig)
    preprocess: PreprocessConfig = FROZEN_PREPROCESS
    events: EventConfig = FROZEN_EVENTS
    max_low_confidence_frac: float = 0.2


@dataclass(frozen=True)
class ClipSpan:
    """影片中的一趟走路；起訖是影片時間，乘上 ``real_s_per_video_s`` 為真實秒數。"""

    clip: ClipIdentity
    start_s: float
    end_s: float
    real_s_per_video_s: float


@dataclass(frozen=True)
class PoseCadence:
    """一趟走路、一種關節點的結果；拒絕時步頻為 None，並附階段與原因。"""

    signal: str
    cadence_steps_min: float | None
    rejected_stage: str | None = None
    reason: str | None = None
    detail: str | None = None
    flags: tuple[str, ...] = ()
    diagnostics: ClipCadence | None = None


def measure_clip(
    poses: VideoPoses, span: ClipSpan, config: PoseCadenceConfig
) -> tuple[PoseCadence, ...]:
    """每種可用的關節點各一筆，第一筆是主要結果（腳踝）。"""

    signals = [
        signal
        for signal, joints in SIGNAL_JOINTS.items()
        if set(joints) <= set(poses.keypoint_names)
    ]
    try:
        walker = select_walker(
            poses,
            config.walker,
            start_s=span.start_s,
            end_s=span.end_s,
            real_s_per_video_s=span.real_s_per_video_s,
        )
    except StageError as exc:
        return tuple(rejected(signal, exc) for signal in signals)
    return tuple(_measure(walker, span.clip, signal, config) for signal in signals)


def rejected(signal: str, error: StageError, flags: tuple[str, ...] = ()) -> PoseCadence:
    return PoseCadence(signal, None, rejected_stage=error.stage, reason=error.reason, flags=flags)


def _measure(
    walker: Walker, clip: ClipIdentity, signal: str, config: PoseCadenceConfig
) -> PoseCadence:
    sequence = walker.sequence(clip, SIGNAL_JOINTS[signal])
    return measure_sequence(sequence, signal, config, flags=walker.flags)


def measure_sequence(
    sequence: PoseSequence, signal: str, config: PoseCadenceConfig, flags: tuple[str, ...] = ()
) -> PoseCadence:
    """一段姿態序列的步頻；新舊模型都經過這裡，前處理、事件偵測與示警規則才會相同。"""

    try:
        prepared = preprocess(sequence, config.preprocess)
        result = summarize_clip(prepared, detect_gait_events(prepared, config.events))
    except StageError as exc:
        return rejected(signal, exc, flags)
    low = (
        result.features.left_low_conf_source_frac,
        result.features.right_low_conf_source_frac,
    )
    if any(frac is not None and frac > config.max_low_confidence_frac for frac in low):
        flags += (FLAG_LOW_CONFIDENCE,)
    accepted = result.status == "ok"
    return PoseCadence(
        signal,
        result.cadence_steps_min if accepted else None,
        rejected_stage=None if accepted else "events",
        reason=None if accepted else result.status,
        detail=result.detail,
        flags=flags,
        diagnostics=result,
    )
