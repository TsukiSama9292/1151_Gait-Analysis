from __future__ import annotations

from typing import Literal

StageName = Literal[
    "ingest",
    "decode",
    "flow",
    "pose",
    "track",
    "quality",
    "restoration",
    "preprocess",
    "events",
    "reliability",
    "fusion",
    "calibration",
    "weights",
    "evaluation",
    "stress",
    "parity",
    "transport",
    "stratified",
    "windows",
    "agreement",
    "report",
    "visuals",
    "deck",
    "paper",
    "script",
    "health_gait",
    "manifest",
]


class StageError(Exception):
    """Typed pipeline failure that names the stage which rejected the input."""

    def __init__(self, stage: StageName, reason: str) -> None:
        super().__init__(f"[{stage}] {reason}")
        self.stage = stage
        self.reason = reason

    def __reduce__(self) -> tuple[object, ...]:
        """讓平行行程能把錯誤原樣傳回；預設做法會因為參數數目不同而失敗。"""

        return type(self).__new__, (type(self), *self.args), self.__dict__


class PoseValidationError(StageError):
    """A pose file failed validation during ingest."""

    def __init__(self, reason: str) -> None:
        super().__init__("ingest", reason)
