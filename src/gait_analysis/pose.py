from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .errors import PoseValidationError

REQUIRED_COLUMNS = ("time", "LAnkle_x", "LAnkle_y", "RAnkle_x", "RAnkle_y")

_FILENAME = re.compile(
    r"^(?P<participant>OAW\d+)-(?P<model>\w+)-(?P<camera>top|bottom)-"
    r"(?P<direction>front|back)-(?P<trial>\d+)\.csv$"
)


@dataclass(frozen=True)
class IngestConfig:
    """Ingest validation rules.

    ``confidence_bounds`` is opt-in because tracker scores are not calibrated
    to a common scale. The released TOAGA ankle columns reach 1.032 and
    non-ankle columns reach 5.474, so enforcing ``[0, 1]`` by default would
    reject valid files. Pass explicit bounds when the source documents them.

    Independent of the optional bounds, confidence values must be
    non-negative where present: a negative tracker score has no meaning and is
    a sign that the column was read incorrectly. No upper bound is assumed.
    """

    required_columns: tuple[str, ...] = REQUIRED_COLUMNS
    confidence_bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        required = set(self.required_columns)
        missing = [column for column in REQUIRED_COLUMNS if column not in required]
        if missing:
            raise ValueError(f"required_columns must include {missing}")
        if self.confidence_bounds is not None:
            low, high = self.confidence_bounds
            if not math.isfinite(low) or not math.isfinite(high):
                raise ValueError("confidence_bounds must be finite")
            if low < 0.0 or low >= high:
                raise ValueError("confidence_bounds must satisfy 0 <= low < high")


@dataclass(frozen=True, eq=False)
class AnkleTrack:
    """Pixel-space ankle trajectory and its per-frame confidence."""

    x_px: np.ndarray
    y_px: np.ndarray
    confidence: np.ndarray | None


@dataclass(frozen=True, eq=False)
class PoseSequence:
    """One released pose CSV, validated but not resampled.

    Primary ankle signals are typed. ``values`` keeps every released column
    (hips, knees, other joints) for later stages; it is not the boundary for
    the ankle trajectory.
    """

    source_path: Path
    participant_id: str
    model: str
    camera_position: str
    walking_direction: str
    trial_index: int
    time_s: np.ndarray
    left: AnkleTrack
    right: AnkleTrack
    values: dict[str, np.ndarray]
    missing_frac: dict[str, float]

    @property
    def n_frames(self) -> int:
        return int(self.time_s.size)


def load_pose_csv(
    path: str | Path,
    config: IngestConfig = IngestConfig(),
) -> PoseSequence:
    """Load a TOAGA pose CSV and fail closed on unusable input."""

    source = Path(path)
    if not source.is_file():
        raise PoseValidationError(f"file not found: {source}")

    metadata = _parse_filename(source.name)

    try:
        frame = pd.read_csv(source)
    except Exception as exc:  # pragma: no cover - pandas raises several types
        raise PoseValidationError(f"unreadable CSV: {exc}") from exc

    if frame.empty:
        raise PoseValidationError(f"empty pose sequence: {source.name}")

    missing = [column for column in config.required_columns if column not in frame.columns]
    if missing:
        raise PoseValidationError(f"missing required columns: {missing}")

    time_s = _to_float(frame, "time")
    if not np.all(np.isfinite(time_s)):
        raise PoseValidationError("time contains non-finite values")
    if np.any(np.diff(time_s) <= 0.0):
        raise PoseValidationError("time is not strictly increasing")

    for column in (c for c in frame.columns if c.endswith("_conf")):
        confidence = _to_float(frame, column)
        finite = confidence[np.isfinite(confidence)]
        if finite.size and np.any(finite < 0.0):
            raise PoseValidationError(f"{column} has negative confidence")
        if config.confidence_bounds is not None:
            low, high = config.confidence_bounds
            if finite.size and (np.any(finite < low) or np.any(finite > high)):
                raise PoseValidationError(f"{column} outside [{low}, {high}]")

    values: dict[str, np.ndarray] = {}
    missing_frac: dict[str, float] = {}
    for column in frame.columns:
        if column == "time":
            continue
        array = _to_float(frame, column)
        values[column] = array
        missing_frac[column] = float(np.mean(~np.isfinite(array)))

    left = AnkleTrack(
        x_px=values["LAnkle_x"],
        y_px=values["LAnkle_y"],
        confidence=values.get("LAnkle_conf"),
    )
    right = AnkleTrack(
        x_px=values["RAnkle_x"],
        y_px=values["RAnkle_y"],
        confidence=values.get("RAnkle_conf"),
    )

    return PoseSequence(
        source_path=source,
        participant_id=metadata["participant"],
        model=metadata["model"],
        camera_position=metadata["camera"],
        walking_direction=metadata["direction"],
        trial_index=int(metadata["trial"]),
        time_s=time_s,
        left=left,
        right=right,
        values=values,
        missing_frac=missing_frac,
    )


def slice_pose_sequence(
    sequence: PoseSequence,
    start_s: float,
    end_s: float,
) -> PoseSequence:
    """Select source frames inside an absolute-time window.

    The returned sequence keeps the original clip identity in ``source_path``
    and metadata. The caller records the window separately; this function does
    not invent a new clip identity. ``missing_frac`` is recomputed because a
    crop can remove or expose missing frames.
    """

    if not math.isfinite(start_s) or not math.isfinite(end_s):
        raise PoseValidationError("window bounds must be finite")
    if start_s >= end_s:
        raise PoseValidationError("window start must be before window end")

    mask = (sequence.time_s >= start_s) & (sequence.time_s <= end_s)
    if int(mask.sum()) < 2:
        raise PoseValidationError(f"window [{start_s}, {end_s}] contains fewer than two frames")

    values = {column: np.asarray(array)[mask] for column, array in sequence.values.items()}
    missing_frac = {column: float(np.mean(~np.isfinite(array))) for column, array in values.items()}
    left = AnkleTrack(
        x_px=values["LAnkle_x"],
        y_px=values["LAnkle_y"],
        confidence=values.get("LAnkle_conf"),
    )
    right = AnkleTrack(
        x_px=values["RAnkle_x"],
        y_px=values["RAnkle_y"],
        confidence=values.get("RAnkle_conf"),
    )
    return PoseSequence(
        source_path=sequence.source_path,
        participant_id=sequence.participant_id,
        model=sequence.model,
        camera_position=sequence.camera_position,
        walking_direction=sequence.walking_direction,
        trial_index=sequence.trial_index,
        time_s=sequence.time_s[mask],
        left=left,
        right=right,
        values=values,
        missing_frac=missing_frac,
    )


def _to_float(frame: pd.DataFrame, column: str) -> np.ndarray:
    try:
        return frame[column].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise PoseValidationError(f"column {column} is not numeric") from exc


def _parse_filename(name: str) -> dict[str, str]:
    match = _FILENAME.match(name)
    if match is None:
        raise PoseValidationError(f"filename does not match TOAGA pose pattern: {name}")
    return match.groupdict()
