"""Health&Gait AlphaPose JSON ingest.

The released Health&Gait pose files are JSON lists of frames::

    [
      {"frame": 0, "joints": null, "box": null},
      {"frame": 31, "joints": {"nose": {"x": 1.0, "y": 2.0}, ...}, "box": ...},
      ...
    ]

Only ``x`` and ``y`` are released for each COCO-17 joint; there is no tracker
confidence column. The adapter therefore returns ``confidence=None`` on each
ankle track, which the preprocessing and reliability stages already treat as
"confidence unavailable" rather than as a zero score.

The released files contain four scenarios per speed (with/without jacket and
two walking directions). Cadence labels are participant-level, so callers
should aggregate clips per participant and speed before comparing with the
OptoGait reference.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .errors import PoseValidationError
from .pose import AnkleTrack, PoseSequence

_FILENAME = re.compile(r"^(?P<clothing>WJ|WoJ)_(?P<direction>[12])_AlphaPose\.json$")
_SPEEDS = frozenset({"UGS", "FGS"})
_ANKLE_KEYS = {"left": "l_ankle", "right": "r_ankle"}
_DEFAULT_FPS = 30.0


@dataclass(frozen=True)
class HealthGaitClip:
    """Identity encoded in one released AlphaPose filename."""

    participant_id: str
    speed: str
    clothing: str
    direction: int
    source_path: Path


def parse_health_gait_path(path: str | Path) -> HealthGaitClip:
    """Parse ``.../pose/PA000/UGS/WJ_1_AlphaPose.json``."""

    source = Path(path)
    match = _FILENAME.match(source.name)
    if match is None:
        raise PoseValidationError(f"filename does not match Health&Gait pose pattern: {source.name}")

    speed = source.parent.name
    if speed not in _SPEEDS:
        raise PoseValidationError(f"unexpected Health&Gait speed directory: {speed}")

    participant = source.parent.parent.name
    if not participant.startswith("PA"):
        raise PoseValidationError(f"unexpected Health&Gait participant directory: {participant}")

    return HealthGaitClip(
        participant_id=participant,
        speed=speed,
        clothing=match.group("clothing"),
        direction=int(match.group("direction")),
        source_path=source,
    )


def load_health_gait_json(
    path: str | Path,
    fps: float = _DEFAULT_FPS,
) -> PoseSequence:
    """Load one released AlphaPose JSON as a :class:`PoseSequence`.

    Frames are indexed by their released ``frame`` field and converted to
    seconds with the documented 30 Hz grid. Frames whose ``joints`` payload is
    null, or that omit an ankle, become NaN samples instead of being dropped.
    """

    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be a finite positive number")

    clip = parse_health_gait_path(path)
    try:
        payload = json.loads(clip.source_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PoseValidationError(f"unreadable Health&Gait pose JSON: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise PoseValidationError(f"invalid Health&Gait pose JSON: {exc}") from exc

    if not isinstance(payload, list) or not payload:
        raise PoseValidationError("Health&Gait pose JSON must be a non-empty list")

    rows: list[tuple[int, dict[str, Any] | None]] = []
    for entry in payload:
        if not isinstance(entry, dict) or "frame" not in entry:
            raise PoseValidationError("each Health&Gait frame must be an object with a frame field")
        try:
            frame = int(entry["frame"])
        except (TypeError, ValueError) as exc:
            raise PoseValidationError(f"invalid frame index: {entry.get('frame')!r}") from exc
        joints = entry.get("joints")
        if joints is not None and not isinstance(joints, dict):
            raise PoseValidationError("joints must be an object or null")
        rows.append((frame, joints))

    rows.sort(key=lambda item: item[0])
    frames = np.asarray([row[0] for row in rows], dtype=float)
    if frames.size < 2:
        raise PoseValidationError("Health&Gait pose sequence needs at least two frames")
    if np.any(np.diff(frames) <= 0.0):
        raise PoseValidationError("Health&Gait frame indices must be strictly increasing")

    left_x, left_y = _joint_track(rows, "left")
    right_x, right_y = _joint_track(rows, "right")

    values = {
        "LAnkle_x": left_x,
        "LAnkle_y": left_y,
        "RAnkle_x": right_x,
        "RAnkle_y": right_y,
    }
    missing_frac = {
        column: float(np.mean(~np.isfinite(array))) for column, array in values.items()
    }

    return PoseSequence(
        source_path=clip.source_path,
        participant_id=clip.participant_id,
        model="AlphaPose",
        camera_position="unknown",
        walking_direction=str(clip.direction),
        trial_index=clip.direction,
        time_s=frames / float(fps),
        left=AnkleTrack(x_px=left_x, y_px=left_y, confidence=None),
        right=AnkleTrack(x_px=right_x, y_px=right_y, confidence=None),
        values=values,
        missing_frac=missing_frac,
    )


def _joint_track(
    rows: list[tuple[int, dict[str, Any] | None]],
    side: str,
) -> tuple[np.ndarray, np.ndarray]:
    key = _ANKLE_KEYS[side]
    x = np.full(len(rows), np.nan, dtype=float)
    y = np.full(len(rows), np.nan, dtype=float)
    for index, (_, joints) in enumerate(rows):
        if joints is None:
            continue
        joint = joints.get(key)
        if not isinstance(joint, dict):
            continue
        try:
            x[index] = float(joint["x"])
            y[index] = float(joint["y"])
        except (KeyError, TypeError, ValueError):
            continue
    return x, y
