"""從影片姿態檔選出走路的人，轉成既有步頻流程使用的姿態序列。

畫面中常有站著的工作人員。先把每格的人依位置與大小串成軌跡，再從大部分時間都在畫面
裡的人當中，選移動最多的一位。走路的人沒有被找到的影格保留為缺值，不用旁人補。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .capture_clock import RealTimeMap
from .config_checks import require_open_fraction, require_positive
from .errors import StageError
from .events import clip_key
from .pose import AnkleTrack, PoseSequence
from .video_poses import VideoPoses

REASON_TOO_SHORT = "fewer_than_two_frames"
REASON_NO_PERSON = "no_person"
REASON_RARELY_PRESENT = "nobody_present_long_enough"
REASON_NOBODY_WALKING = "nobody_walking"

FLAG_WALKER_PARTLY_MISSING = "walker_partly_missing"
FLAG_AMBIGUOUS_WALKER = "ambiguous_walker"
FLAG_PEOPLE_CLOSE = "another_person_close"

_TORSO = ("LShoulder", "RShoulder", "LHip", "RHip")


@dataclass(frozen=True)
class WalkerConfig:
    """距離以軀幹長（肩到髖）為單位，包含位置與體型的變化。

    依前四支乾淨影片每 10 秒的觀察訂定，沒有使用步頻：走路的人移動 1.3 到 7.4，站著的
    人多半在 0.4 以下；偵測中斷多在 0.7 秒內，最長 1.7 秒。

    同一個人在兩次出現之間最多移動 ``step_slack_torsos`` 加上 ``max_speed_torsos_s``
    乘以間隔秒數。第二名的移動量達到第一名的 ``ambiguous_ratio``，或有人靠近到
    ``close_torsos`` 以內（可能認錯人），就示警。
    """

    step_slack_torsos: float = 0.4
    max_speed_torsos_s: float = 1.5
    max_gap_s: float = 2.0
    min_present_frac: float = 0.6
    min_travel_torsos: float = 0.6
    ambiguous_ratio: float = 0.5
    close_torsos: float = 0.8

    def __post_init__(self) -> None:
        require_positive(
            self,
            "step_slack_torsos",
            "max_speed_torsos_s",
            "max_gap_s",
            "min_travel_torsos",
            "close_torsos",
        )
        require_open_fraction(self, "min_present_frac", "ambiguous_ratio")


@dataclass(frozen=True)
class ClipIdentity:
    """一趟走路的身分，和 ``events.clip_key`` 是同一組欄位。"""

    participant_id: str
    camera_position: str
    walking_direction: str
    trial_index: int

    @classmethod
    def from_key(cls, key: str) -> ClipIdentity:
        participant, camera, direction, trial = key.split("|")
        return cls(participant, camera, direction, int(trial))

    @property
    def key(self) -> str:
        return clip_key(
            self.participant_id, self.camera_position, self.walking_direction, self.trial_index
        )


@dataclass(frozen=True)
class ClipSpan:
    """影片中的一趟走路；起訖是影片時間，用 ``clock`` 換成真實秒數。"""

    clip: ClipIdentity
    start_s: float
    end_s: float
    clock: RealTimeMap

    @classmethod
    def from_alignment(cls, row: Mapping[str, Any]) -> ClipSpan:
        """``row`` 是對時結果中已對上的一趟。"""

        return cls(
            ClipIdentity.from_key(row["clip_key"]),
            row["start_s"],
            row["end_s"],
            RealTimeMap(**row["clock"]),
        )


@dataclass(frozen=True, eq=False)
class Walker:
    """走路的人每格的關節點；沒找到的影格是 NaN，時間是真實秒數。"""

    model: str
    keypoint_names: tuple[str, ...]
    time_s: np.ndarray
    keypoints_px: np.ndarray
    confidence: np.ndarray
    flags: tuple[str, ...]

    def sequence(self, clip: ClipIdentity, joints: tuple[str, str]) -> PoseSequence:
        """既有步頻流程的輸入；``joints`` 是代替左右腳踝的關節點。

        既有流程只讀左右腳踝，所以用足跟或腳趾時，也放進腳踝欄位。
        """

        tracks, values = [], {}
        for side, joint in zip("LR", joints, strict=True):
            index = self.keypoint_names.index(joint)
            track = AnkleTrack(
                self.keypoints_px[:, index, 0],
                self.keypoints_px[:, index, 1],
                self.confidence[:, index],
            )
            tracks.append(track)
            values |= {
                f"{side}Ankle_x": self.keypoints_px[:, index, 0],
                f"{side}Ankle_y": self.keypoints_px[:, index, 1],
                f"{side}Ankle_conf": self.confidence[:, index],
            }
        return PoseSequence(
            source_path=Path(f"{clip.key}|{self.model}|{joints[0][1:]}"),
            participant_id=clip.participant_id,
            model=self.model,
            camera_position=clip.camera_position,
            walking_direction=clip.walking_direction,
            trial_index=clip.trial_index,
            time_s=self.time_s,
            left=tracks[0],
            right=tracks[1],
            values=values,
            missing_frac={k: float(np.mean(~np.isfinite(v))) for k, v in values.items()},
        )


def select_walker(
    poses: VideoPoses,
    config: WalkerConfig,
    *,
    start_s: float,
    end_s: float,
    clock: RealTimeMap,
) -> Walker:
    """選出影片時間 [start_s, end_s] 內走路的人；沒有人符合時丟出 ``StageError``。"""

    # 起訖來自換算後的時間，留下浮點誤差的餘地。
    margin_s = 1e-6
    frames = np.flatnonzero(
        (poses.frame_time_s >= start_s - margin_s) & (poses.frame_time_s <= end_s + margin_s)
    )
    if frames.size < 2:
        raise StageError("track", REASON_TOO_SHORT)
    in_span = np.flatnonzero(np.isin(poses.person_frame, frames))
    if in_span.size == 0:
        raise StageError("track", REASON_NO_PERSON)
    time_s = clock.to_real(poses.frame_time_s)
    tracks = [
        track
        for track in _link(poses, time_s, in_span, config)
        if track.size >= config.min_present_frac * frames.size
    ]
    if not tracks:
        raise StageError("track", REASON_RARELY_PRESENT)
    travelled = np.array([_travel(poses, track) for track in tracks])
    order = np.argsort(-travelled, kind="stable")
    if travelled[order[0]] < config.min_travel_torsos:
        raise StageError("track", REASON_NOBODY_WALKING)
    walker = tracks[order[0]]

    rows = np.searchsorted(frames, poses.person_frame[walker])
    n_joints = len(poses.keypoint_names)
    keypoints = np.full((frames.size, n_joints, 2), np.nan)
    confidence = np.full((frames.size, n_joints), np.nan)
    keypoints[rows] = poses.keypoints_px[walker]
    confidence[rows] = poses.confidence[walker]
    rival = len(tracks) > 1 and travelled[order[1]] >= config.ambiguous_ratio * travelled[order[0]]
    checks = (
        (FLAG_WALKER_PARTLY_MISSING, walker.size < frames.size),
        (FLAG_AMBIGUOUS_WALKER, rival),
        (FLAG_PEOPLE_CLOSE, _someone_close(poses, walker, in_span, config)),
    )
    return Walker(
        model=poses.model,
        keypoint_names=poses.keypoint_names,
        time_s=time_s[frames],
        keypoints_px=keypoints,
        confidence=confidence,
        flags=tuple(name for name, raised in checks if raised),
    )


def _bodies(poses: VideoPoses, people: np.ndarray) -> np.ndarray:
    """每個人的軀幹中心 x、y 與軀幹長（像素）。"""

    columns = [poses.keypoint_names.index(name) for name in _TORSO]
    points = poses.keypoints_px[people][:, columns]
    shoulders, hips = points[:, :2].mean(axis=1), points[:, 2:].mean(axis=1)
    length = np.linalg.norm(shoulders - hips, axis=1)
    return np.column_stack(((shoulders + hips) / 2.0, length))


def _link(
    poses: VideoPoses, time_s: np.ndarray, people: np.ndarray, config: WalkerConfig
) -> list[np.ndarray]:
    """由近到遠配對前後出現的人；每人每格最多屬於一條軌跡。"""

    bodies = _bodies(poses, people)
    frame_of = poses.person_frame[people]
    tracks: list[list[int]] = []
    for frame in np.unique(frame_of):
        now = np.flatnonzero(frame_of == frame)
        pairs = []
        for number, track in enumerate(tracks):
            last = track[-1]
            gap_s = time_s[frame] - time_s[frame_of[last]]
            if gap_s > config.max_gap_s:
                continue
            step = np.linalg.norm(bodies[now] - bodies[last], axis=1) / max(bodies[last, 2], 1.0)
            limit = config.step_slack_torsos + config.max_speed_torsos_s * gap_s
            pairs += [
                (distance, number, person)
                for distance, person in zip(step, now, strict=True)
                if distance <= limit
            ]
        used_tracks, used_people = set(), set()
        for _, number, person in sorted(pairs):
            if number not in used_tracks and person not in used_people:
                tracks[number].append(int(person))
                used_tracks.add(number)
                used_people.add(person)
        tracks += [[int(person)] for person in now if person not in used_people]
    return [people[np.array(track)] for track in tracks]


def _travel(poses: VideoPoses, track: np.ndarray) -> float:
    """整段移動量：位置與體型的變化範圍，以軀幹長為單位。

    用第 5 到第 95 百分位，單格的抖動不會被當成移動。
    """

    bodies = _bodies(poses, track)
    spread = np.ptp(np.percentile(bodies, [5, 95], axis=0), axis=0)
    return float(np.linalg.norm(spread) / max(np.median(bodies[:, 2]), 1.0))


def _someone_close(
    poses: VideoPoses, walker: np.ndarray, people: np.ndarray, config: WalkerConfig
) -> bool:
    others = np.setdiff1d(people, walker)
    if others.size == 0:
        return False
    walker_bodies, other_bodies = _bodies(poses, walker), _bodies(poses, others)
    # 走路的人不見的影格，和他前後最近一次出現的位置比較。
    nearest = np.abs(poses.person_frame[others][:, None] - poses.person_frame[walker][None]).argmin(
        axis=1
    )
    apart = np.linalg.norm(other_bodies[:, :2] - walker_bodies[nearest, :2], axis=1)
    return bool((apart <= config.close_torsos * walker_bodies[nearest, 2]).any())
