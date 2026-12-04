"""Health&Gait single-model cadence portability appendix.

The released Health&Gait archive provides AlphaPose JSON and participant-level
OptoGait cadence, but no source video and no second pose model. This module runs
the frozen TOAGA preprocessing and event pipeline on that pose-only input. It
does not tune preprocessing or event parameters on Health&Gait labels.

The analysis unit is participant x speed. Each participant/speed has up to four
released clips (with/without jacket, two walking directions), while the OptoGait
reference is participant-level. Accepted clip cadences are aggregated with a
median before comparison. This is a single-model portability check: the output
must never be presented as fusion, ESS, common-mode, T1/T2, or external
transport evidence.
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from .errors import PoseValidationError, StageError
from .events import EventConfig, EventStatus, detect_gait_events, summarize_clip
from .pose import AnkleTrack, PoseSequence
from .preprocessing import PreprocessConfig, preprocess

AGE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("<40", 0.0, 40.0),
    ("40-59", 40.0, 60.0),
    ("60-79", 60.0, 80.0),
    (">=80", 80.0, math.inf),
)
DEFAULT_BOOTSTRAP = 1000
DEFAULT_SEED = 20261201
_FILENAME = re.compile(r"^(?P<clothing>WJ|WoJ)_(?P<direction>[12])_AlphaPose\.json$")
_SPEEDS = frozenset({"UGS", "FGS"})
_ANKLE_KEYS = {"left": "l_ankle", "right": "r_ankle"}

# These values are written out in full rather than read from the mutable
# class defaults. A future edit to ``PreprocessConfig``/``EventConfig`` must not
# silently change the Health&Gait appendix; it has to update this pinned copy
# and therefore the recorded config hash.
FROZEN_PREPROCESS = PreprocessConfig(
    target_hz=30.0,
    band_low_hz=0.5,
    band_high_hz=4.0,
    filter_order=2,
    low_confidence_threshold=0.30,
    min_source_hz=10.0,
    edge_fill_policy="nearest",
    resample_to_target=True,
)
FROZEN_EVENTS = EventConfig(
    peak_min_separation_s=0.5,
    peak_prominence_sd=0.30,
    min_events_per_side=3,
    min_stride_intervals=4,
    stride_min_s=0.5,
    stride_max_s=2.5,
    acf_min_lag_s=0.4,
    acf_max_lag_s=2.0,
    acf_min_peak=0.20,
)


@dataclass(frozen=True)
class HealthGaitClip:
    """Identity encoded in one released AlphaPose filename."""

    participant_id: str
    speed: Literal["UGS", "FGS"]
    clothing: Literal["WJ", "WoJ"]
    direction: int
    source_path: Path


@dataclass(frozen=True)
class ClipError:
    """One rejected clip with a path relative to the pose root."""

    path: str
    stage: str
    reason: str


@dataclass(frozen=True)
class HealthGaitConfig:
    """Frozen analysis choices for the external appendix.

    The preprocessing and event settings are pinned to the TOAGA values in
    :data:`FROZEN_PREPROCESS` and :data:`FROZEN_EVENTS`. The runner does not
    expose tuning switches: changing this dataclass changes the frozen config
    hash and therefore the run manifest.
    """

    preprocess: PreprocessConfig = FROZEN_PREPROCESS
    events: EventConfig = FROZEN_EVENTS
    trim_missing_edges: bool = True
    clip_aggregation: Literal["median", "mean"] = "median"
    bootstrap_samples: int = DEFAULT_BOOTSTRAP
    bootstrap_seed: int = DEFAULT_SEED
    source_hz: float = 30.0

    def __post_init__(self) -> None:
        if self.clip_aggregation not in ("median", "mean"):
            raise ValueError("clip_aggregation must be 'median' or 'mean'")
        if self.bootstrap_samples < 0:
            raise ValueError("bootstrap_samples must be non-negative")
        if 0 < self.bootstrap_samples < 100:
            raise ValueError("bootstrap_samples must be zero or at least 100")
        if self.bootstrap_seed < 0:
            raise ValueError("bootstrap_seed must be non-negative")
        if not math.isfinite(self.source_hz) or self.source_hz <= 0.0:
            raise ValueError("source_hz must be a finite positive number")


@dataclass(frozen=True)
class ClipResult:
    """One released clip after the frozen cadence pipeline."""

    participant_id: str
    speed: Literal["UGS", "FGS"]
    clothing: Literal["WJ", "WoJ"]
    direction: int
    clip_id: str
    n_frames_source: int
    n_frames_trimmed: int
    n_frames_removed: int
    source_duration_s: float
    analysis_duration_s: float
    status: EventStatus
    detail: str | None
    cadence_steps_min: float | None
    stride_s: float | None
    n_events: int
    acf_peak: float
    left_missing_frac: float
    right_missing_frac: float

    def __post_init__(self) -> None:
        if self.n_frames_source < 2:
            raise ValueError("n_frames_source must be at least 2")
        if self.n_frames_trimmed < 2:
            raise ValueError("n_frames_trimmed must be at least 2")
        if self.n_frames_removed != self.n_frames_source - self.n_frames_trimmed:
            raise ValueError("n_frames_removed is inconsistent with the frame counts")
        if self.source_duration_s < 0.0 or self.analysis_duration_s < 0.0:
            raise ValueError("clip durations must be non-negative")
        for name in ("left_missing_frac", "right_missing_frac"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")


@dataclass(frozen=True)
class ParticipantSpeedResult:
    """One participant x speed aggregate plus its OptoGait reference."""

    participant_id: str
    speed: Literal["UGS", "FGS"]
    n_clips: int
    n_accepted: int
    coverage: float
    estimate_steps_min: float | None
    clip_cadences_steps_min: tuple[float, ...]
    n_clothing: int
    n_directions: int
    clip_duration_min_s: float | None
    clip_duration_max_s: float | None
    reference_steps_min: float | None = None
    age_years: float | None = None
    sex: int | None = None
    age_band: str | None = None


@dataclass(frozen=True)
class AgreementMetrics:
    """Agreement between estimated and reference cadence, with units named."""

    n: int
    mae_steps_min: float | None
    rmse_steps_min: float | None
    bias_steps_min: float | None
    sd_diff_steps_min: float | None
    loa_low_steps_min: float | None
    loa_high_steps_min: float | None
    pearson_r: float | None
    spearman_r: float | None
    mae_ci_low_steps_min: float | None
    mae_ci_high_steps_min: float | None
    pearson_ci_low: float | None
    pearson_ci_high: float | None
    mean_reference_steps_min: float | None
    mean_predicted_steps_min: float | None


@dataclass(frozen=True)
class CoverageSummary:
    n_with_reference: int
    mean: float | None
    median: float | None
    min: float | None
    max: float | None
    n_zero_accepted: int
    n_all_accepted: int


@dataclass(frozen=True)
class ClipDurationSummary:
    n_clips: int
    min_s: float | None
    median_s: float | None
    max_s: float | None


@dataclass(frozen=True)
class AppendixProvenance:
    """Run provenance rendered next to the appendix measurements."""

    run_id: str
    git_commit: str
    config_sha256: str
    pose_manifest_path: str
    pose_manifest_sha256: str
    source_hz: float
    camera_view: str
    calibration_status: str


@dataclass(frozen=True)
class HealthGaitLimitations:
    """The claims this appendix cannot support."""

    single_model: bool = True
    model: str = "AlphaPose"
    effective_sample_size: float = 1.0
    fusion_executed: bool = False
    common_mode_executed: bool = False
    answers_rq4: bool = False
    l4_evidence: bool = False
    reason: str = (
        "Health&Gait releases AlphaPose JSON only and no source RGB. A single "
        "model has ESS=1 below min_ess=2, and cross-model deviation, fusion, "
        "and common-mode signals are undefined."
    )


@dataclass(frozen=True)
class HealthGaitMetrics:
    overall: AgreementMetrics
    by_speed: Mapping[str, AgreementMetrics]
    by_age_band: Mapping[str, AgreementMetrics]
    by_sex: Mapping[str, AgreementMetrics]


@dataclass(frozen=True)
class HealthGaitSummary:
    n_clips: int
    n_clip_errors: int
    n_participants: int
    n_participant_speed: int
    n_usable_participant_speed: int
    clip_errors: tuple[ClipError, ...]
    clip_results: tuple[ClipResult, ...]
    participant_speed: tuple[ParticipantSpeedResult, ...]
    coverage: CoverageSummary
    metrics: HealthGaitMetrics
    worst_participants: tuple[ParticipantSpeedResult, ...]
    clip_duration_s: ClipDurationSummary
    age_band_counts: Mapping[str, int]
    under_40_usable_units: int
    limitations: HealthGaitLimitations

    def __post_init__(self) -> None:
        if self.n_clips != len(self.clip_results):
            raise ValueError("n_clips must match clip_results")
        if self.n_clip_errors != len(self.clip_errors):
            raise ValueError("n_clip_errors must match clip_errors")
        if self.n_participant_speed != len(self.participant_speed):
            raise ValueError("n_participant_speed must match participant_speed")
        usable = sum(1 for row in self.participant_speed if _usable(row))
        if self.n_usable_participant_speed != usable:
            raise ValueError("n_usable_participant_speed must match usable rows")
        participants = {clip.participant_id for clip in self.clip_results}
        if self.n_participants != len(participants):
            raise ValueError("n_participants must match distinct clip participants")


def parse_health_gait_path(path: str | Path) -> HealthGaitClip:
    """Parse ``.../pose/PA000/UGS/WJ_1_AlphaPose.json``."""

    source = Path(path)
    match = _FILENAME.match(source.name)
    if match is None:
        raise PoseValidationError(
            f"filename does not match Health&Gait pose pattern: {source.name}"
        )

    speed = source.parent.name
    if speed not in _SPEEDS:
        raise PoseValidationError(f"unexpected Health&Gait speed directory: {speed}")

    participant = source.parent.parent.name
    if not participant.startswith("PA"):
        raise PoseValidationError(f"unexpected Health&Gait participant directory: {participant}")

    return HealthGaitClip(
        participant_id=participant,
        speed=cast(Literal["UGS", "FGS"], speed),
        clothing=cast(Literal["WJ", "WoJ"], match.group("clothing")),
        direction=int(match.group("direction")),
        source_path=source,
    )


def load_health_gait_json(
    path: str | Path,
    fps: float = 30.0,
) -> PoseSequence:
    """Load one released AlphaPose JSON as a :class:`PoseSequence`.

    Frames are indexed by their released ``frame`` field and converted to
    seconds with the documented 30 Hz grid. Frames whose ``joints`` payload is
    null, or that omit an ankle, become NaN samples instead of being dropped.
    A present ankle whose coordinates are not finite numbers is corrupt input
    and raises :class:`PoseValidationError`; it is not silently converted to a
    missing sample.
    """

    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("fps must be a finite positive number")

    clip = parse_health_gait_path(path)
    try:
        payload = json.loads(clip.source_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PoseValidationError(f"unreadable Health&Gait pose JSON: {exc}") from exc
    except ValueError as exc:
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
    missing_frac = {column: float(np.mean(~np.isfinite(array))) for column, array in values.items()}

    return PoseSequence(
        source_path=clip.source_path,
        participant_id=clip.participant_id,
        model="AlphaPose",
        camera_position="unknown",
        walking_direction=f"{clip.clothing}_{clip.direction}",
        trial_index=clip.direction,
        time_s=frames / float(fps),
        left=AnkleTrack(x_px=left_x, y_px=left_y, confidence=None),
        right=AnkleTrack(x_px=right_x, y_px=right_y, confidence=None),
        values=values,
        missing_frac=missing_frac,
    )


def _joint_track(
    rows: Sequence[tuple[int, dict[str, Any] | None]],
    side: str,
) -> tuple[np.ndarray, np.ndarray]:
    key = _ANKLE_KEYS[side]
    x = np.full(len(rows), np.nan, dtype=float)
    y = np.full(len(rows), np.nan, dtype=float)
    for index, (frame, joints) in enumerate(rows):
        if joints is None or key not in joints:
            continue
        joint = joints[key]
        if not isinstance(joint, dict):
            raise PoseValidationError(
                f"frame {frame}: {key} must be an object with numeric x and y"
            )
        try:
            x_value = float(joint["x"])
            y_value = float(joint["y"])
        except (KeyError, TypeError, ValueError) as exc:
            raise PoseValidationError(f"frame {frame}: {key} has invalid coordinates") from exc
        if not math.isfinite(x_value) or not math.isfinite(y_value):
            raise PoseValidationError(f"frame {frame}: {key} coordinates must be finite")
        x[index] = x_value
        y[index] = y_value
    return x, y


def trim_missing_edges(sequence: PoseSequence) -> tuple[PoseSequence, int]:
    """Remove leading/trailing frames where both ankles are missing.

    The released files pad the walk with null-joint frames. Those frames carry
    no pose and would otherwise be edge-filled by the preprocessing stage. The
    rule only trims the outside; internal missing frames are preserved and
    reported through the usual missingness diagnostics.
    """

    observed = np.isfinite(sequence.left.x_px) & np.isfinite(sequence.left.y_px) | np.isfinite(
        sequence.right.x_px
    ) & np.isfinite(sequence.right.y_px)
    indices = np.flatnonzero(observed)
    if indices.size == 0:
        raise PoseValidationError("Health&Gait clip has no finite ankle samples")
    start = int(indices[0])
    stop = int(indices[-1]) + 1
    removed = int(sequence.n_frames - (stop - start))
    if removed == 0:
        return sequence, 0

    values = {column: np.asarray(array)[start:stop] for column, array in sequence.values.items()}
    missing_frac = {column: float(np.mean(~np.isfinite(array))) for column, array in values.items()}
    trimmed = PoseSequence(
        source_path=sequence.source_path,
        participant_id=sequence.participant_id,
        model=sequence.model,
        camera_position=sequence.camera_position,
        walking_direction=sequence.walking_direction,
        trial_index=sequence.trial_index,
        time_s=sequence.time_s[start:stop],
        left=AnkleTrack(
            x_px=values["LAnkle_x"],
            y_px=values["LAnkle_y"],
            confidence=None,
        ),
        right=AnkleTrack(
            x_px=values["RAnkle_x"],
            y_px=values["RAnkle_y"],
            confidence=None,
        ),
        values=values,
        missing_frac=missing_frac,
    )
    return trimmed, removed


def evaluate_clip(
    path: str | Path,
    config: HealthGaitConfig = HealthGaitConfig(),
) -> ClipResult:
    """Run the frozen cadence pipeline on one released JSON file."""

    clip = parse_health_gait_path(path)
    sequence = load_health_gait_json(path, fps=config.source_hz)
    source_frames = sequence.n_frames
    # Inclusive time span covered by the released frame indices. This keeps the
    # documented 30 Hz convention (87 frames -> 2.9 s) and does not treat a
    # dropped frame in the middle as a shorter clip.
    source_duration_s = round(
        float(sequence.time_s[-1] - sequence.time_s[0]) + 1.0 / config.source_hz,
        6,
    )
    removed = 0
    if config.trim_missing_edges:
        sequence, removed = trim_missing_edges(sequence)

    signal = preprocess(sequence, config.preprocess)
    events = detect_gait_events(signal, config.events)
    cadence = summarize_clip(signal, events)

    return ClipResult(
        participant_id=clip.participant_id,
        speed=clip.speed,
        clothing=clip.clothing,
        direction=clip.direction,
        clip_id=clip.source_path.name,
        n_frames_source=source_frames,
        n_frames_trimmed=sequence.n_frames,
        n_frames_removed=removed,
        source_duration_s=source_duration_s,
        analysis_duration_s=_duration_s(sequence),
        status=cadence.status,
        detail=cadence.detail,
        cadence_steps_min=cadence.cadence_steps_min,
        stride_s=cadence.stride_s,
        n_events=cadence.n_events,
        acf_peak=cadence.acf_peak,
        left_missing_frac=sequence.missing_frac["LAnkle_x"],
        right_missing_frac=sequence.missing_frac["RAnkle_x"],
    )


def _duration_s(sequence: PoseSequence) -> float:
    if sequence.n_frames < 2:
        return 0.0
    return round(float(sequence.time_s[-1] - sequence.time_s[0]), 6)


def evaluate_clips(
    pose_root: str | Path,
    config: HealthGaitConfig = HealthGaitConfig(),
    limit: int | None = None,
) -> tuple[tuple[ClipResult, ...], tuple[ClipError, ...]]:
    """Evaluate the frozen prefix of released JSON files under ``pose_root``.

    Returns successful rows plus explicit error rows. Errors are not silently
    dropped, and the relative path stays usable without leaking a workstation
    absolute path into the artefact.
    """

    if limit is not None and limit < 0:
        raise ValueError("limit must be non-negative")
    root = Path(pose_root)
    if not root.is_dir():
        raise StageError("health_gait", f"pose root not found: {root}")
    paths = sorted(root.glob("PA*/*/*.json"))
    if not paths:
        raise StageError("health_gait", f"no Health&Gait pose files found under: {root}")
    if limit is not None:
        paths = paths[:limit]
    results: list[ClipResult] = []
    errors: list[ClipError] = []
    for path in paths:
        try:
            results.append(evaluate_clip(path, config))
        except StageError as exc:
            errors.append(
                ClipError(
                    path=_relative_to(path, root),
                    stage=exc.stage,
                    reason=exc.reason,
                )
            )
    return tuple(results), tuple(errors)


def _relative_to(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return path.name


def aggregate_participant_speed(
    clips: Iterable[ClipResult],
    aggregation: Literal["median", "mean"] = "median",
) -> tuple[ParticipantSpeedResult, ...]:
    """Aggregate accepted clip cadences per participant and speed."""

    if aggregation not in ("median", "mean"):
        raise ValueError("aggregation must be 'median' or 'mean'")

    grouped: dict[tuple[str, str], list[ClipResult]] = defaultdict(list)
    for clip in clips:
        grouped[(clip.participant_id, clip.speed)].append(clip)

    rows: list[ParticipantSpeedResult] = []
    for (participant, speed), group in sorted(grouped.items()):
        accepted = [
            clip.cadence_steps_min
            for clip in group
            if clip.status == "ok" and clip.cadence_steps_min is not None
        ]
        estimate = None
        if accepted:
            estimate = float(np.median(accepted) if aggregation == "median" else np.mean(accepted))
        durations = [clip.source_duration_s for clip in group]
        rows.append(
            ParticipantSpeedResult(
                participant_id=participant,
                speed=speed,
                n_clips=len(group),
                n_accepted=len(accepted),
                coverage=len(accepted) / len(group) if group else 0.0,
                estimate_steps_min=estimate,
                clip_cadences_steps_min=tuple(sorted(float(value) for value in accepted)),
                n_clothing=len({clip.clothing for clip in group}),
                n_directions=len({clip.direction for clip in group}),
                clip_duration_min_s=min(durations) if durations else None,
                clip_duration_max_s=max(durations) if durations else None,
            )
        )
    return tuple(rows)


def load_reference(metadata_dir: str | Path) -> pd.DataFrame:
    """Load participant-level OptoGait cadence and covariates."""

    root = Path(metadata_dir)
    try:
        gait = pd.read_csv(root / "gait_parameters.csv")
        measures = pd.read_csv(root / "patients_measures.csv")
    except (OSError, pd.errors.ParserError) as exc:
        raise StageError("health_gait", f"cannot read Health&Gait metadata: {exc}") from exc
    for column in ("ID", "Cadence_UGS", "Cadence_FGS"):
        if column not in gait.columns:
            raise StageError("health_gait", f"gait_parameters.csv is missing {column}")
    for column in ("ID", "Sex", "Age"):
        if column not in measures.columns:
            raise StageError("health_gait", f"patients_measures.csv is missing {column}")
    try:
        merged = gait.merge(
            measures[["ID", "Sex", "Age"]],
            on="ID",
            how="left",
            validate="one_to_one",
        )
    except pd.errors.MergeError as exc:
        raise StageError("health_gait", f"duplicate participant IDs: {exc}") from exc
    merged["age_band"] = merged["Age"].map(_age_band)
    return merged


def attach_reference(
    participant_speed: Sequence[ParticipantSpeedResult],
    reference: pd.DataFrame,
) -> tuple[ParticipantSpeedResult, ...]:
    """Join the participant-level reference onto participant/speed rows."""

    if "ID" not in reference.columns:
        raise StageError("health_gait", "reference table is missing ID")
    lookup = reference.set_index("ID")
    if lookup.index.has_duplicates:
        raise StageError("health_gait", "reference table has duplicate participant IDs")
    rows: list[ParticipantSpeedResult] = []
    for row in participant_speed:
        participant = row.participant_id
        if participant not in lookup.index:
            rows.append(row)
            continue
        reference_row = lookup.loc[participant]
        value = reference_row.get(f"Cadence_{row.speed}")
        age = _optional_float(reference_row.get("Age"))
        age_band = _optional_text(reference_row.get("age_band")) or _age_band(age)
        rows.append(
            replace(
                row,
                reference_steps_min=_optional_float(value),
                age_years=age,
                sex=_optional_int(reference_row.get("Sex")),
                age_band=age_band,
            )
        )
    return tuple(rows)


def agreement(
    predicted: Sequence[float],
    reference: Sequence[float],
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> AgreementMetrics:
    """MAE, RMSE, bias, limits of agreement, and correlation with bootstrap CIs."""

    pred = np.asarray(predicted, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if pred.shape != ref.shape:
        raise ValueError("predicted and reference must have the same shape")
    mask = np.isfinite(pred) & np.isfinite(ref)
    pred = pred[mask]
    ref = ref[mask]
    n = int(pred.size)
    if n == 0:
        return _empty_agreement()

    diff = pred - ref
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff**2)))
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1)) if n > 1 else None
    loa_low = bias - 1.96 * sd if sd is not None else None
    loa_high = bias + 1.96 * sd if sd is not None else None
    pearson = _pearson(pred, ref)
    spearman = _spearman(pred, ref)
    mae_ci = _bootstrap_ci(pred, ref, _mae, bootstrap_samples, seed)
    pearson_ci = _bootstrap_ci(pred, ref, _pearson, bootstrap_samples, seed + 1)
    return AgreementMetrics(
        n=n,
        mae_steps_min=mae,
        rmse_steps_min=rmse,
        bias_steps_min=bias,
        sd_diff_steps_min=sd,
        loa_low_steps_min=loa_low,
        loa_high_steps_min=loa_high,
        pearson_r=pearson,
        spearman_r=spearman,
        mae_ci_low_steps_min=mae_ci[0],
        mae_ci_high_steps_min=mae_ci[1],
        pearson_ci_low=pearson_ci[0],
        pearson_ci_high=pearson_ci[1],
        mean_reference_steps_min=float(np.mean(ref)),
        mean_predicted_steps_min=float(np.mean(pred)),
    )


def agreement_by_group(
    rows: Sequence[ParticipantSpeedResult],
    group_key: Literal["speed", "age_band", "sex"],
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict[str, AgreementMetrics]:
    """Compute agreement within each value of a participant/speed field."""

    groups: dict[str, list[ParticipantSpeedResult]] = defaultdict(list)
    for row in rows:
        groups[str(getattr(row, group_key))].append(row)
    return {
        key: agreement(
            [row.estimate_steps_min for row in group if _usable(row)],
            [row.reference_steps_min for row in group if _usable(row)],
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        for key, group in sorted(groups.items())
    }


def summarize_health_gait(
    clips: Sequence[ClipResult],
    errors: Sequence[ClipError],
    reference: pd.DataFrame,
    config: HealthGaitConfig = HealthGaitConfig(),
) -> HealthGaitSummary:
    """Build the typed single-model appendix summary."""

    participant_speed = attach_reference(
        aggregate_participant_speed(clips, config.clip_aggregation),
        reference,
    )
    usable = [row for row in participant_speed if _usable(row)]
    with_reference = [row for row in participant_speed if row.reference_steps_min is not None]

    metrics = HealthGaitMetrics(
        overall=agreement(
            [row.estimate_steps_min for row in usable],
            [row.reference_steps_min for row in usable],
            bootstrap_samples=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ),
        by_speed=agreement_by_group(
            usable,
            "speed",
            bootstrap_samples=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ),
        by_age_band=agreement_by_group(
            usable,
            "age_band",
            bootstrap_samples=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ),
        by_sex=agreement_by_group(
            usable,
            "sex",
            bootstrap_samples=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ),
    )

    coverage_values = [row.coverage for row in with_reference]
    durations = [clip.source_duration_s for clip in clips]
    band_counts = {
        label: sum(1 for row in usable if row.age_band == label) for label, _low, _high in AGE_BANDS
    }
    worst = tuple(sorted(usable, key=_absolute_error, reverse=True)[:10])
    return HealthGaitSummary(
        n_clips=len(clips),
        n_clip_errors=len(errors),
        n_participants=len({clip.participant_id for clip in clips}),
        n_participant_speed=len(participant_speed),
        n_usable_participant_speed=len(usable),
        clip_errors=tuple(errors),
        clip_results=tuple(clips),
        participant_speed=participant_speed,
        coverage=CoverageSummary(
            n_with_reference=len(with_reference),
            mean=float(np.mean(coverage_values)) if coverage_values else None,
            median=float(np.median(coverage_values)) if coverage_values else None,
            min=float(np.min(coverage_values)) if coverage_values else None,
            max=float(np.max(coverage_values)) if coverage_values else None,
            n_zero_accepted=sum(1 for row in with_reference if row.n_accepted == 0),
            n_all_accepted=sum(1 for row in with_reference if row.n_accepted == row.n_clips),
        ),
        metrics=metrics,
        worst_participants=worst,
        clip_duration_s=ClipDurationSummary(
            n_clips=len(durations),
            min_s=float(np.min(durations)) if durations else None,
            median_s=float(np.median(durations)) if durations else None,
            max_s=float(np.max(durations)) if durations else None,
        ),
        age_band_counts=band_counts,
        under_40_usable_units=band_counts["<40"],
        limitations=HealthGaitLimitations(),
    )


def render_appendix_markdown(
    summary: HealthGaitSummary,
    *,
    provenance: AppendixProvenance,
) -> str:
    """Render the human-facing single-model appendix document."""

    overall = summary.metrics.overall
    clip_range = _format_interval(summary.clip_duration_s.min_s, summary.clip_duration_s.max_s)
    left_missing = _mean_or_none([clip.left_missing_frac for clip in summary.clip_results])
    right_missing = _mean_or_none([clip.right_missing_frac for clip in summary.clip_results])
    lines = [
        "# Health&Gait 單模型附錄",
        "",
        "- 這是 AlphaPose-only 的 cadence portability check，不是 full-scheme transport。",
        "- 分析單位是 participant×speed；reference 是 participant-level OptoGait cadence。",
        "",
        "## 整體一致性",
        "",
        "| 指標 | 值 |",
        "|---|---:|",
        f"| 可用 participant×speed units | {summary.n_usable_participant_speed} |",
        f"| MAE (steps/min) | {_format(overall.mae_steps_min)} |",
        f"| Bias (steps/min) | {_format(overall.bias_steps_min)} |",
        f"| LoA (steps/min) | "
        f"{_format_interval(overall.loa_low_steps_min, overall.loa_high_steps_min)} |",
        f"| MAE 95% CI (steps/min) | "
        f"{_format_interval(overall.mae_ci_low_steps_min, overall.mae_ci_high_steps_min)} |",
        f"| Pearson r | {_format(overall.pearson_r)} |",
        f"| Pearson r 95% CI | "
        f"{_format_interval(overall.pearson_ci_low, overall.pearson_ci_high)} |",
        "",
        "## 速度分層",
        "",
        "| 速度 | n | MAE (steps/min) | Bias (steps/min) | LoA (steps/min) | r |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for speed in ("FGS", "UGS"):
        metric = summary.metrics.by_speed.get(speed)
        if metric is None:
            continue
        loa = _format_interval(metric.loa_low_steps_min, metric.loa_high_steps_min)
        lines.append(
            f"| {speed} | {metric.n} | {_format(metric.mae_steps_min)} | "
            f"{_format(metric.bias_steps_min)} | {loa} | {_format(metric.pearson_r)} |"
        )
    coverage = summary.coverage
    lines.extend(
        [
            "",
            "## 覆蓋率與資料品質",
            "",
            "| 指標 | 值 |",
            "|---|---:|",
            f"| 有 reference 的 participant×speed units | {coverage.n_with_reference} |",
            f"| 平均 clip 覆蓋率 | {_format(coverage.mean)} |",
            f"| 最低 clip 覆蓋率 | {_format(coverage.min)} |",
            f"| 全部 clip 被接受的 units | {coverage.n_all_accepted} |",
            f"| 完全沒有可用 clip 的 units | {coverage.n_zero_accepted} |",
            f"| Clip 讀取／管線錯誤 | {summary.n_clip_errors} |",
            f"| 平均左腳踝缺值比例 | {_format(left_missing)} |",
            f"| 平均右腳踝缺值比例 | {_format(right_missing)} |",
            "",
            "## 邊界與 confound",
            "",
            f"- 年齡分布：{_format_age_bands(summary.age_band_counts)}；"
            f"usable units 中 {summary.under_40_usable_units} 個小於 40 歲。",
            f"- Clip 長度（source，含端點）：{clip_range} 秒；短 clip 會放大事件偵測誤差。",
            "- 只有 AlphaPose、沒有來源 RGB；ESS=1、沒有 fusion、沒有 common-mode。",
            "- 不能回答 RQ4，也不是 L4 主證據；不能說這是 external validation 或臨床驗證。",
            "",
            "## Provenance",
            "",
            f"- Run ID：`{provenance.run_id}`。",
            f"- Git commit：`{provenance.git_commit}`。",
            f"- Config SHA256：`{provenance.config_sha256}`。",
            f"- Pose manifest：`{provenance.pose_manifest_path}`"
            f"（SHA256 `{provenance.pose_manifest_sha256}`）。",
            f"- Source rate：{provenance.source_hz:g} Hz；camera view：{provenance.camera_view}；"
            f"calibration：`{provenance.calibration_status}`。",
            "",
        ]
    )
    return "\n".join(lines)


def _usable(row: ParticipantSpeedResult) -> bool:
    return row.reference_steps_min is not None and row.estimate_steps_min is not None


def _absolute_error(row: ParticipantSpeedResult) -> float:
    if row.estimate_steps_min is None or row.reference_steps_min is None:
        return -1.0
    return abs(row.estimate_steps_min - row.reference_steps_min)


def _age_band(age: Any) -> str | None:
    if age is None or (isinstance(age, float) and math.isnan(age)):
        return None
    value = float(age)
    for label, low, high in AGE_BANDS:
        if low <= value < high:
            return label
    return None


def _optional_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _optional_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _optional_text(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def _empty_agreement() -> AgreementMetrics:
    return AgreementMetrics(
        n=0,
        mae_steps_min=None,
        rmse_steps_min=None,
        bias_steps_min=None,
        sd_diff_steps_min=None,
        loa_low_steps_min=None,
        loa_high_steps_min=None,
        pearson_r=None,
        spearman_r=None,
        mae_ci_low_steps_min=None,
        mae_ci_high_steps_min=None,
        pearson_ci_low=None,
        pearson_ci_high=None,
        mean_reference_steps_min=None,
        mean_predicted_steps_min=None,
    )


def _mae(pred: np.ndarray, ref: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - ref)))


def _pearson(pred: np.ndarray, ref: np.ndarray) -> float | None:
    if pred.size < 2:
        return None
    pred_std = float(np.std(pred))
    ref_std = float(np.std(ref))
    if pred_std == 0.0 or ref_std == 0.0:
        return None
    value = float(np.corrcoef(pred, ref)[0, 1])
    return value if math.isfinite(value) else None


def _spearman(pred: np.ndarray, ref: np.ndarray) -> float | None:
    if pred.size < 2:
        return None
    pred_rank = pd.Series(pred).rank(method="average").to_numpy()
    ref_rank = pd.Series(ref).rank(method="average").to_numpy()
    return _pearson(pred_rank, ref_rank)


def _bootstrap_ci(
    pred: np.ndarray,
    ref: np.ndarray,
    statistic: Callable[[np.ndarray, np.ndarray], float | None],
    samples: int,
    seed: int,
) -> tuple[float | None, float | None]:
    if samples <= 0 or pred.size < 2:
        return (None, None)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(samples):
        indices = rng.integers(0, pred.size, pred.size)
        value = statistic(pred[indices], ref[indices])
        if value is not None and math.isfinite(value):
            values.append(float(value))
    if not values:
        return (None, None)
    low, high = np.percentile(values, [2.5, 97.5])
    return (float(low), float(high))


def _format(value: float | None) -> str:
    if value is None:
        return "not estimable"
    return f"{value:.2f}"


def _format_interval(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "not estimable"
    return f"{low:.2f} to {high:.2f}"


def _format_age_bands(counts: Mapping[str, int]) -> str:
    return "、".join(f"{label}: {count}" for label, count in counts.items())


def _mean_or_none(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


__all__ = [
    "AGE_BANDS",
    "FROZEN_EVENTS",
    "FROZEN_PREPROCESS",
    "AgreementMetrics",
    "AppendixProvenance",
    "ClipDurationSummary",
    "ClipError",
    "ClipResult",
    "CoverageSummary",
    "HealthGaitClip",
    "HealthGaitConfig",
    "HealthGaitLimitations",
    "HealthGaitMetrics",
    "HealthGaitSummary",
    "ParticipantSpeedResult",
    "aggregate_participant_speed",
    "agreement",
    "agreement_by_group",
    "attach_reference",
    "evaluate_clip",
    "evaluate_clips",
    "load_health_gait_json",
    "load_reference",
    "parse_health_gait_path",
    "render_appendix_markdown",
    "summarize_health_gait",
    "trim_missing_edges",
]
