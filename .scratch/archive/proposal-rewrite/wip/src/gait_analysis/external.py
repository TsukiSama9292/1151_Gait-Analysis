"""External cadence evaluation on the released Health&Gait AlphaPose JSON.

The released archive contains AlphaPose keypoints but no source video and no
tracker confidence. This module evaluates the frozen TOAGA cadence pipeline on
that pose-only input. It does not tune preprocessing or event parameters on
Health&Gait labels.

The analysis unit is participant x speed. Each participant/speed has up to four
released clips (with/without jacket, two walking directions), while the
OptoGait reference is participant-level. We therefore aggregate accepted clip
cadences with a median before comparing with the reference. Clip-level
agreement is also reported as a descriptive secondary view.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .errors import PoseValidationError, StageError
from .events import EventConfig, detect_gait_events, summarize_clip
from .health_gait import load_health_gait_json, parse_health_gait_path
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


@dataclass(frozen=True)
class HealthGaitConfig:
    """Frozen analysis choices for the external evaluation."""

    preprocess: PreprocessConfig = PreprocessConfig()
    events: EventConfig = EventConfig()
    trim_missing_edges: bool = True
    clip_aggregation: str = "median"
    bootstrap_samples: int = DEFAULT_BOOTSTRAP
    bootstrap_seed: int = DEFAULT_SEED

    def __post_init__(self) -> None:
        if self.clip_aggregation not in ("median", "mean"):
            raise ValueError("clip_aggregation must be 'median' or 'mean'")
        if self.bootstrap_samples < 0:
            raise ValueError("bootstrap_samples must be non-negative")
        if self.bootstrap_samples and self.bootstrap_samples < 100:
            raise ValueError("bootstrap_samples must be zero or at least 100")


@dataclass(frozen=True)
class ClipResult:
    participant_id: str
    speed: str
    clothing: str
    direction: int
    clip_id: str
    n_frames_source: int
    n_frames_trimmed: int
    n_frames_removed: int
    status: str
    detail: str | None
    cadence_steps_min: float | None
    stride_s: float | None
    n_events: int
    acf_peak: float
    left_missing_frac: float
    right_missing_frac: float


def trim_missing_edges(sequence: PoseSequence) -> tuple[PoseSequence, int]:
    """Remove leading/trailing frames where both ankles are missing.

    The released files pad the walk with null-joint frames. Those frames carry
    no pose and would otherwise be edge-filled by the preprocessing stage. The
    rule only trims the outside; internal missing frames are preserved and
    reported through the usual missingness diagnostics.
    """

    observed = (
        np.isfinite(sequence.left.x_px)
        & np.isfinite(sequence.left.y_px)
        | np.isfinite(sequence.right.x_px)
        & np.isfinite(sequence.right.y_px)
    )
    indices = np.flatnonzero(observed)
    if indices.size == 0:
        raise PoseValidationError("Health&Gait clip has no finite ankle samples")
    start = int(indices[0])
    stop = int(indices[-1]) + 1
    removed = int(sequence.n_frames - (stop - start))
    if removed == 0:
        return sequence, 0

    values = {column: np.asarray(array)[start:stop] for column, array in sequence.values.items()}
    missing_frac = {
        column: float(np.mean(~np.isfinite(array))) for column, array in values.items()
    }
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
    sequence = load_health_gait_json(path)
    source_frames = sequence.n_frames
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
        status=cadence.status,
        detail=cadence.detail,
        cadence_steps_min=cadence.cadence_steps_min,
        stride_s=cadence.stride_s,
        n_events=cadence.n_events,
        acf_peak=cadence.acf_peak,
        left_missing_frac=sequence.missing_frac["LAnkle_x"],
        right_missing_frac=sequence.missing_frac["RAnkle_x"],
    )


def evaluate_clips(
    pose_root: str | Path,
    config: HealthGaitConfig = HealthGaitConfig(),
    limit: int | None = None,
) -> tuple[list[ClipResult], list[dict[str, Any]]]:
    """Evaluate every released JSON under ``pose_root``.

    Returns successful :class:`ClipResult` rows plus explicit error rows for
    files that fail ingest or processing. Errors are not silently dropped.
    """

    root = Path(pose_root)
    paths = sorted(root.glob("PA*/*/*.json"))
    if limit is not None:
        paths = paths[:limit]
    results: list[ClipResult] = []
    errors: list[dict[str, Any]] = []
    for path in paths:
        try:
            results.append(evaluate_clip(path, config))
        except (PoseValidationError, StageError, ValueError) as exc:
            errors.append({"path": str(path), "error": str(exc)})
    return results, errors


def aggregate_participant_speed(
    clips: Sequence[ClipResult],
    aggregation: str = "median",
) -> list[dict[str, Any]]:
    """Aggregate accepted clip cadences per participant and speed."""

    if aggregation not in ("median", "mean"):
        raise ValueError("aggregation must be 'median' or 'mean'")

    grouped: dict[tuple[str, str], list[ClipResult]] = defaultdict(list)
    for clip in clips:
        grouped[(clip.participant_id, clip.speed)].append(clip)

    rows: list[dict[str, Any]] = []
    for (participant, speed), group in sorted(grouped.items()):
        accepted = [
            clip.cadence_steps_min
            for clip in group
            if clip.status == "ok" and clip.cadence_steps_min is not None
        ]
        estimate = None
        if accepted:
            estimate = float(np.median(accepted) if aggregation == "median" else np.mean(accepted))
        rows.append(
            {
                "participant_id": participant,
                "speed": speed,
                "n_clips": len(group),
                "n_accepted": len(accepted),
                "coverage": len(accepted) / len(group) if group else 0.0,
                "estimate_steps_min": estimate,
                "clip_cadences": sorted(float(value) for value in accepted),
                "n_clothing": len({clip.clothing for clip in group}),
                "n_directions": len({clip.direction for clip in group}),
            }
        )
    return rows


def load_reference(metadata_dir: str | Path) -> pd.DataFrame:
    """Load participant-level OptoGait cadence and covariates."""

    root = Path(metadata_dir)
    gait = pd.read_csv(root / "gait_parameters.csv")
    measures = pd.read_csv(root / "patients_measures.csv")
    merged = gait.merge(measures[["ID", "Sex", "Age"]], on="ID", how="left", validate="one_to_one")
    merged["age_band"] = merged["Age"].map(_age_band)
    return merged


def load_dataset_estimation(metadata_dir: str | Path) -> pd.DataFrame:
    """Load the dataset authors' pose-estimated cadence table."""

    return pd.read_csv(Path(metadata_dir) / "gait_parameters_estimation.csv")


def attach_reference(
    participant_speed: Sequence[dict[str, Any]],
    reference: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Join the participant-level reference onto participant/speed rows."""

    lookup = reference.set_index("ID")
    rows: list[dict[str, Any]] = []
    for row in participant_speed:
        participant = str(row["participant_id"])
        speed = str(row["speed"])
        ref_row = lookup.loc[participant] if participant in lookup.index else None
        reference_value = None
        age = None
        sex = None
        age_band = None
        if ref_row is not None:
            column = f"Cadence_{speed}"
            value = ref_row.get(column)
            if pd.notna(value):
                reference_value = float(value)
            age_value = ref_row.get("Age")
            if pd.notna(age_value):
                age = float(age_value)
            sex_value = ref_row.get("Sex")
            if pd.notna(sex_value):
                sex = int(sex_value)
            age_band = ref_row.get("age_band")
        enriched = dict(row)
        enriched.update(
            {
                "reference_steps_min": reference_value,
                "age_years": age,
                "sex": sex,
                "age_band": age_band,
            }
        )
        rows.append(enriched)
    return rows


def agreement(
    predicted: Sequence[float],
    reference: Sequence[float],
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """MAE, RMSE, bias, limits of agreement, and correlation with bootstrap CIs."""

    pred = np.asarray(predicted, dtype=float)
    ref = np.asarray(reference, dtype=float)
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
    return {
        "n": n,
        "mae_steps_min": mae,
        "rmse_steps_min": rmse,
        "bias_steps_min": bias,
        "sd_diff_steps_min": sd,
        "loa_low_steps_min": loa_low,
        "loa_high_steps_min": loa_high,
        "pearson_r": pearson,
        "spearman_r": spearman,
        "mae_ci_low": mae_ci[0],
        "mae_ci_high": mae_ci[1],
        "pearson_ci_low": pearson_ci[0],
        "pearson_ci_high": pearson_ci[1],
        "mean_reference_steps_min": float(np.mean(ref)),
        "mean_predicted_steps_min": float(np.mean(pred)),
    }


def agreement_by_group(
    rows: Sequence[dict[str, Any]],
    group_key: str,
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, Any]]:
    """Compute agreement within each value of a grouping column."""

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row.get(group_key))].append(row)
    return {
        key: agreement(
            [row["estimate_steps_min"] for row in group if _usable(row)],
            [row["reference_steps_min"] for row in group if _usable(row)],
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
        for key, group in sorted(groups.items())
    }


def comparison_with_dataset_estimation(
    reference: pd.DataFrame,
    estimation: pd.DataFrame,
    *,
    bootstrap_samples: int = DEFAULT_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> dict[str, dict[str, Any]]:
    """Agreement of the dataset authors' own pose estimates with OptoGait."""

    merged = reference.merge(estimation, on="ID", how="inner", suffixes=("_gt", "_est"))
    report: dict[str, dict[str, Any]] = {}
    for speed in ("UGS", "FGS"):
        ground_truth = merged[f"Cadence_{speed}_gt"]
        estimated = merged[f"Cadence_{speed}_est"]
        mask = ground_truth.notna() & estimated.notna()
        report[speed] = agreement(
            estimated[mask].to_numpy(),
            ground_truth[mask].to_numpy(),
            bootstrap_samples=bootstrap_samples,
            seed=seed,
        )
    return report


def summarize_external(
    clips: Sequence[ClipResult],
    errors: Sequence[dict[str, Any]],
    reference: pd.DataFrame,
    estimation: pd.DataFrame,
    config: HealthGaitConfig = HealthGaitConfig(),
) -> dict[str, Any]:
    """Build the full external-evaluation payload."""

    participant_speed = attach_reference(
        aggregate_participant_speed(clips, config.clip_aggregation),
        reference,
    )
    usable = [row for row in participant_speed if _usable(row)]
    clip_rows = [row for row in participant_speed if row["reference_steps_min"] is not None]

    metrics = {
        "overall": agreement(
            [row["estimate_steps_min"] for row in usable],
            [row["reference_steps_min"] for row in usable],
            bootstrap_samples=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ),
        "by_speed": agreement_by_group(
            usable,
            "speed",
            bootstrap_samples=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ),
        "by_age_band": agreement_by_group(
            usable,
            "age_band",
            bootstrap_samples=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ),
        "by_sex": agreement_by_group(
            usable,
            "sex",
            bootstrap_samples=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ),
        "dataset_estimation": comparison_with_dataset_estimation(
            reference,
            estimation,
            bootstrap_samples=config.bootstrap_samples,
            seed=config.bootstrap_seed,
        ),
    }

    coverage_values = [row["coverage"] for row in clip_rows]
    worst = sorted(
        usable,
        key=lambda row: abs(row["estimate_steps_min"] - row["reference_steps_min"]),
        reverse=True,
    )[:10]
    return {
        "config": {
            "preprocess": asdict(config.preprocess),
            "events": asdict(config.events),
            "trim_missing_edges": config.trim_missing_edges,
            "clip_aggregation": config.clip_aggregation,
            "bootstrap_samples": config.bootstrap_samples,
            "bootstrap_seed": config.bootstrap_seed,
        },
        "n_clips": len(clips),
        "n_clip_errors": len(errors),
        "n_participants": len({clip.participant_id for clip in clips}),
        "n_participant_speed": len(participant_speed),
        "n_usable_participant_speed": len(usable),
        "clip_errors": list(errors),
        "clip_results": [asdict(clip) for clip in clips],
        "participant_speed": participant_speed,
        "coverage": {
            "n_with_reference": len(clip_rows),
            "mean": float(np.mean(coverage_values)) if coverage_values else None,
            "median": float(np.median(coverage_values)) if coverage_values else None,
            "min": float(np.min(coverage_values)) if coverage_values else None,
            "max": float(np.max(coverage_values)) if coverage_values else None,
            "n_zero_accepted": int(sum(1 for row in clip_rows if row["n_accepted"] == 0)),
            "n_all_accepted": int(sum(1 for row in clip_rows if row["n_accepted"] == row["n_clips"])),
        },
        "metrics": metrics,
        "worst_participants": worst,
        "gate": {
            "S3": "not_estimable",
            "reason": (
                "S3 compares P2 with the best single model and Median3. "
                "Health&Gait releases AlphaPose JSON only and no source video, "
                "so OpenPose/Detectron2 could not be produced and P2/Median3 "
                "were not transported. This is an AlphaPose-only cadence "
                "validation, not a multi-model external transport."
            ),
        },
    }


def _usable(row: dict[str, Any]) -> bool:
    return (
        row.get("reference_steps_min") is not None
        and row.get("estimate_steps_min") is not None
    )


def _age_band(age: Any) -> str | None:
    if age is None or (isinstance(age, float) and math.isnan(age)):
        return None
    value = float(age)
    for label, low, high in AGE_BANDS:
        if low <= value < high:
            return label
    return None


def _empty_agreement() -> dict[str, Any]:
    return {
        "n": 0,
        "mae_steps_min": None,
        "rmse_steps_min": None,
        "bias_steps_min": None,
        "sd_diff_steps_min": None,
        "loa_low_steps_min": None,
        "loa_high_steps_min": None,
        "pearson_r": None,
        "spearman_r": None,
        "mae_ci_low": None,
        "mae_ci_high": None,
        "pearson_ci_low": None,
        "pearson_ci_high": None,
        "mean_reference_steps_min": None,
        "mean_predicted_steps_min": None,
    }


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
    statistic: Any,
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


def jsonable(value: Any) -> Any:
    """Convert numpy scalars, arrays, and NaN/inf into strict JSON values."""

    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value
