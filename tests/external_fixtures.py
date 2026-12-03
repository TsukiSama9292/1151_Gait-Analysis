"""Synthetic external-dataset fixtures for the fail-closed harness tests.

The multi-model fixture is deliberately simple enough to hand-calculate:

* every participant has one ``easy`` clip (all three models at reference + 1)
  and one ``hard`` clip (reference + 1, + 2, + 4);
* only the cross-model deviation changes with clip difficulty, so the fitted
  reliability ranking must put every hard clip above every easy clip;
* the fused cadence is the middle cadence of the hard clip (reference + 2), and
  the easy clip is reference + 1.

The common-mode signals vary across clips but never put a clip in the worst
quartile of two signals at once, so every clip stays eligible for coverage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

from gait_analysis.errors import StageError
from gait_analysis.external import (
    ExternalClip,
    ExternalDataset,
    ExternalJointTrack,
    ExternalPoseTrack,
)

PARTICIPANTS = tuple(f"P{index:02d}" for index in range(10))
MODELS = ("A", "B", "C")
N_FRAMES = 12
ACF_N_FRAMES = 120
ACF_PERIOD_S = 1.0
ACF_RIGHT_PHASE_S = 0.2
ACF_LEFT_AMPLITUDE = 10.0
FPS = 30.0
VIEW = "sagittal"
JOINTS = ("LHip", "RHip", "LKnee", "RKnee", "LAnkle", "RAnkle")
BASE_XY = {
    "LHip": (0.0, 0.0),
    "RHip": (10.0, 0.0),
    "LKnee": (0.0, 10.0),
    "RKnee": (10.0, 10.0),
    "LAnkle": (0.0, 20.0),
    "RAnkle": (10.0, 20.0),
}


def _track(
    model: str,
    cadence: float,
    *,
    jitter_amplitude: float,
    occlusion_frames: int,
) -> ExternalPoseTrack:
    timestamps = tuple(index / FPS for index in range(N_FRAMES))
    joints: dict[str, ExternalJointTrack] = {}
    for joint in JOINTS:
        base_x, base_y = BASE_XY[joint]
        x_values: list[float] = []
        y_values: list[float] = []
        confidence: list[float] = []
        for frame, time_s in enumerate(timestamps):
            offset = jitter_amplitude * math.sin(2.0 * math.pi * time_s)
            x_values.append(base_x + offset)
            y_values.append(base_y)
            low = joint == "LKnee" and frame < occlusion_frames
            confidence.append(0.0 if low else 0.9)
        joints[joint] = ExternalJointTrack(
            x_px=tuple(x_values),
            y_px=tuple(y_values),
            confidence=tuple(confidence),
        )
    return ExternalPoseTrack(
        model=model,
        cadence_steps_min=cadence,
        timestamps_s=timestamps,
        joints=joints,
        acf_peak=0.5,
    )


def _periodic_track(
    model: str,
    cadence: float,
    *,
    jitter_amplitude: float,
    occlusion_frames: int,
    right_amplitude: float,
) -> ExternalPoseTrack:
    """A long-enough ankle signal for the raw-coordinate ACF fallback.

    Both ankles oscillate once per second inside the frozen ``(0.4, 2.0)`` s lag
    window. The right amplitude can be zeroed so the per-side ``min`` reduction
    has a hand-checkable answer.
    """

    timestamps = tuple(index / FPS for index in range(ACF_N_FRAMES))
    joints: dict[str, ExternalJointTrack] = {}
    for joint in JOINTS:
        base_x, base_y = BASE_XY[joint]
        x_values: list[float] = []
        y_values: list[float] = []
        confidence: list[float] = []
        for frame, time_s in enumerate(timestamps):
            offset = jitter_amplitude * math.sin(2.0 * math.pi * time_s)
            x_values.append(base_x + offset)
            if joint == "LAnkle":
                y_values.append(base_y + ACF_LEFT_AMPLITUDE * math.sin(2.0 * math.pi * time_s))
            elif joint == "RAnkle":
                y_values.append(
                    base_y
                    + right_amplitude
                    * math.sin(2.0 * math.pi * (time_s - ACF_RIGHT_PHASE_S) / ACF_PERIOD_S)
                )
            else:
                y_values.append(base_y)
            low = joint == "LKnee" and frame < occlusion_frames
            confidence.append(0.0 if low else 0.9)
        joints[joint] = ExternalJointTrack(
            x_px=tuple(x_values),
            y_px=tuple(y_values),
            confidence=tuple(confidence),
        )
    return ExternalPoseTrack(
        model=model,
        cadence_steps_min=cadence,
        timestamps_s=timestamps,
        joints=joints,
        acf_peak=None,
    )


def _clip(
    participant_index: int,
    trial: int,
    *,
    kind: str,
    models: tuple[str, ...] = MODELS,
    cadence_offset: float = 0.0,
) -> ExternalClip:
    participant_id = f"P{participant_index:02d}"
    reference = 100.0 + participant_index
    # Keep every non-cadence feature identical across a participant's clips so
    # the easy/hard contrast is driven only by cross-model deviation.
    pattern = participant_index % 5
    occlusion_frames = pattern
    jitter_amplitude = 0.1 * (4 - pattern)
    offsets = (1.0, 1.0, 1.0) if kind == "easy" else (1.0, 2.0, 4.0)
    tracks = tuple(
        _track(
            model,
            reference + offsets[index % 3] + cadence_offset,
            jitter_amplitude=jitter_amplitude,
            occlusion_frames=occlusion_frames,
        )
        for index, model in enumerate(models)
    )
    clip_key = f"{participant_id}|{kind}|{trial}"
    return ExternalClip(
        clip_id=f"{clip_key}.mp4",
        clip_key=clip_key,
        participant_id=participant_id,
        reference_cadence_steps_min=reference,
        fps=FPS,
        view=VIEW,
        models=tracks,
    )


def _acf_clip(participant_index: int, trial: int, *, kind: str) -> ExternalClip:
    participant_id = f"P{participant_index:02d}"
    reference = 100.0 + participant_index
    pattern = participant_index % 5
    occlusion_frames = pattern
    jitter_amplitude = 0.1 * (4 - pattern)
    offsets = (1.0, 1.0, 1.0) if kind == "easy" else (1.0, 2.0, 4.0)
    right_amplitude = 0.0 if participant_index == 0 else 2.0
    tracks = tuple(
        _periodic_track(
            model,
            reference + offsets[index % 3],
            jitter_amplitude=jitter_amplitude,
            occlusion_frames=occlusion_frames,
            right_amplitude=right_amplitude,
        )
        for index, model in enumerate(MODELS)
    )
    clip_key = f"{participant_id}|{kind}|{trial}"
    return ExternalClip(
        clip_id=f"{clip_key}.mp4",
        clip_key=clip_key,
        participant_id=participant_id,
        reference_cadence_steps_min=reference,
        fps=FPS,
        view=VIEW,
        models=tracks,
    )


def make_synthetic_dataset() -> ExternalDataset:
    clips: list[ExternalClip] = []
    for participant_index in range(len(PARTICIPANTS)):
        clips.append(_clip(participant_index, 1, kind="easy"))
        clips.append(_clip(participant_index, 2, kind="hard"))
    return ExternalDataset(
        dataset_id="SYNTHETIC_EXTERNAL",
        reference_system="synthetic_reference",
        clips=tuple(clips),
        adapter_name="tests.external_fixtures:SyntheticAdapter",
        is_synthetic=True,
        metadata={"hand_calculated": True},
    )


def make_single_model_dataset() -> ExternalDataset:
    clips: list[ExternalClip] = []
    for participant_index in range(len(PARTICIPANTS)):
        clips.append(_clip(participant_index, 1, kind="easy", models=("A",)))
        clips.append(_clip(participant_index, 2, kind="hard", models=("A",)))
    return ExternalDataset(
        dataset_id="SYNTHETIC_SINGLE_MODEL",
        reference_system="synthetic_reference",
        clips=tuple(clips),
        adapter_name="tests.external_fixtures:SingleModelAdapter",
        is_synthetic=True,
    )


def make_source_video_dataset() -> ExternalDataset:
    clips = tuple(
        ExternalClip(
            clip_id=f"P{index:02d}-video.mp4",
            clip_key=f"P{index:02d}|video|1",
            participant_id=f"P{index:02d}",
            reference_cadence_steps_min=100.0 + index,
            fps=FPS,
            view=VIEW,
            models=(),
            source_video=f"P{index:02d}-video.mp4",
        )
        for index in range(len(PARTICIPANTS))
    )
    return ExternalDataset(
        dataset_id="SYNTHETIC_SOURCE_VIDEO",
        reference_system="synthetic_reference",
        clips=clips,
        adapter_name="tests.external_fixtures:SourceVideoAdapter",
        is_synthetic=True,
    )


def make_all_models_wrong_dataset() -> ExternalDataset:
    """Every model is wrong by 10 steps/min, so the gate is falsely confident."""

    clips: list[ExternalClip] = []
    for participant_index in range(len(PARTICIPANTS)):
        for trial, kind in ((1, "easy"), (2, "hard")):
            clips.append(
                _clip(
                    participant_index,
                    trial,
                    kind=kind,
                    models=("A", "B"),
                    cadence_offset=10.0,
                )
            )
    return ExternalDataset(
        dataset_id="SYNTHETIC_ALL_WRONG",
        reference_system="synthetic_reference",
        clips=tuple(clips),
        adapter_name="tests.external_fixtures:AllWrongAdapter",
        is_synthetic=True,
    )


def make_mixed_model_dataset() -> ExternalDataset:
    """One clip has a single model; the whole run must fail closed."""

    base = make_synthetic_dataset()
    clips = list(base.clips)
    clips[3] = _clip(1, 2, kind="hard", models=("A",))
    return ExternalDataset(
        dataset_id="SYNTHETIC_MIXED_MODELS",
        reference_system="synthetic_reference",
        clips=tuple(clips),
        adapter_name="tests.external_fixtures:MixedModelAdapter",
        is_synthetic=True,
    )


def make_median_dataset() -> ExternalDataset:
    """P00 has three easy clips whose mean and median disagree.

    Fused estimates are reference + 6, + 0, and + 1.5. The participant-level
    median is reference + 1.5 (MAE 1.5); a clip-level mean would give MAE 2.5.
    """

    clips: list[ExternalClip] = [
        _clip(0, 1, kind="easy", cadence_offset=5.0),
        _clip(0, 2, kind="easy", cadence_offset=-1.0),
        _clip(0, 3, kind="easy", cadence_offset=0.5),
    ]
    for participant_index in range(1, len(PARTICIPANTS)):
        clips.append(_clip(participant_index, 1, kind="easy"))
        clips.append(_clip(participant_index, 2, kind="hard"))
    return ExternalDataset(
        dataset_id="SYNTHETIC_MEDIAN",
        reference_system="synthetic_reference",
        clips=tuple(clips),
        adapter_name="tests.external_fixtures:MedianAdapter",
        is_synthetic=True,
    )


def make_primary_vs_retained_dataset() -> ExternalDataset:
    """One participant has three clips but only one is retained.

    ``P00`` keeps its easy clip and has two hard clips with extreme cross-model
    disagreement. The shared retained set still reaches the 80% target, but
    ``P00`` is retained on 1/3 clips and is excluded from the primary set, so
    ``primary_clip_keys`` is smaller than ``retained_clip_keys``.
    """

    clips: list[ExternalClip] = [_clip(0, 1, kind="easy")]
    for trial, offsets in ((2, (1.0, 30.0, 60.0)), (3, (1.0, 40.0, 80.0))):
        base = _clip(0, trial, kind="hard")
        tracks = tuple(
            replace(track, cadence_steps_min=100.0 + offset)
            for track, offset in zip(base.models, offsets, strict=True)
        )
        clips.append(replace(base, models=tracks))
    for participant_index in range(1, len(PARTICIPANTS)):
        clips.append(_clip(participant_index, 1, kind="easy"))
        clips.append(_clip(participant_index, 2, kind="hard"))
    return ExternalDataset(
        dataset_id="SYNTHETIC_PRIMARY_VS_RETAINED",
        reference_system="synthetic_reference",
        clips=tuple(clips),
        adapter_name="tests.external_fixtures:PrimaryVsRetainedAdapter",
        is_synthetic=True,
    )


def make_acf_fallback_dataset() -> ExternalDataset:
    """The same cadence structure with raw periodic ankle signals and no ACF peak.

    ``P00`` has a flat right ankle, so its per-side ``min`` reduction is exactly
    zero while every other participant keeps a periodic peak near one.
    """

    clips: list[ExternalClip] = []
    for participant_index in range(len(PARTICIPANTS)):
        clips.append(_acf_clip(participant_index, 1, kind="easy"))
        clips.append(_acf_clip(participant_index, 2, kind="hard"))
    return ExternalDataset(
        dataset_id="SYNTHETIC_ACF_FALLBACK",
        reference_system="synthetic_reference",
        clips=tuple(clips),
        adapter_name="tests.external_fixtures:AcfFallbackAdapter",
        is_synthetic=True,
    )


class SourceVideoRunner:
    """Turn a source-video clip into two model tracks for the harness tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def run(self, clip: ExternalClip) -> tuple[ExternalPoseTrack, ...]:
        self.calls.append(clip.clip_key)
        participant_index = int(clip.participant_id.removeprefix("P"))
        pattern = participant_index % 5
        return tuple(
            _track(
                model,
                clip.reference_cadence_steps_min + 1.0,
                jitter_amplitude=0.1 * (4 - pattern),
                occlusion_frames=pattern,
            )
            for model in ("A", "B")
        )


def make_source_video_dataset_with_runner() -> ExternalDataset:
    return replace(
        make_source_video_dataset(),
        dataset_id="SYNTHETIC_SOURCE_VIDEO_WITH_RUNNER",
        pose_runner=SourceVideoRunner(),
        adapter_name="tests.external_fixtures:SourceVideoRunnerAdapter",
    )


def make_real_shaped_dataset() -> ExternalDataset:
    """A non-synthetic dataset used only to exercise the CLI routing rules.

    The pose values are the synthetic fixture values. This dataset exists to
    test canonical versus failed output routing; it is never a reported result.
    """

    return replace(
        make_synthetic_dataset(),
        dataset_id="REAL_SHAPED_FIXTURE",
        adapter_name="tests.external_fixtures:RealShapedAdapter",
        is_synthetic=False,
    )


def make_real_single_model_dataset() -> ExternalDataset:
    """A real-shaped dataset that must never overwrite the canonical output."""

    base = make_real_shaped_dataset()
    return replace(
        base,
        dataset_id="REAL_SINGLE_MODEL_FIXTURE",
        clips=tuple(replace(clip, models=clip.models[:1]) for clip in base.clips),
        adapter_name="tests.external_fixtures:RealSingleModelAdapter",
    )


def make_real_acf_fallback_dataset() -> ExternalDataset:
    """A clean real-shaped run that must stay non-canonical because of the fallback."""

    return replace(
        make_acf_fallback_dataset(),
        dataset_id="REAL_ACF_FALLBACK_FIXTURE",
        adapter_name="tests.external_fixtures:RealAcfFallbackAdapter",
        is_synthetic=False,
    )


def make_uniform_common_mode_dataset() -> ExternalDataset:
    """Five participants whose training folds have no common-mode variation."""

    base = make_synthetic_dataset()
    template = base.clips[0].models
    clips = tuple(
        replace(
            base.clips[index],
            clip_id=f"U{index:02d}.mp4",
            clip_key=f"U{index:02d}|uniform|1",
            participant_id=f"U{index:02d}",
            models=tuple(replace(track, cadence_steps_min=101.0) for track in template),
        )
        for index in range(5)
    )
    return replace(
        base,
        dataset_id="SYNTHETIC_UNIFORM_COMMON_MODE",
        clips=clips,
        adapter_name="tests.external_fixtures:UniformCommonModeAdapter",
    )


@dataclass(frozen=True)
class FixtureAdapter:
    dataset: ExternalDataset

    def load(self) -> ExternalDataset:
        return self.dataset

    def source_paths(self) -> tuple[Path, ...]:
        return (Path(__file__).resolve(),)


class FailingLoadAdapter:
    """Adapter used to exercise the CLI's typed load failure path."""

    def load(self) -> ExternalDataset:
        raise StageError("transport", "adapter could not be loaded")

    def source_paths(self) -> tuple[Path, ...]:
        return ()


SYNTHETIC_ADAPTER = FixtureAdapter(make_synthetic_dataset())
SINGLE_MODEL_ADAPTER = FixtureAdapter(make_single_model_dataset())
SOURCE_VIDEO_ADAPTER = FixtureAdapter(make_source_video_dataset())
ALL_WRONG_ADAPTER = FixtureAdapter(make_all_models_wrong_dataset())
MIXED_MODEL_ADAPTER = FixtureAdapter(make_mixed_model_dataset())
MEDIAN_ADAPTER = FixtureAdapter(make_median_dataset())
PRIMARY_VS_RETAINED_ADAPTER = FixtureAdapter(make_primary_vs_retained_dataset())
ACF_FALLBACK_ADAPTER = FixtureAdapter(make_acf_fallback_dataset())
SOURCE_VIDEO_RUNNER_ADAPTER = FixtureAdapter(make_source_video_dataset_with_runner())
REAL_SHAPED_ADAPTER = FixtureAdapter(make_real_shaped_dataset())
REAL_SINGLE_MODEL_ADAPTER = FixtureAdapter(make_real_single_model_dataset())
REAL_ACF_FALLBACK_ADAPTER = FixtureAdapter(make_real_acf_fallback_dataset())
UNIFORM_COMMON_MODE_ADAPTER = FixtureAdapter(make_uniform_common_mode_dataset())
FAILING_LOAD_ADAPTER = FailingLoadAdapter()
