"""Vision-based gait analysis for older adults."""

from .errors import PoseValidationError, StageError
from .manifest import RunManifest, config_hash, new_run_manifest, sha256_file
from .pose import AnkleTrack, IngestConfig, PoseSequence, load_pose_csv
from .preprocessing import (
    PreprocessConfig,
    PreprocessedSignal,
    SignalFeatures,
    preprocess,
)

__version__ = "0.1.0"

__all__ = [
    "AnkleTrack",
    "IngestConfig",
    "PoseSequence",
    "PoseValidationError",
    "PreprocessConfig",
    "PreprocessedSignal",
    "RunManifest",
    "SignalFeatures",
    "StageError",
    "config_hash",
    "load_pose_csv",
    "new_run_manifest",
    "preprocess",
    "sha256_file",
]
