"""Backward-compatible shim; logic lives in gait_analysis.cli.camera_stratified."""

from gait_analysis.cli.camera_stratified import *  # noqa: F401,F403
from gait_analysis.cli.camera_stratified import main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
