"""Backward-compatible shim; logic lives in gait_analysis.cli.stress_pose."""

from gait_analysis.cli.stress_pose import *  # noqa: F401,F403
from gait_analysis.cli.stress_pose import main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
