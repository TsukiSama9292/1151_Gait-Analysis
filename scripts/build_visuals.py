"""Backward-compatible shim; logic lives in gait_analysis.cli.visuals."""

from gait_analysis.cli.visuals import *  # noqa: F401,F403
from gait_analysis.cli.visuals import main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
