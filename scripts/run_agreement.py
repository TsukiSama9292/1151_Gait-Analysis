"""Backward-compatible shim; logic lives in gait_analysis.cli.agreement."""

from gait_analysis.cli.agreement import *  # noqa: F401,F403
from gait_analysis.cli.agreement import main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
