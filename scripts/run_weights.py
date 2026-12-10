"""Backward-compatible shim; logic lives in gait_analysis.cli.weights."""

from gait_analysis.cli.weights import *  # noqa: F401,F403
from gait_analysis.cli.weights import main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
