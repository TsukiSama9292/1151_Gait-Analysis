"""Backward-compatible shim; logic lives in gait_analysis.cli.pipeline_parity."""

from gait_analysis.cli.pipeline_parity import *  # noqa: F401,F403
from gait_analysis.cli.pipeline_parity import main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
