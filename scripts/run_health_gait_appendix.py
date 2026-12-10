"""Backward-compatible shim; logic lives in gait_analysis.cli.health_gait_appendix."""

from gait_analysis.cli.health_gait_appendix import *  # noqa: F401,F403
from gait_analysis.cli.health_gait_appendix import main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
