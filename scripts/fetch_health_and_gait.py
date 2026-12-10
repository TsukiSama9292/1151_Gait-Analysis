"""Backward-compatible shim; logic lives in gait_analysis.cli.fetch_health_and_gait."""

from gait_analysis.cli.fetch_health_and_gait import *  # noqa: F401,F403
from gait_analysis.cli.fetch_health_and_gait import main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
