"""Backward-compatible shim; logic lives in gait_analysis.cli.transport."""

from gait_analysis.cli.transport import *  # noqa: F401,F403
from gait_analysis.cli.transport import main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
