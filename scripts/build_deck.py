"""Backward-compatible shim; logic lives in gait_analysis.cli.deck."""

from gait_analysis.cli.deck import *  # noqa: F401,F403
from gait_analysis.cli.deck import main  # noqa: F401

if __name__ == "__main__":
    raise SystemExit(main())
