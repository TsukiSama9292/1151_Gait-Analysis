"""Backward-compatible shim; logic lives in gait_analysis.cli.preprocess."""

from gait_analysis.cli.preprocess import main

if __name__ == "__main__":
    raise SystemExit(main())
