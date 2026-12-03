"""Shared numeric validators for typed model boundaries.

Stage models reject non-finite or out-of-range measurements with ``ValueError``
so a caller can translate them into its own ``StageError``. Keeping the checks
in one module stops neighbouring stages from drifting on what "valid" means.
"""

from __future__ import annotations

import math


def require_finite(name: str, value: float) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def require_non_negative_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")


def require_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
