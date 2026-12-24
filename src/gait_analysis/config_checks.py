"""設定值檢查：影像階段共用，拒絕 NaN、無限大與超出範圍的設定。"""

from __future__ import annotations

import math


def require_positive(config: object, *names: str) -> None:
    for name in names:
        value = getattr(config, name)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive number")


def require_open_fraction(config: object, *names: str) -> None:
    for name in names:
        if not 0.0 < getattr(config, name) < 1.0:
            raise ValueError(f"{name} must be within (0, 1)")


def require_odd(config: object, *names: str) -> None:
    for name in names:
        value = getattr(config, name)
        if value < 1 or value % 2 == 0:
            raise ValueError(f"{name} must be a positive odd number")
