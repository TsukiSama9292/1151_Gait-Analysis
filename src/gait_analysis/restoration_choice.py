"""用公開影片挑選每種劣化的傳統修復方法（規格 D7）；不看長者影片，也不看步頻。

規則：每個候選在中、重兩種程度下，先各自對影格取平均，再對兩種程度取平均，得到 PSNR 與 SSIM。
兩個指標各排名次，名次相加最小的當選；同分取 PSNR 較高的。只用 PSNR 會偏向把整體亮度調對的
方法，只用 SSIM 會偏向保留對比的方法，所以兩個都看。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class QualityScore:
    psnr_db: float
    ssim: float


def choose_by_rank(scores: Mapping[str, QualityScore]) -> str:
    """名次由 1 起算；數值相同時名次相同。"""

    if not scores:
        raise ValueError("no candidates to choose from")

    def rank(name: str, metric: str) -> int:
        own = getattr(scores[name], metric)
        return 1 + sum(getattr(other, metric) > own for other in scores.values())

    return min(
        scores,
        key=lambda name: (rank(name, "psnr_db") + rank(name, "ssim"), -scores[name].psnr_db),
    )
