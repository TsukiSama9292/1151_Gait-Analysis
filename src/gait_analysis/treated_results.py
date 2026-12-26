"""讀取 ``treated-clips`` 的結果，換成可以比較的步頻估計，並確認各份結果能互相比較。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any

from .conditions import CONDITIONS, NETWORK, NEW_POSE_MODELS, NO_RESTORATION
from .model_comparison import ClipEstimate
from .pose_cadence import REASON_NOT_ALIGNED


@dataclass(frozen=True)
class TreatedRun:
    """一種條件、一種修復的結果；每個模型對報告分析的每趟走路各有一筆。

    ``restored_as`` 是修復方法針對的劣化，``restoration_source`` 是決定修復方法的那次執行；
    沒有修復時都是 None。``quality`` 是各趟走路的平均影像品質，和原始影片比較，並附上資料量。
    """

    condition: str
    restoration: str
    restored_as: str | None
    restoration_source: str | None
    restoration_config: Mapping[str, Any] | None
    run_id: str
    git_dirty: bool
    alignment_run_id: str
    measurement: Mapping[str, Any]
    not_aligned: tuple[str, ...]
    pose: Mapping[str, tuple[ClipEstimate, ...]]
    flow: tuple[ClipEstimate, ...]
    quality: Mapping[str, float | None]

    @property
    def label(self) -> str:
        parts = (self.condition, self.restoration, self.restored_as)
        return "/".join(part for part in parts if part)


def load_treated_run(path: Path, references: Mapping[str, float]) -> TreatedRun:
    """走路或姿態模型不齊全時丟出 ``ValueError``。"""

    run = json.loads(path.read_text(encoding="utf-8"))
    rows = {row["clip_key"]: row for row in run["clips"]}
    if len(rows) != len(run["clips"]) or rows.keys() | set(run["not_aligned"]) != set(references):
        raise ValueError(f"{run['condition']} 的走路和參考步頻不一致")
    if any(row["pose"].keys() != set(NEW_POSE_MODELS) for row in rows.values()):
        raise ValueError(f"{run['condition']} 缺少姿態模型")
    return TreatedRun(
        condition=run["condition"],
        restoration=run.get("restoration", NO_RESTORATION),
        restored_as=run.get("restored_as"),
        restoration_source=run.get("restoration_source"),
        restoration_config=run.get("restoration_config"),
        run_id=run["run_id"],
        git_dirty=run["git_dirty"],
        alignment_run_id=run["alignment_run_id"],
        measurement=run["measurement"],
        not_aligned=tuple(run["not_aligned"]),
        pose={
            model: _estimates(model, {k: row["pose"][model] for k, row in rows.items()}, references)
            for model in NEW_POSE_MODELS
        },
        flow=_estimates("flow", {k: row["flow"] for k, row in rows.items()}, references),
        quality=_mean_quality(list(rows.values())),
    )


def why_incomparable(runs: Sequence[TreatedRun]) -> str | None:
    """所有結果必須以相同方式量相同的走路；回傳不符合的原因。"""

    if any(run.git_dirty for run in runs):
        return "有結果來自尚未提交的程式碼"
    if len({run.label for run in runs}) != len(runs):
        return "同一種條件與修復有兩份結果"
    for name in ("alignment_run_id", "measurement", "not_aligned"):
        if any(getattr(run, name) != getattr(runs[0], name) for run in runs):
            return f"各份結果的 {name} 不同，不能比較"
    sources: dict[str, str | None] = {}
    for run in runs:
        if sources.setdefault(run.restoration, run.restoration_source) != run.restoration_source:
            return f"{run.restoration} 的結果用了不同的修復設定"
    networks = [run.restoration_config or {} for run in runs if run.restoration.startswith(NETWORK)]
    # 自有網路之間只能差動作目標與種子；有動作目標的版本，權重也要相同。
    if len({(own.get("steps"), own.get("other_settings_sha256")) for own in networks}) > 1:
        return "自有網路的訓練設定不同，不能比較"
    if len({own.get("motion_weight") for own in networks if own.get("motion_weight")}) > 1:
        return "自有網路的動作目標權重不同，不能比較"
    return None


def load_untreated_runs(
    paths: Sequence[Path], references: Mapping[str, float]
) -> dict[str, TreatedRun]:
    """沒有修復的七種條件各一份；不齊全或不能互相比較時丟出 ``ValueError``。"""

    loaded = [load_treated_run(path, references) for path in paths]
    runs = {run.condition: run for run in loaded}
    if len(loaded) != len(CONDITIONS) or runs.keys() != set(CONDITIONS):
        raise ValueError("需要原始影片和六種劣化各一份結果")
    if any(run.restoration != NO_RESTORATION for run in loaded):
        raise ValueError("只能使用沒有修復的結果")
    problem = why_incomparable(loaded)
    if problem:
        raise ValueError(problem)
    return runs


def _mean_quality(rows: Sequence[Mapping[str, Any]]) -> dict[str, float | int | None]:
    """每趟走路權重相同；沒有數值的走路不列入，全部都沒有時為 None。

    和原圖完全相同的影格沒有有限的 PSNR，不列入平均，所以另外附上比例。
    """

    summary: dict[str, float | int | None] = {}
    for region in ("full_frame", "legs"):
        own = [row["quality"][region] for row in rows if row["quality"][region]]
        own = [quality for quality in own if quality["n_frames"]]
        for metric in ("psnr_db", "ssim"):
            values = [quality[metric] for quality in own if quality[metric] is not None]
            summary[f"{region}_{metric}"] = fmean(values) if values else None
        n_frames = sum(quality["n_frames"] for quality in own)
        unchanged = sum(quality["n_unchanged_frames"] for quality in own)
        summary[f"{region}_n_clips"] = len(own)
        summary[f"{region}_identical_frac"] = unchanged / n_frames if n_frames else None
    kept = [row.get("n_frames_not_restored") for row in rows]
    total = sum(row["n_frames"] for row in rows)
    known = total and None not in kept
    summary["not_restored_frac"] = sum(kept) / total if known else None
    return summary


def _estimates(
    arm: str, results: Mapping[str, Mapping[str, Any]], references: Mapping[str, float]
) -> tuple[ClipEstimate, ...]:
    """沒對上影片的走路算被拒絕。"""

    missing = {"cadence_steps_min": None, "reason": REASON_NOT_ALIGNED, "flags": ()}
    rows = {key: results.get(key, missing) for key in sorted(references)}
    return tuple(
        ClipEstimate(arm, key, row["cadence_steps_min"], row["reason"], tuple(row["flags"]))
        for key, row in rows.items()
    )
