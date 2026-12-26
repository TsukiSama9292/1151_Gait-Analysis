"""動作目標權重與訓練步數：檢查選擇規則與可比較性。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gait_analysis import cli
from gait_analysis.restoration_choice import choose_training_steps


def evaluation(weight: float, motion_px: float, psnr_db: float) -> dict:
    change = {"dis_all_px": {"mean": motion_px}, "brightness_aligned_psnr_db": {"mean": psnr_db}}
    return {
        "git_dirty": False,
        "primary_metric": "dis_all_px",
        "training_steps": 100,
        "ablation_run_ids": ["ablation"],
        "video_fingerprints": {"220": "aa"},
        "motion_weight": weight,
        "comparisons": {"full_minus_no_motion": {"six_conditions": change}},
    }


def choose(tmp_path: Path, runs: list[dict]) -> float:
    paths = []
    for index, run in enumerate(runs):
        paths.append(tmp_path / f"{index}.json")
        paths[-1].write_text(json.dumps(run))
    out = tmp_path / "out.json"
    argv = ["choose-motion-weight", "--evaluations", *map(str, paths), "--out", str(out)]
    assert cli.main(argv) == 0
    return json.loads(out.read_text(encoding="utf-8"))["motion_weight"]


def test_best_motion_wins_among_weights_that_keep_the_picture(tmp_path: Path) -> None:
    # 0.1 的動作最好，但 PSNR 降了 0.5 dB，超過允許的 0.2 dB。
    runs = [
        evaluation(0.003, -0.01, 0.0),
        evaluation(0.01, -0.05, -0.1),
        evaluation(0.03, -0.04, -0.15),
        evaluation(0.1, -0.20, -0.5),
    ]
    assert choose(tmp_path, runs) == 0.01


def test_smallest_weight_when_all_harm_the_picture(tmp_path: Path) -> None:
    assert choose(tmp_path, [evaluation(0.1, -0.2, -0.9), evaluation(0.03, -0.1, -0.4)]) == 0.03


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("git_dirty", True),
        ("training_steps", 50),
        ("ablation_run_ids", ["x"]),
        ("motion_weight", 0.01),
    ],
)
def test_evaluations_that_differ_in_other_ways_are_refused(
    tmp_path: Path, field: str, value: object
) -> None:
    runs = [evaluation(0.01, -0.05, 0.0), evaluation(0.03, -0.06, 0.0) | {field: value}]
    with pytest.raises(SystemExit):
        choose(tmp_path, runs)


@pytest.mark.parametrize(("gain_db", "steps"), [(0.19, 30_000), (0.2, 100_000), (-1.0, 30_000)])
def test_more_training_only_when_the_picture_clearly_improves(gain_db: float, steps: int) -> None:
    assert choose_training_steps(gain_db) == steps
