"""研究圖表：從結果檔取值，缺少資料時報錯。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from gait_analysis.conditions import DEGRADED_CONDITIONS
from gait_analysis.errors import StageError
from gait_analysis.research_figures import (
    RESTORATION_LABELS,
    crop_lower_middle,
    draw_example_grid,
    draw_loss_changes,
    draw_measurement_flow,
    loss_changes,
    s3_differences,
)


def _comparison() -> dict:
    change = {"mean": -1.0, "low": -2.0, "high": 0.5}
    return {
        "restorations": {
            name: {"loss_change_from_unrestored": change} for name in RESTORATION_LABELS
        },
        "s3": {
            "differences": {
                "network-seed-0_minus_classical": change,
                "network-seed-0_minus_network-no-motion-seed-0": change,
            }
        },
        "results": {
            f"{condition}/{name}{'/' + condition.split('-')[0] if name == 'classical' else ''}": {
                "loss_change_over_pose_models": change
            }
            for condition in DEGRADED_CONDITIONS
            for name in RESTORATION_LABELS
        },
    }


def test_charts_are_written_as_readable_images(tmp_path: Path) -> None:
    draw_measurement_flow(tmp_path / "flow.png")
    draw_loss_changes(_comparison(), tmp_path / "loss.png")
    frame = np.full((90, 160, 3), 128, np.uint8)
    draw_example_grid([("重度雜訊", [frame] * 4)], tmp_path / "examples.png")

    for name in ("flow", "loss", "examples"):
        image = cv2.imread(str(tmp_path / f"{name}.png"))
        assert image is not None
        assert image.shape[1] >= 1000
        assert image.std() > 0


def test_the_chart_shows_each_restoration_against_no_restoration() -> None:
    comparison = _comparison()
    own = {"mean": 3.0, "low": 2.0, "high": 4.0}
    comparison["results"]["dark-severe/classical/dark"]["loss_change_over_pose_models"] = own

    rows = dict(loss_changes(comparison))

    assert list(rows)[0] == "六種平均"
    assert rows["變暗・重"]["classical"] == own
    assert rows["變暗・重"]["network-seed-0"]["mean"] == -1.0
    assert list(s3_differences(comparison)) == ["自有網路\n−傳統方法", "自有網路\n−拿掉動作目標"]


def test_a_missing_result_stops_the_chart(tmp_path: Path) -> None:
    missing = _comparison()
    del missing["results"]["blur-severe/network-seed-0"]
    undecided = _comparison() | {"s3": None}

    for comparison, problem in ((missing, "blur-severe"), (undecided, "S3")):
        with pytest.raises(StageError, match=problem):
            draw_loss_changes(comparison, tmp_path / "loss.png")
    assert not (tmp_path / "loss.png").exists()


def test_the_crop_is_the_lower_middle_of_the_frame() -> None:
    frame = np.zeros((6, 8, 3), np.uint8)
    frame[4:, 2:6] = 255

    assert crop_lower_middle(frame, width=4, height=2).min() == 255
