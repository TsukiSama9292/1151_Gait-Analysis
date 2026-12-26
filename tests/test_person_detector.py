"""人物偵測器拆成兩段執行；用手寫的小模型，正確的框由手算得知。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

onnx = pytest.importorskip("onnx", reason="需要姿態套件：uv run --group vision --group pose pytest")
pytest.importorskip("rtmlib", reason="需要姿態套件：uv run --group vision --group pose pytest")

from onnx import TensorProto, helper, numpy_helper  # noqa: E402

from gait_analysis.person_detector import PersonDetector  # noqa: E402

BOXES = np.array([[[0, 0, 10, 10], [0, 0, 10, 9], [30, 30, 40, 40], [50, 50, 60, 60]]], np.float32)
SCORES = np.array([[[0.9, 0.8, 0.7, 0.2]]], np.float32)


@pytest.fixture
def model_path(tmp_path: Path) -> Path:
    """框的位置乘上影像最亮的像素；重疊超過一半時只留分數最高的框。"""

    constants = {
        "fixed_boxes": BOXES,
        "scores": SCORES,
        "limit": np.array([10], np.int64),
        "overlap": np.array([0.5], np.float32),
        "low": np.array([0.01], np.float32),
        "column": np.array(2, np.int64),
    }
    nodes = [
        helper.make_node("Constant", [], ["one"], value_float=1.0),
        helper.make_node("ReduceMax", ["input"], ["brightest"], keepdims=0),
        helper.make_node("Mul", ["fixed_boxes", "brightest"], ["boxes"]),
        helper.make_node("Mul", ["scores", "one"], ["moving_scores"]),
        helper.make_node(
            "NonMaxSuppression", ["boxes", "moving_scores", "limit", "overlap", "low"], ["kept"]
        ),
        helper.make_node("Gather", ["kept", "column"], ["index"], axis=1),
        helper.make_node("Gather", ["boxes", "index"], ["kept_boxes"], axis=1),
        helper.make_node("Transpose", ["moving_scores"], ["tall_scores"], perm=[0, 2, 1]),
        helper.make_node("Gather", ["tall_scores", "index"], ["kept_scores"], axis=1),
        helper.make_node("Concat", ["kept_boxes", "kept_scores"], ["dets"], axis=2),
    ]
    graph = helper.make_graph(
        nodes,
        "toy",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 64, 64])],
        [helper.make_tensor_value_info("dets", TensorProto.FLOAT, [1, None, 5])],
        [numpy_helper.from_array(value, name) for name, value in constants.items()],
    )
    path = tmp_path / "toy.onnx"
    onnx.save(
        helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path
    )
    return path


def picture(value: int) -> np.ndarray:
    return np.full((128, 128, 3), value, dtype=np.uint8)


def test_overlapping_and_unlikely_boxes_are_removed(model_path: Path) -> None:
    detector = PersonDetector(model_path, (64, 64), min_score=0.3, device="cpu")

    # 影像邊長是模型輸入的兩倍，最亮的像素是 3，所以框放大 6 倍。
    boxes = detector.boxes(picture(3))

    # 第二個框和第一個重疊 90%，第四個分數只有 0.2。
    assert boxes == pytest.approx(np.array([[0, 0, 60, 60], [180, 180, 240, 240]]))


def test_overlap_step_is_not_part_of_the_first_half(model_path: Path) -> None:
    detector = PersonDetector(model_path, (64, 64), min_score=0.3, device="cpu")

    # 交給後段的是去除重疊之前的框與分數，不是最後的結果。
    passed = [output.name for output in detector.session.get_outputs()]
    assert sorted(passed) == ["boxes", "moving_scores", "tall_scores"]


def test_the_same_frame_is_only_searched_once(model_path: Path) -> None:
    detector = PersonDetector(model_path, (64, 64), min_score=0.3, device="cpu")
    frame = picture(1)

    first = detector.boxes(frame)

    assert detector.boxes(frame) is first
    assert detector.boxes(picture(2))[1] == pytest.approx([120, 120, 160, 160])
