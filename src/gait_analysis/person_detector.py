"""人物偵測器（YOLOX）：影像進，每個人的外框出。

模型檔內建「去除重疊外框」。這一步在顯示卡上很慢，所以把模型從這裡切成兩段：前段在指定的
裝置執行，後段固定在 CPU 執行。切開不改變任何運算；實測找到的人相同，關節點最大差 0.00003 像素。
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from .errors import StageError

_OVERLAP_STEP = "NonMaxSuppression"


class PersonDetector:
    """建立時載入一次。兩個姿態模型共用時，同一格影像只找一次人。"""

    def __init__(
        self, model_path: Path, input_size_px: tuple[int, int], *, min_score: float, device: str
    ) -> None:
        import onnxruntime
        from rtmlib import YOLOX

        front, back = _split_at_overlap_step(model_path)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "front.onnx"
            path.write_bytes(front)
            self._front = YOLOX(
                str(path), model_input_size=input_size_px, backend="onnxruntime", device=device
            )
        self._back = onnxruntime.InferenceSession(back, providers=["CPUExecutionProvider"])
        self._min_score = min_score
        self._last: tuple[np.ndarray, np.ndarray] | None = None
        self.session = self._front.session

    def boxes(self, image: np.ndarray) -> np.ndarray:
        """影像（BGR）中分數夠高的外框 (人, 4)，單位是影像像素。影像之後不得就地修改。"""

        if self._last is not None and self._last[0] is image:
            return self._last[1]
        # rtmlib 的分數門檻寫死，所以只用它的前處理，自己篩選。
        tensor, ratio = self._front.preprocess(image)
        names = [output.name for output in self.session.get_outputs()]
        found = self._back.run(None, dict(zip(names, self._front.inference(tensor), strict=True)))[
            0
        ][0]
        boxes = found[found[:, 4] >= self._min_score, :4] / ratio
        self._last = (image, boxes)
        return boxes


def _split_at_overlap_step(model_path: Path) -> tuple[bytes, bytes]:
    """（去除重疊之前, 從這一步開始）的模型。"""

    import onnx
    from onnx.utils import Extractor

    # 切開處的張量需要已知的型別，模型檔不一定有寫。
    model = onnx.shape_inference.infer_shapes(onnx.load(model_path))
    graph = model.graph
    later: set[str] = set()
    for node in graph.node:
        if node.op_type == _OVERLAP_STEP or later & set(node.input):
            later |= set(node.output)
    if not later:
        raise StageError("pose", f"the detector has no {_OVERLAP_STEP} step")
    # 後段讀到的張量中，由前段算出來的才需要傳遞；常數兩段各自保留。
    computed = {
        name
        for node in graph.node
        if node.op_type != "Constant" and not later & set(node.output)
        for name in node.output
    }
    passed = list(
        dict.fromkeys(
            name
            for node in graph.node
            if later & set(node.output)
            for name in node.input
            if name in computed
        )
    )
    cut = Extractor(model)
    front = cut.extract_model([graph.input[0].name], passed)
    back = cut.extract_model(passed, [output.name for output in graph.output])
    return front.SerializeToString(), back.SerializeToString()
