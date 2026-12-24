# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "ultralytics==8.4.254",
#     "torch==2.16.0",
#     "torchvision==0.29.2",
#     "opencv-python==5.1.0.95",
#     "numpy==2.5.5",
# ]
#
# [tool.uv]
# exclude-newer = "2026-12-24T00:00:00Z"
# ///
"""YOLO 姿態模型的獨立行程。

本檔只由 ``gait video-poses --model yolov8|yolo26`` 啟動。Ultralytics 的套件與權重採用
AGPL-3.0，所以不列入本專案的相依套件，兩邊只交換陣列：標準輸入是一張張 BGR 影像，標準
輸出是每張影像的關節點 (人, 17, 3)，最後一維是 x、y、信心。每個陣列先送一行 JSON 形狀，
再送 C 順序的內容；影像是 uint8，關節點是 float32。

影格屬於參與者資料：執行時設為離線，不回傳使用統計，也不在家目錄留下設定。
"""

import json
import os
import sys
import tempfile
from importlib.metadata import version


def main() -> None:
    settings = json.loads(sys.argv[1])
    frames, results = sys.stdin.buffer, os.fdopen(os.dup(1), "wb")
    # 套件的訊息改走標準錯誤，才不會混進結果。
    os.dup2(2, 1)

    with tempfile.TemporaryDirectory() as config_dir:
        os.environ |= {"YOLO_OFFLINE": "true", "YOLO_CONFIG_DIR": config_dir}
        serve(settings, frames, results)


def serve(settings, frames, results) -> None:
    import numpy as np
    import torch
    from ultralytics import YOLO
    from ultralytics import settings as ultralytics_settings

    ultralytics_settings.update({"sync": False})

    if settings["device"] == "cuda" and not torch.cuda.is_available():
        sys.exit("GPU requested but torch cannot use it")
    model = YOLO(settings["weights"])
    names = ("ultralytics", "torch", "torchvision", "opencv-python", "numpy")
    results.write(json.dumps({name: version(name) for name in names}).encode() + b"\n")
    results.flush()
    while header := frames.readline():
        shape = json.loads(header)
        size = int(np.prod(shape))
        image = np.frombuffer(frames.read(size), dtype=np.uint8).reshape(shape).copy()
        found = model.predict(
            image,
            imgsz=settings["image_size_px"],
            conf=settings["min_person_score"],
            iou=settings["max_box_overlap"],
            device=0 if settings["device"] == "cuda" else "cpu",
            classes=[0],
            verbose=False,
        )[0].keypoints
        empty = np.empty((0, 17, 3), dtype=np.float32)
        people = empty if found is None or len(found) == 0 else found.data.cpu().numpy()
        results.write(json.dumps(people.shape).encode() + b"\n")
        results.write(people.astype(np.float32).tobytes())
        results.flush()


if __name__ == "__main__":
    main()
