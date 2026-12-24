"""REDS 公開影片（CC BY 4.0）：直接從下載的壓縮檔讀影格，不解壓縮。"""

from __future__ import annotations

import zipfile
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .errors import StageError
from .manifest import config_hash


class RedsVideos:
    """每支影片是依時間排列的 PNG 影格。壓縮檔在每個程序各自開啟。"""

    def __init__(self, path: Path, *, videos: Sequence[str] | None = None) -> None:
        self._path = path
        self._bundle: zipfile.ZipFile | None = None
        found: dict[str, list[str]] = {}
        checksums = {}
        with zipfile.ZipFile(path) as bundle:
            for entry in sorted(bundle.infolist(), key=lambda entry: entry.filename):
                if entry.filename.endswith(".png"):
                    found.setdefault(entry.filename.split("/")[-2], []).append(entry.filename)
                    checksums[entry.filename] = entry.CRC
        wanted = sorted(found) if videos is None else list(videos)
        missing = [name for name in wanted if name not in found]
        if missing or not wanted:
            raise StageError("ingest", f"videos not found in {path.name}: {missing or 'none'}")
        self._frames = {name: found[name] for name in wanted}
        # 每支影片內容的指紋，和壓縮檔名稱、影片編號無關；REDS 的訓練與驗證影片編號會重複。
        self.fingerprints = {
            name: config_hash([checksums[frame] for frame in own])[:16]
            for name, own in self._frames.items()
        }

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._frames)

    def n_frames(self, video: str) -> int:
        return len(self._frames[video])

    def read(self, video: str, start: int, count: int, *, step: int = 1) -> list[np.ndarray]:
        """從第 ``start`` 格起，每 ``step`` 格取一格，共 ``count`` 格的 BGR 影像。"""

        if self._bundle is None:
            self._bundle = zipfile.ZipFile(self._path)
        images = []
        for name in self._frames[video][start : start + count * step : step]:
            image = cv2.imdecode(np.frombuffer(self._bundle.read(name), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise StageError("decode", f"unreadable frame {name}")
            images.append(image)
        if len(images) != count:
            raise StageError("decode", f"video {video} has no {count} frames from {start}")
        return images

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_bundle": None}
