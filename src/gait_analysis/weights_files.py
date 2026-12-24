"""模型權重檔：下載、核對雜湊，之後重複使用。"""

from __future__ import annotations

import http.client
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from .errors import StageError, StageName
from .manifest import sha256_file


@dataclass(frozen=True)
class WeightsFile:
    """``filename`` 是本機檔名；``sha256`` 是（解壓後）檔案的雜湊。"""

    filename: str
    url: str
    sha256: str


def fetch_weights(weights: WeightsFile, directory: Path, *, stage: StageName) -> Path:
    """回傳核對過的權重；沒有就下載，內容不符就丟出 ``StageError``。"""

    path = directory / weights.filename
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        _download(weights, path, stage)
    elif sha256_file(path) != weights.sha256:
        raise StageError(stage, f"{path.name} does not match the recorded sha256; delete it")
    return path


def _download(weights: WeightsFile, target: Path, stage: StageName) -> None:
    """下載並核對；不符合時不留下檔案，下次可以重新下載。"""

    fetched = target.with_name(f"{target.name}.download")
    partial = target.with_name(f"{target.name}.partial")
    try:
        with urllib.request.urlopen(weights.url, timeout=60) as response:
            fetched.write_bytes(response.read())
        if weights.url.endswith(".zip"):
            with zipfile.ZipFile(fetched) as bundle:
                member = next(m for m in bundle.namelist() if m.endswith(".onnx"))
                partial.write_bytes(bundle.read(member))
        else:
            os.replace(fetched, partial)
        if sha256_file(partial) != weights.sha256:
            raise StageError(stage, f"downloaded {target.name} does not match its sha256")
        os.replace(partial, target)
    except (OSError, http.client.HTTPException, StopIteration, zipfile.BadZipFile) as exc:
        raise StageError(stage, f"cannot download {target.name}: {exc}") from exc
    finally:
        fetched.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)
