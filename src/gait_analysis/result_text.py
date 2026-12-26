"""把文字裡的 ``{{檔名:鍵:鍵|格式}}`` 換成已發布結果檔的數字。

論文、簡報與旁白稿都用同一套寫法，所以同一個結果在每份文件都相同，重跑後也會一起更新。找不到數字時
直接報錯，不留下空白或舊的數字。格式前可以加 ``mean``、``sum`` 或 ``drop``；同一層用逗號列出多個鍵，
就能對它們取平均或加總。``drop`` 用在「減少多少」的句子：去掉負號，重跑後若不再是減少就報錯。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import fmean
from typing import Any

from .errors import StageError

_PLACEHOLDER = re.compile(r"\{\{([^{}]*)\}\}")
_STAGE = "paper"


class ResultText:
    """``used`` 記錄用過的每個數字與它顯示的樣子，供執行清單留存。"""

    def __init__(self, results_dir: Path) -> None:
        self._folder = results_dir
        self._loaded: dict[str, Any] = {}
        self.used: dict[str, str] = {}

    @property
    def paths(self) -> list[Path]:
        """讀過的結果檔。"""

        return [self._path(name) for name in sorted(self._loaded)]

    def fill(self, text: str) -> str:
        filled = _PLACEHOLDER.sub(lambda match: self._show(match[1]), text)
        if "{{" in filled or "}}" in filled:
            raise StageError(_STAGE, f"數字的寫法不完整：{text[:60]}")
        return filled

    def _show(self, written: str) -> str:
        where, _, form = written.partition("|")
        if not form:
            raise StageError(_STAGE, f"{written} 沒有指定顯示格式")
        value = self._find(where)
        *change, spec = form.split(" ")
        try:
            if change == ["drop"]:
                if value >= 0:
                    raise ValueError("寫成「減少」的數字必須是負的")
                value = -value
            elif change == ["mean"]:
                value = fmean(value)
            elif change == ["sum"]:
                value = sum(value)
            elif change:
                raise ValueError(f"不認得 {change}")
            shown = format(value, spec).replace("-", "−")
        except (TypeError, ValueError) as exc:
            raise StageError(_STAGE, f"{written} 無法顯示：{exc}") from exc
        self.used[written] = shown
        return shown

    def _find(self, where: str) -> Any:
        name, *keys = where.split(":")
        if name not in self._loaded:
            path = self._path(name)
            if not path.is_file():
                raise StageError(_STAGE, f"找不到結果檔 {path.name}")
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if loaded.get("git_dirty"):
                raise StageError(_STAGE, f"{path.name} 來自尚未提交的程式碼")
            self._loaded[name] = loaded
        value = _pick(self._loaded[name], keys)
        if value is None:
            raise StageError(_STAGE, f"{where} 不存在或沒有數值")
        return value

    def _path(self, name: str) -> Path:
        return self._folder / f"{name}.json"


def _pick(value: Any, keys: list[str]) -> Any:
    """依序取出各層的鍵；用逗號列出多個鍵時，回傳各自的數值。找不到時回傳 None。"""

    for index, key in enumerate(keys):
        if "," in key:
            picked = [_pick(value, [one, *keys[index + 1 :]]) for one in key.split(",")]
            return None if None in picked else picked
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value
