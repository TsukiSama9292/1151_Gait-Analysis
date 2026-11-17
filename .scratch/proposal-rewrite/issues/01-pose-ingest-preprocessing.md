# 01 — Pose ingest 與前處理

**What to build:** 從一個 TOAGA pose CSV 產生可重現的前處理訊號，建立 typed stage 邊界、依賴宣告與 run manifest；同時啟動 Health&Gait 背景下載，避免後續工單被 26.8 GB 的下載阻塞。

**Blocked by:** None — can start immediately.

**Status:** completed

- [x] `uv add` 加入 numpy、scipy、pandas、matplotlib、python-pptx；`pyproject.toml` 與 `uv.lock` 一併提交，不引入第二個 lockfile
- [x] `PoseSequence` 載入器驗證必要欄位、時間單調、confidence 非負（上下界為選用；TOAGA tracker 分數未標定到 [0,1]，預設不假設上界）；不可用輸入回傳帶 stage 名稱的 typed error
- [x] 重採樣到 30 Hz，記錄原始 `dt` 中位數、IQR 與掉幀率；不沉默丟幀
- [x] 缺值只對踝關節 y(t) 線性內插（在 30 Hz 網格上，與 pilot 同順序）；confidence 不內插；`missing_frac` 寫進訊號特徵
- [x] 2 階 Butterworth 0.5–4 Hz 帶通，`filtfilt` 零相位；參數寫進 config 與 manifest
- [x] Golden 合成訊號（1.0 Hz＋0.1 Hz 漂移＋固定 seed 雜訊）通過：峰值間隔 1.0 s ±0.05 s
- [x] 非單調時間與空訊號各自回傳 typed error，並有測試覆蓋
- [x] Run manifest 記錄 commit、config hash、輸入 hash、套件版本與 seed
- [x] Health&Gait 全量背景下載已啟動；進度、檔案清單與雜湊記錄在 manifest 草稿
- [x] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
