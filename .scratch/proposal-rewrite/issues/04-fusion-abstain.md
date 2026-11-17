# 04 — 融合與 abstain

**What to build:** 用 `σ̂` 產生權重、以 weighted median 融合 cadence，計算 ESS，套用共同失效規則，並產生 100% 與 80% coverage 的輸出；80% coverage 的所有方法共用同一批 retained clips。

**Blocked by:** 03 — 可靠度模型.

**Status:** ready-for-agent

- [ ] `w_m ∝ 1/(σ̂_m² + ε)`，`ε = 1.0`；權重正規化為和 1
- [ ] Weighted median 依 cadence 排序、累積權重首次達到 0.5 的值
- [ ] ESS 公式實作；ESS < 2.0 時 abstain
- [ ] Common-mode 四個訊號：清晰度、遮蔽比例、追蹤連續性、骨骼長度一致性；門檻只在訓練折估計
- [ ] 四個訊號中 ≥2 個落在最差四分位 → `common_mode_risk`；只有 1 個 → 不旗標
- [ ] TOAGA 影片不可得時改用 3 個 pose-derived 訊號，標記 `sharpness_unavailable`，不得冒充 4 訊號版本
- [ ] pose-derived 訊號的實作定義：jitter 是髖／踝軌跡的非均勻時間間隔第二差分、再除以腿長中位數（body-length/s²）；bone-length CV 是先算左右各自的 hip–knee–ankle CV，再取平均
- [ ] 訓練折內變異為零的訊號視為 unavailable，不得用零寬四分位把測試 clip 全部標成最差
- [ ] 100% coverage：所有 clips 輸出，flags 只記錄不排除；80% coverage：依預測誤差排序，eligible clips 取前 80% unique clips
- [ ] 80% coverage 排除 ESS < 2 與 `common_mode_risk`；所有方法使用同一批 retained clips
- [ ] eligible < target 時記 `coverage_shortfall=true`、`actual_coverage`、`primary_clip_keys` 與 `primary_coverage`；不以 80% 點估計呈現，改以 coverage–error 曲線為主
- [ ] 某位受試者保留 < 50% → 標記並排除於主要統計；其 clips 從 `primary_clip_keys` 移除；> 20% 受試者被排除 → 標記不穩定，改以 coverage–error 曲線為主
- [ ] source reliability artefact 的 SHA256 必須出現在其 manifest 的 outputs，manifest 必須有 `finished_at_utc`；dirty 或 design-incomplete 的 fusion run 不得標成 canonical
- [ ] `results/fusion.json` 含逐 clip 融合值、權重、ESS、flags 與 retained set
- [ ] 測試：`[1, 2, 100]` 權重 `[1, 1, 0.01]` → 2；三個等權模型 ESS → 3；單一支配權重 ESS → 接近 1；ESS < 2 → abstain；4 訊號中 2 個最差 → flag、1 個 → 不 flag；10 clips → 8 個 retained 且所有方法同一組；eligible < target → shortfall 與 primary set 正確
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
