# 02 — 事件、cadence 與 pilot 對帳

**What to build:** 從前處理訊號偵測步態事件、計算 clip 層級 cadence，聚合成受試者層級 cadence，並與 pilot 的 11 位 Xsens 受試者結果逐項對帳；輸出一份帶 `run_id` 的 parity 結果。

**Blocked by:** 01 — Pose ingest 與前處理.

**Status:** ready-for-agent

- [ ] 峰值規則固定為 distance 15 frames、prominence 0.30 × SD；參數進 config
- [ ] 事件數 6–30、stride 0.5–2.5 s；不符者標記 `invalid_events`，不進入 cadence
- [ ] ACF 在 0.4–2.0 s 的最大值低於 0.20 時標記 `no_periodicity`，該 clip 不採用
- [ ] `cadence = 120 / median(stride)`；聚合定義與 pilot 一致，任何差異在工單內文件化
- [ ] 11 位受試者、三個模型的 clip 數與 pilot 完全相同
- [ ] 每位受試者×模型的 cadence 與 pilot 差異在 ±1.0 steps/min 內；subject-level MAE 差異在 ±0.3 內
- [ ] `results/pipeline_parity.json` 含 `run_id`、逐受試者表、差異欄與排除清單
- [ ] 測試：1.0 Hz 雙側訊號 → 120 ±1 steps/min；非週期雜訊 → `no_periodicity`；stride 超出範圍 → `invalid_events`；事件數不足 → flag
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
