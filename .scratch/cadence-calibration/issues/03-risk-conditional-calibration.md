# 03 — 風險條件式校準（Should）

**What to build:** 用凍結可靠度模型的 out-of-fold 預測誤差，為每位受試者算一個風險分數，依中位數分成低風險與高風險兩組，分別做 80%／90% 留一校準；這是次要、描述性分析，不改變主要判定。

**Blocked by:** 02 — 固定權重探索（Must）

**Status:** ready-for-agent

- [ ] 風險分數是每位受試者 Detectron clips 的 predicted error 中位數；使用既有的 out-of-fold 預測，不重新訓練可靠度模型，也不把 target 受試者放進訓練。
- [ ] 依中位數分組；若有並列，依 `participant_id` 排序切分並記錄；每組至少 5 位受試者，否則 `not_estimable`。
- [ ] 每組內做留一受試者 80%／90% 區間，報命中人數、比例、平均／中位／最小／最大寬度與逐人結果；沒有成功門檻。
- [ ] 結果標示 secondary／descriptive，不進主要 coverage 判定，不因分組結果改 alpha、門檻或主要估計器。
- [ ] 產出可被 report data 讀取的風險條件式面板；完整表格放備份與問答，主故事只提邊界。
- [ ] 測試涵蓋分組、並列、少於 5 人的 `not_estimable`、組內覆蓋率與寬度；`uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
