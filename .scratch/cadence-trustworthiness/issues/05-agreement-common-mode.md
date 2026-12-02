# 05 — 跨模型一致與 common-mode（Should）

**What to build:** 把三個模型的 cadence 分歧與真實最大誤差對齊，量化「agreement 是 warning，不是 proof」，並如實報告 common-mode 只有 n=1。

**Blocked by:** 04 — 影片長度與時間窗敏感度（Should）

**Status:** ready-for-agent

- [ ] 每個完整三元組計算 model cadence range（max−min）與 max absolute error；輸出 scatter 資料。
- [ ] 報告 overall 與 within-subject Spearman ρ 及 CI；解讀為 warning signal，不是 correctness proof。
- [ ] Common-mode 定義沿用 fusion gate（三個模型都超過 5 steps/min、ESS≥2）；列出案例、count、n=1 限制。
- [ ] Heuristic `common_mode_risk` flags 單獨報告，標明 rule-based、不是 validated detector。
- [ ] Canonical agreement artifact 含 manifest、git_dirty=false；不得把 exploratory ρ=0.92 當 final 數字。
- [ ] 測試涵蓋 range／max error、common-mode 邊界、n=1、空輸入。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
- [ ] 若本票降級，在 spec／issues 記錄 `downgraded`，並讓下一張票從前一張的綠燈狀態開始；不得把 exploratory agreement 數字當 canonical。
