# 04 — 影片長度與時間窗敏感度（Should）

**What to build:** 用 pure window-cadence 函數對 100 個 clips 做 canonical 長度與位置 sweep，回答「影片多短、時間窗偏移多少就不能信」，並把結果同時用秒數與步態週期表達。

**Blocked by:** 03 — 相機與方向分層精度（Should）

**Status:** ready-for-agent

- [ ] Pure function 輸入 pose sequence＋window duration／offset，輸出 cadence＋status；不得有 I/O、globals 或 cwd 假設。
- [ ] Status 至少包含 `ok`、`too_short`、`insufficient_events`、`no_periodicity`、`invalid_input`，每個都有明確 reason。
- [ ] Canonical sweep 覆蓋 3／4／5／6／8／10 秒與 centered／shifted 位置；報告 n、subject-level MAE、failure rate、event count、stride cycles。
- [ ] 結論同時用秒數與步態週期表達，不得把某個秒數說成普適門檻。
- [ ] Canonical window artifact 含 manifest、config hash、input hashes、git_dirty=false。
- [ ] Synthetic 100 steps/min fixture 測試邊界、NaN、少於 2 frames、沒有 periodicity。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
- [ ] 若本票降級，在 spec／issues 記錄 `downgraded`，並讓下一張票從前一張的綠燈狀態開始；不得把 exploratory 長度數字當 canonical。
