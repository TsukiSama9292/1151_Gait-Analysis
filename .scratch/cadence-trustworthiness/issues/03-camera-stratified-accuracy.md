# 03 — 相機與方向分層精度（Should）

**What to build:** 把 88 個完整三元組的步頻誤差依相機位置（top／bottom）與行走方向（front／back）分層，讓聽眾看到同一組模型在不同量測條件下的差異與不確定性。

**Blocked by:** 02 — 外部資料契約與 fail-closed harness（Must）

**Status:** ready-for-agent

- [ ] 每個 camera×direction cell 報告 n clips、n participants、subject-level MAE、95% CI、worst-subject MAE。
- [ ] 0 clip 的 cell 回報 `not_estimable`＋reason；只有 1 位受試者的 cell 回報 descriptive point estimate、CI 為 `None` 加原因，不得用 0 或空白代替。
- [ ] 另外報告 top／bottom 與 front／back 的 marginal 結果。
- [ ] 聚合以 participant-level median 為單位，bootstrap 以 participant 為 cluster；不得用 clip-level n 膨脹信心。
- [ ] Canonical camera-stratified artifact 含 run_id、git commit、git_dirty=false、config hash、input hashes。
- [ ] 測試涵蓋分層、空 cell、subject clustering、CI。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
- [ ] 若本票降級，在 spec／issues 記錄 `downgraded`，並讓下一張票從前一張的綠燈狀態開始；不得把 exploratory 分層數字當 canonical。
