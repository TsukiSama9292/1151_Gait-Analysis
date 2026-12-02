# 10 — Health&Gait 單模型附錄（Optional）

**What to build:** 用 frozen single-model pipeline 在 Health&Gait 產生 canonical 附錄表，明確標示它只是 single-model portability check，不能測試 fusion／ESS／common-mode，也不是 L4。

**Blocked by:** 09 — 8 分鐘講稿、Q&A 與計時（Must）

**Status:** ready-for-agent

- [ ] 使用 frozen TOAGA config，不在 Health&Gait 調參、選門檻或挑選有利子群。
- [ ] 以 participant×speed 聚合 accepted clips 的 median，報告 41 個 usable units、MAE、bias、LoA、r、FGS／UGS 分開。
- [ ] 標明年齡分布（38/41 units <40 歲）與 clip 長度（2.9–6.9 秒）是 confound。
- [ ] 明確寫出 ESS=1、沒有 fusion、沒有 common-mode，不能回答 RQ4；不得放進 L4 主證據。
- [ ] Canonical appendix artifact 含 manifest、git_dirty=false；adapter 測試涵蓋 schema、trim、aggregation。
- [ ] 只放附錄 slide 或 QA 文件；主 deck 不因這張票而改變。
- [ ] 若時間不足而放棄，在 spec／issues 記錄 `downgraded`，並在 limitation 說明；不得用 archived pilot 數字假裝 canonical。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
