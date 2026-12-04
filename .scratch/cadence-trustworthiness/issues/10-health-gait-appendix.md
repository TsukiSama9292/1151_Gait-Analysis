# 10 — Health&Gait 單模型附錄（Optional）

**What to build:** 用 frozen single-model pipeline 在 Health&Gait 產生 canonical 附錄表，明確標示它只是 single-model portability check，不能測試 fusion／ESS／common-mode，也不是 L4。

**Blocked by:** 09 — 8 分鐘講稿、Q&A 與計時（Must）

**Status:** completed

- [x] 使用 frozen TOAGA config，不在 Health&Gait 調參、選門檻或挑選有利子群。
  — Canonical gate 鎖定 200 clips／29 participants／57 participant×speed／41 usable 與 exact prefix（PA000/FGS/WJ_1 到 PA028/FGS/WoJ_2）；任何 CLI 覆寫只能產生 `failed_debug`。
- [x] 以 participant×speed 聚合 accepted clips 的 median，報告 41 個 usable units、MAE、bias、LoA、r、FGS／UGS 分開。
  — Canonical run `20261204T154302774653Z-eabc3a3e-8d22b0`（code commit `08d866f`）：MAE 20.89、bias 11.44、LoA −56.31–79.19、r 0.23；FGS n=13／MAE 11.83，UGS n=28／MAE 25.10。
- [x] 標明年齡分布（38/41 units <40 歲）與 clip 長度（2.9–6.9 秒）是 confound。
  — Payload `confounds` 與 `docs/health-gait-appendix.md` 都有；clip 長度以含端點的 released frame span 計算。
- [x] 明確寫出 ESS=1、沒有 fusion、沒有 common-mode，不能回答 RQ4；不得放進 L4 主證據。
  — `appendix.kind=single_model_portability`、`limitations`、`claim_scope` 與 Markdown 都明確標示。
- [x] Canonical appendix artifact 含 manifest、git_dirty=false；adapter 測試涵蓋 schema、trim、aggregation。
  — `results/health_gait_appendix.json`、manifest、pose manifest、participant CSV 與 `docs/health-gait-appendix.md`；`tests/test_run_health_gait_appendix.py` 另外驗證 committed artifact 的 run_id／hash／counts。
- [x] 只放附錄 slide 或 QA 文件；主 deck 不因這張票而改變。
  — 以 standalone appendix doc 交付；`results/deck_manifest.json`、deck、speaker script 均未改動。
- [x] 若時間不足而放棄，在 spec／issues 記錄 `downgraded`，並在 limitation 說明；不得用 archived pilot 數字假裝 canonical。
  — 未放棄；canonical artifact 由 current pipeline 在 clean tree 重跑產生，沒有把 archived pilot 數字當成 canonical。
- [x] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
