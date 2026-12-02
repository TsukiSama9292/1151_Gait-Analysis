# 02 — 外部資料契約與 fail-closed harness（Must）

**What to build:** 建立一個 dataset-agnostic 的外部測試契約與 evaluator，讓任何符合最小條件的多模型資料集都能跑完整 scheme；用 synthetic 多模型外部 fixture 證明端到端可跑，並用單模型 fixture 證明它會 fail closed。

**Blocked by:** 01 — 跨相機 transport（Must）

**Status:** ready-for-agent

- [ ] `ExternalDatasetAdapter` 契約要求 participant ID、clip ID、至少 2 個已產生的 pose models（3 個優先）或來源影片、reference cadence、fps、view、timestamps、keypoints、confidence；缺欄位或格式錯誤時回報明確 validation error。
- [ ] `TransportEvaluator` 以 participant-level split 執行 frozen config，不調參；輸出 accuracy、coverage、false-confidence、calibration、manifest。
- [ ] 單模型 fixture 回報 `not_testable`（reason=`insufficient_models`），不得產生 fusion、ESS、common-mode 或 transport 數字。
- [ ] Synthetic 多模型外部 fixture 端到端跑通，產生 canonical-shaped 結果；expected cadence 與 T1／T2 由手算給定。
- [ ] Protocol 文件寫明最小資料契約、participant-level split、frozen config、no tuning、manifest 欄位，以及可支持與不可支持的宣稱。
- [ ] Dataset readiness matrix 覆蓋 TOAGA、Health&Gait、future external：多模型 pose、來源 RGB、reference cadence、full scheme testable、能回答什麼。
- [ ] 測試涵蓋 adapter validation、single-model fail-closed、多模型端到端、manifest 完整性。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
