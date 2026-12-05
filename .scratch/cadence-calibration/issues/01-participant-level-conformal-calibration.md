# 01 — 受試者層級共形校準（Must）

**What to build:** 從 88 個完整三元組與 97 個 Detectron 可用 clips，建立受試者層級的 canonical 共形校準結果：每位受試者先聚合成一個步頻，使用留一受試者的 80% 與 90% 區間，分開報告評估區間與部署區間，並如實判定 `supported`／`supported_too_wide`／`coverage_below_target`／`not_estimable`。這是主要結果，後續權重、報告、視覺與簡報都以此為基礎。

**Blocked by:** None — can start immediately.

**Status:** ready-for-agent

- [ ] 88 段主要與 97 段靈敏度分開，各有 n、受試者數、clip 集合與缺失紀錄；不混用，也不把 97 段當主要結果。
- [ ] 88 段 Detectron 的逐人估計與既有 `internal` subject errors 一致；差異要有紀錄，不能默默改變聚合方式。
- [ ] 80%／90% 留一區間使用 m=10 的有限樣本分位數 `k = ceil((m + 1) × (1 − α))`；部署區間使用 m=11；`k > m` 時回傳 `not_estimable`，不用 max 假裝可估計。
- [ ] 每個區間輸出點估計、下界、上界、寬度、是否命中；彙總命中人數、比例、Clopper–Pearson exact 95%、平均／中位／最小／最大寬度、受試者層級 bootstrap 95%（10,000 次、固定種子）。
- [ ] 判定依預先設定規則：80% 至少 9/11 且平均寬度 ≤5.0 步/分鐘；90% 至少 10/11 且平均寬度 ≤8.0 步/分鐘；8/11 寫「接近但未達 80%」；不因結果改門檻。
- [ ] 產出 calibration artefact 與 manifest，記錄 commit、config hash、input hash、`uv.lock` hash、種子與 `git_dirty=false`；clean checkout 可重跑。
- [ ] 抽出校準與權重共用的受試者估計函數，不重複實作中位數聚合。
- [ ] 測試涵蓋共形分位數、留一區間、Clopper–Pearson、判定邏輯、88／97 分離與 parity；expected values 來自手算或獨立公式，不從 implementation 反推。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
