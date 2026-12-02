# 01 — 跨相機 transport（Must）

**What to build:** 把完整 scheme（P2 融合＋ESS abstention＋common-mode risk flags）在 TOAGA 的 top 與 bottom 相機之間做 participant-disjoint、camera-disjoint 的 transport，並以 same-camera LOSO 為對照，回答「完整方案換相機視角還成不成立」。

**Blocked by:** None — can start immediately.

**Status:** ready-for-agent

- [ ] 對每位 held-out participant，top→bottom 與 bottom→top 各跑一次；該 participant 的 top 與 bottom clips 都不得進入訓練，target camera 不得參與 standardization、ridge fit 或 threshold 計算。
- [ ] 每個 target clip 都真的執行完整 scheme：P2 weighted fusion、ESS≥2 abstention、common-mode flags、reliability ranking；不得退化成 single-model cadence。
- [ ] 每個方向都有 same-camera LOSO baseline；ΔMAE＝cross-camera − same-camera，以 participant 為單位配對。
- [ ] T1：target camera 的 predicted error 與 absolute error 的 Spearman ρ，附 participant-clustered 95% CI；依預先登記規則回報 supported／not supported／inconclusive。
- [ ] T2：80% coverage 的實際 retained clips／participants、abstention 原因分布；回報 reached／not_estimable。
- [ ] T3：participant-level ΔMAE 的 median 與 95% CI；只描述，不做 efficacy 宣稱。
- [ ] Canonical transport artifact 含 run_id、git commit、git_dirty=false、config hash、input hashes、每個 fold 的 training／test participants、逐 participant 結果、T1／T2／T3 與 overall transport status。
- [ ] Synthetic 多相機 fixture 測試涵蓋 fold 建構、source-only fit、T1／T2／T3 計算、single-model fail-closed；expected values 由手算或獨立公式給定。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
