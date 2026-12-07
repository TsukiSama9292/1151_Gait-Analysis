# 02 — 固定權重探索（Must）

**What to build:** 用三個模型的固定非負權重（加總 100%、無截距、無固定加減分）回答「調整權重會不會更好」。以 5% 格子為主、1% 格子為參考，基因演算法為輔；用嵌套留一受試者評估，grid 與 GA 使用同一批 folds；比較規則事先固定，並對加權估計做真正的 jackknife+ 校準。

**Blocked by:** 01 — 受試者層級共形校準（Must）

**Status:** ready-for-agent

- [ ] 權重只用 88 個完整三元組；不使用 97 段；每個 clip 的加權步頻是三個模型步頻的加權平均，每位受試者再取 clips 中位數。
- [ ] 5% 格子 231 點、1% 格子 5,151 點；權重非負、加總 1；tie-break 依 Detectron 權重較大、AlphaPose 較大、OpenPose 較小。
- [ ] GA 固定參數：族群 40、世代 50、錦標賽 3、算術交配 0.9、突變 0.1（以 0.1 尺度混合新的 Dirichlet 方向）、菁英 2、5 個固定種子；同一種子可重現；5 個種子取訓練誤差最低者，同分依凍結 tie-break；每次交配／突變後重新歸一化到單純形。
- [ ] 預算對齊版本：族群 21、世代 11、1 個種子，每次 fold 230 次評估；它只檢查「優勢是否來自搜尋預算」，不改變主要比較選出的方法。
- [ ] 嵌套留一 11 folds；held-out 受試者不進訓練；grid 與 GA 用同一批 folds、同一聚合方式與同一評估指標；每個 fold 的搜尋預算（每次重啟與每 fold 評估次數）寫進 artefact。
- [ ] grid vs GA 用逐人絕對誤差差的平均與 95% bootstrap 信賴區間；只有平均差 ≥0.10 步/分鐘且信賴區間下限 >0 才說有探索性優勢；否則說沒有達到 GA 優勢門檻，選格子搜尋；主要比較過關但預算對齊未過關時標 `budget_confounded`。
- [ ] 加權估計用真正的 jackknife+（每個 fold 模型對每位受試者的預測＋該 fold 留一殘差）做 80%／90% 校準；標示保證至少 1−2α，不能宣稱 80% 保證；所選方法的校準標為事後選擇描述。
- [ ] 產出 `results/weight_exploration.json` 與 manifest，記錄逐 fold 權重、樣本外誤差、比較、校準、搜尋預算、`artifact_role=canonical`、`claim_role=exploratory_secondary`；設計不完整、協定不符、dirty 或重算不吻合時寫 `weight_exploration.failed.json` 且 `claim_role=none`。
- [ ] 測試涵蓋格子點數與單純形、GA 重現性、嵌套留一、加權估計與比較規則；`uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
