# 05 — 內部實驗 G1–G4／S1–S2

**What to build:** 用 LOSO 跑完整內部實驗，產生基線 B1–B6、P2、oracle 的 subject-level 比較，計算 G1–G4 與 S1–S2，附 bootstrap 信賴區間與 paired 檢定；所有數字寫進一份結果 JSON 供簡報讀取。

**Blocked by:** 04 — 融合與 abstain.

**Status:** ready-for-agent

- [ ] 主要比較限定在三個模型都有有效 cadence 的 complete-case clips；n 與 clip 集合寫進結果
- [ ] 基線 B1–B6 與 oracle 在同一批 clips 上計算；oracle 只當上限，不列入 80% coverage 主要比較
- [ ] 指標：subject-level MAE、Pearson r、Bland–Altman bias 與 95% LoA、worst-case subject MAE、80% coverage MAE、false-confidence rate、校準 ρ
- [ ] False-confidence rate 的分子、分母與 n 明確記錄
- [ ] Subject-level bootstrap 10,000 次、固定 seed、95% percentile CI；Wilcoxon signed-rank exact p；family 內 Holm 校正
- [ ] G1–G4 與 S1–S2 逐項輸出 pass／fail；失敗的 gate 不得從結果移除
- [ ] `results/internal.json` 含 `run_id`、所有方法、兩個 coverage、CI 與 gate 判定
- [ ] Negative result 規則：不做事後 gate 調整、不刪失敗 run、不挑有利指標
- [ ] 測試：LOSO fixture 的測試受試者不在訓練折；80% coverage 的 retained set 所有方法一致；bootstrap 固定 seed 產生相同 CI；受試者保留 < 50% 與 > 20% 受試者被排除兩種情境都有測試
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
