# 03 — 可靠度模型

**What to build:** 為每個 clip×模型計算四個可靠度特徵，用 LOSO 訓練 ridge 迴歸預測 `log(|error|+1)`，輸出 `σ̂` 與校準診斷；缺失特徵以訓練折中位數填入並標記。

**Blocked by:** 02 — 事件、cadence 與 pilot 對帳.

**Status:** completed

- [x] 四個特徵：跨模型偏差、踝關節 confidence 平均、缺值率（y 缺失或 confidence < 0.30）、ACF 週期性
- [x] 缺失處理：`single_model`、`confidence_unavailable`、`acf_unavailable` 各自標記，並以訓練折中位數填入
- [x] Ridge 閉式解，`alpha = 1.0`；特徵標準化只用訓練折的 mean／SD
- [x] LOSO 11 折；測試受試者的所有 clips 都不在訓練折
- [x] `σ̂ = exp(ŷ) − 1`，下限截斷為 0；主要模型不加 model ID one-hot
- [x] 校準報告 overall Spearman ρ 與 within-subject centered ρ，兩者分開呈現
- [x] `results/reliability.json` 含 `run_id`、逐 clip×模型預測、特徵值、flags 與 ρ
- [x] 測試：線性 fixture 的閉式解與 numpy 線性代數一致（容差 `1e-6`）；`σ̂` 非負；標準化後係數方向符合預期；LOSO 測試受試者不出現在訓練折
- [x] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈

## 結果

正式結果來自乾淨 worktree：commit `8524603`、run `20261117T070845665414Z-ff8780a0-a10057`、`git_dirty=false`。

- 287 個 clip×模型觀測、11 位受試者、100 個 unique clips；3 位沒有 Xsens 參考的受試者（OAW04、OAW07、OAW08）共 96 列不進訓練與評估。
- 缺失旗標：`single_model` 1、`confidence_unavailable` 18、`acf_unavailable` 0。
- Overall Spearman ρ = 0.366（門檻 0.30）；within-subject centered ρ = 0.606。兩者分開回報，不互相替代。
- G4 通關；`meets_g4=true`。這是 clip 層級的校準診斷，不是 cadence 準確度本身。

## 實作邊界

- 可靠度特徵由 `ClipCadence` 產生；parity artefact 以 `ClipCadence` 重建，不重新解碼 394 個 pose CSV。重建失敗一律 `StageError("parity")`。
- `ReliabilityPrediction` 直接攜帶 `ReliabilityFeatures` 與 `imputed_features`，逐列可從 artefact 重算，不需要回頭查特徵表。
- confidence 特徵要求兩側踝關節都有 confidence；只有單側可用時標記 `confidence_unavailable` 並以訓練折中位數填入，不以單側平均替代。
- Ridge 只對標準化係數加懲罰，截距為訓練折目標平均；`alpha=1.0` 固定，不做 inner-loop 調參。
- LOSO 以受試者分折；少於兩位受試者時 fail closed。腳本另外檢查 11 位 Xsens 受試者到齊，缺少時只寫 failed artefact。
- 校準分開回報 pooled Spearman 與 within-subject centred Spearman；後者先減去每位受試者自己的平均值。
- Parity artefact 與其 manifest 都進 manifest input hash；兩者的 `run_id` 與 `git_commit` 不一致時拒絕執行。
