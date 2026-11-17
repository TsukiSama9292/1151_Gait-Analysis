# 03 — 可靠度模型

**What to build:** 為每個 clip×模型計算四個可靠度特徵，用 LOSO 訓練 ridge 迴歸預測 `log(|error|+1)`，輸出 `σ̂` 與校準診斷；缺失特徵以訓練折中位數填入並標記。

**Blocked by:** 02 — 事件、cadence 與 pilot 對帳.

**Status:** ready-for-agent

- [ ] 四個特徵：跨模型偏差、踝關節 confidence 平均、缺值率（y 缺失或 confidence < 0.30）、ACF 週期性
- [ ] 缺失處理：`single_model`、`confidence_unavailable`、`acf_unavailable` 各自標記，並以訓練折中位數填入
- [ ] Ridge 閉式解，`alpha = 1.0`；特徵標準化只用訓練折的 mean／SD
- [ ] LOSO 11 折；測試受試者的所有 clips 都不在訓練折
- [ ] `σ̂ = exp(ŷ) − 1`，下限截斷為 0；主要模型不加 model ID one-hot
- [ ] 校準報告 overall Spearman ρ 與 within-subject centered ρ，兩者分開呈現
- [ ] `results/reliability.json` 含 `run_id`、逐 clip×模型預測、特徵值、flags 與 ρ
- [ ] 測試：線性 fixture 的閉式解與 numpy 線性代數一致（容差 `1e-6`）；`σ̂` 非負；標準化後係數方向符合預期；LOSO 測試受試者不出現在訓練折
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
