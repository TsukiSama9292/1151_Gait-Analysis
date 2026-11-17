# 08 — 外部 transport（S3）

**What to build:** 把在 TOAGA 11 位受試者上凍結的 P2 係數、標準化參數與 common-mode 門檻直接套到 Health&Gait 的 80 clips，產生外部 cadence 比較與 S3 判定。

**Blocked by:** 07 — Health&Gait ingest 與抽樣.

**Status:** ready-for-agent

- [ ] P2 係數、標準化參數與四分位門檻在 TOAGA 全部 11 位受試者上凍結；Health&Gait 標籤不參與訓練或調參
- [ ] 對 80 clips 計算 cadence MAE 與 Pearson r，整體與 UGS／FGS 分開
- [ ] 三個窗口（中央 80%、全段、中央 60%）都報告 MAE 與 r；結論不一致時如實呈現
- [ ] P2 與 Detectron（TOAGA 固定的最佳單一模型）、Median3 比較；paired bootstrap CI
- [ ] 報告 worst-case participant；participant 層級與 clip 層級分開
- [ ] S3 判定：不劣於固定最佳單一模型；理想 ≥10% 更好；結果寫進 JSON
- [ ] AlphaPose-only fallback 時明確標記「多模型外部驗證未完成」，不宣稱跨模型可攜性
- [ ] `results/external.json` 含 `run_id`、抽樣雜湊、模型版本、逐 clip 預測與 gate 判定
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
