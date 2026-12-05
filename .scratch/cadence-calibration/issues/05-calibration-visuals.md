# 05 — 校準與權重視覺（Must）

**What to build:** 產生支撐三幕與校準結果的視覺：三幕設計、留一校準示意、80% 逐人區間、逐人誤差與寬度、80/90 取捨、權重單純形、樣本外比較、可信邊界；全部登記在 visual registry，具備 alt text、來源、授權、SHA256 與 synthetic 標記。

**Blocked by:** 04 — 報告資料契約與 25 頁結構（Must）

**Status:** ready-for-agent

- [ ] 8 張新視覺全部存在並登記：`three_act_map`、`calibration_loo_diagram`、`calibration_intervals_80`、`calibration_per_participant`、`calibration_tradeoff_80_90`、`weight_simplex_grid`、`weight_oof_comparison`、`trust_boundary`。
- [ ] 每張圖有單位、座標軸、n、資料來源、一句話 takeaway、alt text；設計圖標示 synthetic／illustrative，不假裝是參與者資料。
- [ ] 資料圖的數字與 deck numbers 一致；不得手動改圖、截圖或把 exploratory 數字標成主要結果。
- [ ] 不使用真實參與者影像、frames、臉部、可識別背景、個別真實 skeleton 或 pose dumps；不用 3D、裝飾性 gradient、bokeh blob、浮水印。
- [ ] 顏色只輔助，命中／未命中或風險不能只靠顏色；需文字、形狀或直接標註。
- [ ] registry 驗證在缺檔、授權不明、alt text 為空時 fail；既有視覺仍可驗證，沒有重複 id。
- [ ] 測試涵蓋 registry、synthetic 標記、隱私與 alt text；`uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
