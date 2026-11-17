# 09 — Image-level 壓力測試

**What to build:** 在有原始影片的資料上做影像層級擾動，驗證 common-mode 旗標在模糊、亮度變化、遮蔽與掉幀下是否上升，並比較 clean 與 corrupted 的 cadence 誤差與 abstain 率。

**Blocked by:** 08 — 外部 transport（S3）.

**Status:** ready-for-agent

- [ ] 擾動：Gaussian blur σ = 1／2／3；亮度 ±20／40%；遮蔽踝 ROI 20／40／60% 幀；掉幀 10／25／40%
- [ ] 測試資料優先使用已下載的 TOAGA 影片子集；若不可得，改用 Health&Gait 80 clips，並在結果與限制頁標明
- [ ] 報告 clean 與 corrupted 的 cadence error、abstain rate、common-mode 旗標率、false-confidence rate
- [ ] Common-mode 旗標率在 corrupted 條件下應上升；未上升時如實報告旗標設計失敗
- [ ] 每個擾動參數、seed、影像前處理版本寫進 manifest
- [ ] `results/stress_image.json` 含 `run_id`、資料來源、逐條件結果
- [ ] 不得用 pose-only 資料冒充 image-level 測試；TOAGA 未下載影片時標記 `sharpness_unavailable`
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
