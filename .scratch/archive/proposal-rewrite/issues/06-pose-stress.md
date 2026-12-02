# 06 — Pose-level 壓力測試

**What to build:** 只用 pose 資料做壓力測試，檢查 cadence 與方法排名對時間窗、通道時移、濾波、峰值規則、重採樣、掉幀與 jitter 的敏感度；clean 與 perturbed 並列呈現。

**Blocked by:** 05 — 內部實驗 G1–G4／S1–S2.

**Status:** blocked — harness code complete, result run blocked

> 2026-11-17 19:35：`src/gait_analysis/stress.py`、`scripts/run_stress_pose.py` 與測試已完成，`pytest` 綠燈；但本機沒有 TOAGA pose root（找不到任何 `OAW*.csv`），因此無法產生 `results/stress_pose.json`。本 ticket 不以 synthetic fixture 冒充正式結果。待 TOAGA pose 資料掛載後，執行 `uv run python scripts/run_stress_pose.py --pose-root <TOAGA_ROOT>/pose`。

- [ ] 時間窗位移：起點平移 ±0.5、±1.0 s；報告 cadence 變動與 MAE 變動
- [ ] 通道時移：左右踝相對位移 ±0.1、±0.2、±0.3 s；報告 step-time 分布與 cadence 變動
- [ ] 濾波敏感度：0.4–4、0.5–4、0.6–4 Hz；報告 cadence MAE 與方法排名穩定度
- [ ] 峰值敏感度：distance 12／15／18 frames；prominence 0.2／0.3／0.4 SD
- [ ] 重採樣：原始時戳 vs 30 Hz 網格
- [ ] 掉幀：隨機移除 10／25／40% 幀，固定 seed
- [ ] Jitter：踝關鍵點加 Gaussian noise σ = 1／2／4 px
- [ ] 缺值：隨機移除雙踝關鍵點與 confidence 20／40／60% 幀，固定 seed
- [ ] 每個擾動同時報告 clean 與 perturbed 結果，不只報 perturbed 絕對值
- [ ] `results/stress_pose.json` 含 `run_id`、擾動參數、cadence 誤差與排名變動
- [ ] 壓力測試只做描述性與敏感度分析，不新增成功 gate
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
