# 04 — 融合與 abstain

**What to build:** 用 `σ̂` 產生權重、以 weighted median 融合 cadence，計算 ESS，套用共同失效規則，並產生 100% 與 80% coverage 的輸出；80% coverage 的所有方法共用同一批 retained clips。

**Blocked by:** 03 — 可靠度模型.

**Status:** completed

- [x] `w_m ∝ 1/(σ̂_m² + ε)`，`ε = 1.0`；權重正規化為和 1
- [x] Weighted median 依 cadence 排序、累積權重首次達到 0.5 的值
- [x] ESS 公式實作；ESS < 2.0 時 abstain
- [x] Common-mode 四個訊號：清晰度、遮蔽比例、追蹤連續性、骨骼長度一致性；門檻只在訓練折估計
- [x] 四個訊號中 ≥2 個落在最差四分位 → `common_mode_risk`；只有 1 個 → 不旗標
- [x] TOAGA 影片不可得時改用 3 個 pose-derived 訊號，標記 `sharpness_unavailable`，不得冒充 4 訊號版本
- [x] pose-derived 訊號的實作定義：jitter 是髖／踝軌跡的非均勻時間間隔第二差分、再除以腿長中位數（body-length/s²）；bone-length CV 是先算左右各自的 hip–knee–ankle CV，再取平均
- [x] 訓練折內變異為零的訊號視為 unavailable，不得用零寬四分位把測試 clip 全部標成最差
- [x] 100% coverage：所有 clips 輸出，flags 只記錄不排除；80% coverage：依預測誤差排序，eligible clips 取前 80% unique clips
- [x] 80% coverage 排除 ESS < 2 與 `common_mode_risk`；所有方法使用同一批 retained clips
- [x] eligible < target 時記 `coverage_shortfall=true`、`actual_coverage`、`primary_clip_keys` 與 `primary_coverage`；不以 80% 點估計呈現，改以 coverage–error 曲線為主
- [x] 某位受試者保留 < 50% → 標記並排除於主要統計；其 clips 從 `primary_clip_keys` 移除；> 20% 受試者被排除 → 標記不穩定，改以 coverage–error 曲線為主
- [x] source reliability artefact 的 SHA256 必須出現在其 manifest 的 outputs，manifest 必須有 `finished_at_utc`；dirty 或 design-incomplete 的 fusion run 不得標成 canonical
- [x] `results/fusion.json` 含逐 clip 融合值、權重、ESS、flags 與 retained set
- [x] 測試：`[1, 2, 100]` 權重 `[1, 1, 0.01]` → 2；三個等權模型 ESS → 3；單一支配權重 ESS → 接近 1；ESS < 2 → abstain；4 訊號中 2 個最差 → flag、1 個 → 不 flag；10 clips → 8 個 retained 且所有方法同一組；eligible < target → shortfall 與 primary set 正確
- [x] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈

## 結果

正式結果來自乾淨 worktree：commit `f435cb16a4e01ec2e813be37081ab7465c9bb3fe`、run `20261117T080628854015Z-d3851b7c-a8c49f`、`git_dirty=false`。

- 287 個 clip×模型預測、11 位受試者、100 個 unique clips；三個模型的完整 clip 88 個，兩個模型 11 個，單一模型 1 個。
- 100% coverage：100 個 clips 全部輸出；ESS < 2.0 有 32 個，`common_mode_risk` 有 19 個，兩者重疊 9 個，union 42 個。`sharpness_unavailable` 100 個，`single_model` 1 個，`confidence_unavailable` 10 個。
- 80% coverage：target 80，eligible 58，實際 retained 58（`actual_coverage=0.58`），`coverage_shortfall=true`。OAW13（1/4）與 OAW14（4/10）低於 50% retention，列入排除；primary set 為 53 個 clips（`primary_coverage=0.53`）。不宣稱 80% 點估計，主要呈現為 coverage–error 曲線。
- 融合 cadence 範圍 84.7–124.1 steps/min；ESS 範圍 1.00–2.95。
- Common-mode 使用三個 pose-derived 訊號（遮蔽、jitter、bone-length CV），11 個 LOSO 訓練折全部可用；`sharpness_available=false`，沒有把這個結果說成四訊號版本。

## 實作邊界

- 四個 gate 移除 42/100 clips，超過 20% 的 80% target，因此 80% coverage 的點估計不可得；manifest 與 artefact 同時記錄 target 與 actual，不用 target 冒充結果。
- `predicted_error_steps_min` 是權重加權的 `σ̂`，只作為 retained set 的排序分數，不是融合 cadence 的校準誤差。
- `retained_clip_keys` 是 gate 後依排序取前 target 的集合；`primary_clip_keys` 再移除低於 50% retention 的受試者。主要統計使用 primary set，避免被排除受試者的 clips 留在結果裡。
- 訓練折內變異為零的訊號視為 unavailable，記入 `common_mode_available_signals`；若可用訊號少於 2 個則 fail closed，不默默停用 gate。
- Jitter 使用非均勻時間間隔第二差分，除以腿長中位數，單位為 body-length/s²；bone-length CV 取左右兩側 CV 的平均。
- Source reliability artefact 的 SHA256 必須出現在其 manifest 的 outputs，且 manifest 必須有 `finished_at_utc`；dirty 或 design-incomplete 的 fusion run 一律寫成 `failed_debug`，`--allow-failed` 不會把它標成 canonical。
