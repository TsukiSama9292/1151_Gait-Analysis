# 02 — 事件、cadence 與 pilot 對帳

**What to build:** 從前處理訊號偵測步態事件、計算 clip 層級 cadence，聚合成受試者層級 cadence，並與 pilot 的 11 位 Xsens 受試者結果逐項對帳；輸出一份帶 `run_id` 的 parity 結果。

**Blocked by:** 01 — Pose ingest 與前處理.

**Status:** completed

- [x] 峰值分離以秒記錄（預設 0.5 s），由 `target_hz` 換算 frames；30 Hz 下為 15 frames；prominence 0.30 × SD；參數進 config
- [x] 事件規則：每側 ≥3 個峰值、pooled stride intervals ≥4、stride 0.5–2.5 s；不符者標記 `invalid_events`，不進入 cadence
- [x] ACF 在 (0.4, 2.0) s 的最大值低於 0.20 時標記 `no_periodicity`，該 clip 不採用；左右兩側取較小值，任一個低於門檻即排除。判定順序為週期性 → 每側事件數 → pooled strides
- [x] `cadence = 120 / median(stride)`；stride intervals 以網格 frame 數除以 `target_hz` 計算；聚合定義與 pilot 一致
- [x] 11 位受試者、三個模型的 clip 數與 pilot 完全相同
- [x] 每位受試者×模型的 cadence 與 pilot 差異在 ±1.0 steps/min 內；subject-level MAE 差異在 ±0.3 內
- [x] `results/pipeline_parity.json` 含 `run_id`、逐受試者表（含 `n_clips`／`n_accepted`）、差異欄、逐 clip 表、排除清單與 stage failures
- [x] 逐 clip 表攜帶 coordinate frame、signal kind、time origin、來源與網格比例、`stride_outside_periodicity_support`
- [x] 測試：1.0 Hz 雙側訊號 → 120 ±1 steps/min；非週期雜訊 → `no_periodicity`；stride 超出範圍 → `invalid_events`；事件數不足 → flag；0.5 s 邊界 → 240 steps/min
- [x] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
- [x] 從乾淨 worktree 重跑，確認 `git_dirty=false`、`passed=true`，commit artefact 與 manifest

## 與原 ticket 文字的差異

### 事件數規則

原條文寫「事件數 6–30」，與 pilot 的規則不一致，也與本 ticket 的 clip 數對帳要求衝突。Pilot 的 383 個可用 model–clip rows 中，56 個 row 至少一側少於 6 個事件，6 個 row 的雙側總數超過 30；若套用 6–30，會直接少收這些 row。事件數也隨 clip 長度（3.8–20.8 s）變動，固定門檻沒有物理意義。最終採用 pilot 的規則：每側 ≥3、pooled stride intervals ≥4、stride 0.5–2.5 s。`n_events` 仍逐 clip 輸出。

這裡的 56 與 6 是 **model–clip rows**，不是 unique clips；本 ticket 的所有 parity 數字也都是 row 層級。Clip 數的 parity 是「每個模型的 accepted rows 與 pilot 相同」，不是 model-free clip 數。Unique clip 的計算留給後續 coverage 工單，使用 `clip_key`。

### 缺值內插順序

為達到 parity，前處理的缺值內插順序改為「先重取樣到 30 Hz 網格，再對網格缺值內插」，與 pilot 相同。原本「先在原始時間軸內插再重取樣」會讓單一缺值形成窄尖峰，在 `OAW13-OpenPose-top-front-1` 造成一個峰值分歧，subject-level cadence 差 1.8 steps/min。改動後的語意、測試與 spec D7 已同步。

比例欄位明示分母：`*_nan_source_frac`、`*_invalid_source_frac`、`*_low_conf_source_frac`、`*_conf_missing_source_frac` 以來源影格為分母；`*_edge_fill_grid_frac` 以 30 Hz 網格樣本為分母。混合兩個分母會讓低取樣率錄影看起來比實際乾淨。

### Confidence 政策

TOAGA 的 tracker confidence 未標定到 [0,1]。全域最大值 5.474 出現在非踝欄位（`OAW08-Detectron-bottom-front-3:LEye_conf`），踝關節欄位最大值只有 1.032，所以「全域放寬」不能只用踝關節的觀察來解釋。`IngestConfig.confidence_bounds` 改為選用，原因是三個模型的輸出不共享同一個分數尺度，不是因為踝關節值域接近 1。Negative confidence 一律拒絕；上界不預設。

缺少 confidence 欄位時，輸出陣列仍對齊來源影格並全部填 `NaN`，不重取樣到 30 Hz 網格。`array_alignment` 宣告 `source_frames` 時，長度必須等於 `source_time_s`。

`low_confidence_threshold=0.30` 仍照 pilot 使用，只產生 quality 特徵；三個模型的低信心比例差異很大（AlphaPose 0.065%、Detectron 67.7%、OpenPose 0.33%），因此這個門檻不能跨模型解讀成「Detectron 比較不可靠」。

### 週期性支持範圍

Pilot 接受 stride 0.5–2.5 s，但 ACF 視窗只到 2.0 s，0.5 Hz 高通也會衰減週期 > 2.0 s 的訊號。為了 parity 不改上界；任何一個 plausible interval 超過支持範圍時，該 clip 仍保留，但 `ClipCadence.stride_outside_periodicity_support=true`，並在逐 clip 表中輸出。這不是額外的排除規則，只是把已知的測量限制顯式化；flag 看的是全部 plausible intervals，不是只看中位數。

## Parity 結果

正式結果來自乾淨 worktree：commit `66d2fd6`、run `20261117T063120257905Z-369e4919-d98b0c`、`git_dirty=false`、`passed=true`。dirty tree 的結果只寫到 `results/*.failed.json`（已加入 `.gitignore`），不進版控。

- 逐 clip 表同時輸出 pooled `n_events` 與 `acf_peak`；被排除的 clip 也有這兩個值，不依賴 pilot 是否提供參考。

- Clip rows：Alphapose 129／Detectron 129／OpenPose 125，與 pilot 完全相同；accepted clip 集合與 pilot 完全相同。
- 排除：11 個 row，全部為 `no_periodicity`，檔案清單與 pilot 完全相同。
- 可比對的受試者×模型：33 列（11 位 × 3 模型）；pipeline 另外產出 3 位沒有 Xsens 參考的受試者，不列入 parity gate。
- 最大 subject×model cadence 差異：0.839 steps/min（OAW01 OpenPose），門檻 1.0。
- Subject-level MAE 差異：Alphapose 0.000、Detectron 0.000、OpenPose 0.076 steps/min，門檻 0.3。
- 絕對 MAE（相對 Xsens，僅供核對，不是本 ticket 的 gate）：AlphaPose 1.917、Detectron 0.933、OpenPose 11.072。
- 逐 clip cadence 差異：9 個 row 超過 0.5 steps/min（7 OpenPose、1 AlphaPose、1 Detectron），最大 8.585（`OAW10-OpenPose-bottom-front-1`）。差異來自 pilot 對 15-frame stride interval 的浮點邊界行為與 OpenPose 的追蹤抖動；subject-level 聚合把這些差異稀釋到 0.076，所以門檻通過，但逐 clip 清單必須保留在 artefact 中，不能只報 subject-level。
- G1（P2 的 MAE ≤ 1.20）不在本 ticket 評估；本 ticket 只確認事件與 cadence 管線能重現 pilot。

## Artifact 政策

- Manifest 在 run 開始時建立：`created_at_utc`、`git_commit`、`git_dirty` 與 config hash 都描述 run 起點。`IngestConfig` 與 `ParityTolerances` 都進 config hash。
- Clean-tree gate 排除本次 run 的輸出路徑（canonical 與 failed artefact、各自 manifest）。沒有這個排除，第一次正式 run 會被自己的未追蹤輸出判定為 dirty，永遠無法通過。
- 失敗的 run 不會覆寫 canonical `results/pipeline_parity.json`，而是寫到 `results/pipeline_parity.failed.json`。除錯時若確定要覆寫，使用 `--allow-failed`。這個 failed artefact 是除錯輸出，只保留最近一次；spec D17 的「保留所有 run_id」適用於實驗結果 JSON，不適用於每次 parity 除錯。
- 外部輸入路徑記為 `external/<name>`，manifest 不寫入工作站絕對路徑。

## 實作邊界

- `clip_id` 保留 released 檔名（含模型），供追溯；`clip_key` 是 model-free 的 `participant|camera|direction|trial`，供 unique clip 計數與後續 coverage。兩者都在 `ClipCadence` 與逐 clip 表中。
- `ClipCadence.n_events` 與 `ClipCadence.acf_peak` 是實際欄位，不是 computed property。Parity artefact 以 `dataclasses.asdict` 序列化，property 不會進逐 clip 表；被排除的 clip 沒有 pilot 事件數，總數也無法從左右欄位事後補回。`__post_init__` 驗證 pooled 值等於左右之和／左右較小值。
- `ClipCadence` 直接攜帶 `SignalFeatures`、`target_hz`、coordinate frame、signal kind、time origin 與 `calibration_status`，事件邊界不再丟失前處理診斷。逐 clip 表直接輸出完整 `SignalFeatures`，不只手挑部分比例欄位。
- 超出 0.5–2.5 s 的 stride 區間數量逐側記錄為 `n_out_of_range_intervals_left/right`；`too_few_strides` 不再同時承擔「事件太少」與「區間被丟棄」兩種語意。
- `SubjectCadence.camera_positions` 記錄被池化的攝影機位置，避免受試者中位數看起來像單一視角。
- 排除原因先正規化再比較：`no_periodicity` 保持；`invalid_events` 搭配 `too_few_events:<side>` 轉為 `too_few_events`，`too_few_strides` 保持。逐 clip 表同時保留 pipeline 的 `status`／`detail` 與 pilot 的 `pilot_exclusion_reason`。
- `ParityReport.checks` 與 `warnings` 是 typed dataclass；`ParityChecks` 的每個欄位就是一條 pass rule，runner 不再用字串 key 讀取。
- 對帳、pilot 解析與 verdict 都在 `src/gait_analysis/parity.py`；script 只做 argparse、讀取 pose 檔、雜湊與寫 JSON。
- `passed` 需要同時滿足：clean tree、至少一個 clip、所有 pose 檔恰好分類一次、無 stage failure、clip 數與 accepted 集合符合 pilot、排除集合與原因符合 pilot、受試者×模型集合符合 pilot、33 列可比對、subject 差異與 MAE 差異在容限內、MAE 的受試者集合與每模型 `n_subjects` 符合 pilot。
