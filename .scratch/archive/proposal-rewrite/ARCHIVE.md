# Archive — Proposal Rewrite（封存）

**封存日期：** 2026-12-02  
**原分支：** `feat/proposal-rewrite-v2`（已合併至 `main`）  
**狀態：** 停止維護；不再作為目前的開發依據

## 為什麼封存

此路線原本要交付「20 頁先導結果＋三週驗證計畫」的期末報告，但使用者在
2026-12-02 決定完整重置：先封存現有內容，再從頭達成新的開發共識。因此
本目錄只保留歷史脈絡與可追溯的產物，不代表目前的研究問題、方法或承諾。

## 內容

- `spec.md`、`STATUS.md`、`issues/`：當時的 spec、狀態與 12 張 ticket。
  內文已凍結；`Status` 欄位不再代表目前狀態。
- `wip/`：封存當下尚未提交的工作快照，鏡射當時的 repo 路徑：
  - `wip/docs/proposal-2026-11-18/build_final_deck.py`：20 頁期末報告產生器。
  - `wip/docs/proposal-2026-11-18/final/figures/`：期末報告圖表。
  - `wip/results/external_health_gait_pilot.*`：Health&Gait AlphaPose 外部
    pilot 的輸出與 manifest。
  - `wip/src/gait_analysis/agreement.py`：探索性的 agreement-gated fusion。
  - `wip/src/gait_analysis/health_gait.py`、`external.py`：
    Health&Gait 轉接與外部 cadence 評估。
  - `wip/scripts/run_external_health_gait.py`：外部 pilot CLI。

`wip/` 是未整理的快照：**沒有通過 `ruff check`，也沒有新增測試**，不可視為
可執行的 library 狀態。需要還原時，從 repo 根目錄執行：

```bash
cp -a .scratch/archive/proposal-rewrite/wip/. .
```

## 結果的定位（避免日後誤讀）

- 核心 PoC 的 P2 沒有贏過 Detectron 或 Median3；G1 未通過，80% coverage
  不可估計。這是 negative/neutral result，不是 validation。
- Health&Gait 外部 pilot（MAE 20.9、r 0.23）只是 secondary boundary check，
  樣本年齡 19–64 歲、只有 AlphaPose、沒有來源影片；不可包裝成多模型外部驗證。
- Agreement-gated fusion 的 LOSO MAE 1.173 是事後探索，門檻在 fold 內選定，
  不是預註冊的 confirmatory result。
- TOAGA released pose CSV 缺失、Health&Gait 無來源影片，因此 P2 transport、
  Median3 external transport、S3 與影像壓力測試都是 `not_estimable`。

## 未封存的東西

- `docs/proposal-2026-11-18/` 仍留在原路徑，內含先導提案、共識書、講稿與
  期末報告 `期末報告_2026-12-02.pptx` / `.pdf`。PPTX/PDF 受 `.gitignore`
  排除，不進版控；可由 `wip/` 的產生器重建。
- 原始影片、frame、pose dump 與 participant identity mapping 不在 repo 內，
  也不在封存範圍。
