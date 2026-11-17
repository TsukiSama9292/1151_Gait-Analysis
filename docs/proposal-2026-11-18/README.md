# 2026-11-18 專題提案｜交付索引

> **2026-11-17 更新：** 本索引描述的是舊版 20 頁 proposal package。最新的
> 先導結果與三週驗證提案請看
> [`先導提案_2026-11-18.pptx`](先導提案_2026-11-18.pptx) 與
> [`先導提案_2026-11-18.pdf`](先導提案_2026-11-18.pdf)，產生器是
> [`build_pilot_deck.py`](build_pilot_deck.py)。第 15 頁是文獻基礎，完整書目與
> DOI 在 [`references.md`](references.md) 與該頁備忘稿。範圍與未執行項目見
> [`.scratch/proposal-rewrite/STATUS.md`](../../.scratch/proposal-rewrite/STATUS.md)。
> 舊版 `簡報_2026-11-18.*`、`講稿_8分鐘.md`、`兩天執行清單.md` 保留為歷史參考，
> 不再作為本次交付承諾；現行簡報與 `研究計畫共識書.md` 已同步為三週版。
> 現行逐頁講稿請看
> [`講稿_先導提案_8分鐘.md`](講稿_先導提案_8分鐘.md)（20 頁、8 分鐘目標、
> 含名詞解釋、動作提示與砍頁指南）。

**題目：** 可靠度感知融合於高齡者影像步態分析：先導結果與三週驗證提案  
**英文：** Reliability-Aware Fusion for Vision-Based Gait Analysis in Older Adults: Pilot Results and a Three-Week Validation Proposal  
**形式：** 20 頁、16:9；先導結果（negative／neutral）＋三週驗證提案。  
**狀態：** 先導版已 commit；壓力測試與外部驗證未執行，見 STATUS。

> 一句話：**2D 姿態模型的 confidence 不是誤差機率；我們用跨模型共識、運動學與訊號品質，估計「這一次哪個模型可能錯多少」，再做可靠度加權融合。光流只在後續研究，不在本次結果。**

---

## 1. 先看什麼（依角色）

| 角色 | 建議順序 | 時間 |
|---|---|---|
| 評審／老師 | 簡報 PDF → 第 2、10、12、20 頁 → `研究計畫共識書.md` §3、§6 | 10 分鐘 |
| 組員／排練 | `先導提案_2026-11-18.pdf` → `講稿_先導提案_8分鐘.md` → `QA預答.md` | 30 分鐘 |
| 想重現的人 | `pilot/README.md` → `pilot/MANIFEST.md` → 跑 §5 指令 | 30–60 分鐘 |
| 只有 3 分鐘 | 第 2 頁（應用與問題）→ 第 10 頁（Xsens）→ 第 12 頁（假設）→ 第 20 頁（結論） | 3 分鐘 |

---

## 2. 檔案地圖

### 2.1 報告本體

| 檔案 | 內容 |
|---|---|
| [`先導提案_2026-11-18.pptx`](先導提案_2026-11-18.pptx) | **現行** 20 頁、16:9；由 `build_pilot_deck.py` 產生 |
| [`先導提案_2026-11-18.pdf`](先導提案_2026-11-18.pdf) | **現行** 報告備份；公式以 LaTeX 轉圖，建議現場優先開這份 |
| [`簡報_2026-11-18.pptx`](簡報_2026-11-18.pptx) | **歷史參考**：舊版 20 頁簡報；由 `build_deck.py` 產生 |
| [`簡報_2026-11-18.pdf`](簡報_2026-11-18.pdf) | **歷史參考**：舊版報告備份 |
| [`講稿_先導提案_8分鐘.md`](講稿_先導提案_8分鐘.md) | **現行** 20 頁逐頁講稿：一句話、講稿、名詞、動作、轉場、8 分鐘砍法 |
| [`講稿_8分鐘.md`](講稿_8分鐘.md) | **歷史參考**：舊版 20 頁講稿；不適用於現行先導提案 |
| [`QA預答.md`](QA預答.md) | 21 題 Q&A、三個必背數字、8 個不能說錯的邊界 |
| [`研究計畫共識書.md`](研究計畫共識書.md) | 問題、H1–H3、方法、實驗、評估、時程、風險、參考文獻 |
| [`兩天執行清單.md`](兩天執行清單.md) | 11/17–11/18 鎖版、排練、備份、Q&A、會後 48 小時 |

### 2.2 先導研究（Pilot）分析包

| 檔案 | 內容 |
|---|---|
| [`pilot/README.md`](pilot/README.md) | 先導研究設計、關鍵數字、12 項已知偏差 |
| [`pilot/MANIFEST.md`](pilot/MANIFEST.md) | 輸入／程式碼／輸出的 SHA256、重跑指令、環境 |
| [`pilot/results/deck_numbers.json`](pilot/results/deck_numbers.json) | 簡報數字的權威來源 |
| [`pilot/results/extra_numbers.json`](pilot/results/extra_numbers.json) | B0/B1、fusion ceilings |
| [`pilot/results/subject_xsens.csv`](pilot/results/subject_xsens.csv) | 簡報使用的 frozen Xsens reference table |
| [`pilot/results/subject_xsens_rebuilt.csv`](pilot/results/subject_xsens_rebuilt.csv) | 從 BVH 獨立重建的 Xsens cadence |
| [`pilot/results/xsens_rebuild_check.json`](pilot/results/xsens_rebuild_check.json) | 重建比較（中位差 0.57、最大 2.10、r=.997） |
| [`pilot/figures/deck/`](pilot/figures/deck/) | 簡報用無標題圖 |

### 2.3 程式

| 檔案 | 內容 |
|---|---|
| [`build_pilot_deck.py`](build_pilot_deck.py) | **現行** 20 頁簡報產生器；LaTeX 公式轉圖、版面、文案、色彩、字型 |
| [`build_deck.py`](build_deck.py) | **歷史參考**：舊版 20 頁簡報產生器 |
| [`pilot/analyze.py`](pilot/analyze.py) | 主分析：重採樣、帶通、峰值、受試者聚合、臨床相關 |
| [`pilot/extra_analysis.py`](pilot/extra_analysis.py) | B0/B1 前處理比較、fusion ceilings |
| [`pilot/build_xsens.py`](pilot/build_xsens.py) | BVH forward kinematics → 踝高度極小值 → cadence |
| [`pilot/final_figs.py`](pilot/final_figs.py) | 權威數字 + 文件用圖 |
| [`pilot/deck_figs.py`](pilot/deck_figs.py) | 簡報用無標題圖 |

---

## 3. 20 頁與秒數

> 以下秒數屬於舊版 `簡報_2026-11-18`；現行 `先導提案_2026-11-18` 的逐頁講稿與時間分配見 [`講稿_先導提案_8分鐘.md`](講稿_先導提案_8分鐘.md)。

| # | 主題 | 秒 | 累計 |
|---:|---|---:|---:|
| 1 | 標題 | 6 | 0:06 |
| 2 | 問題 | 16 | 0:22 |
| 3 | 技術路線 | 14 | 0:36 |
| 4 | 四篇文獻 | 18 | 0:54 |
| 5 | Ng 2020 | 18 | 1:12 |
| 6 | TOAGA | 18 | 1:30 |
| 7 | 三個裂縫 | 16 | 1:46 |
| 8 | 先導研究設計 | 22 | 2:08 |
| 9 | 結果一：模型分歧 | 26 | 2:34 |
| 10 | 結果二：對 Xsens | 36 | 3:10 |
| 11 | 結果三：信心度 | 26 | 3:36 |
| 12 | RQ 與假設 | 26 | 4:02 |
| 13 | 方法總覽 | 32 | 4:34 |
| 14 | 前處理 | 18 | 4:52 |
| 15 | 校正＋運動學校驗 | 24 | 5:16 |
| 16 | 共識可靠度模型 | 24 | 5:40 |
| 17 | 光流 | 20 | 6:00 |
| 18 | 實驗設計 | 30 | 6:30 |
| 19 | 評估與目標 | 26 | 6:56 |
| 20 | 時程、風險、結論 | 30 | 7:26 |

**總計：** 446 秒（7:26），緩衝 34 秒到 8:00。

---

## 4. 關鍵數字與出處

| 數字 | 意義 | 出處 |
|---:|---|---|
| **11.9** | 116 段三模型交集，逐段 cadence range 的平均 | `deck_numbers.json` → `cross_model_range_mean` |
| **89.2** | 最差單段 cadence range | `cross_model_range_max_clip` |
| **28.6** | 14 位受試者中位數後的最大 range | `cross_model_range_max_subject` |
| **9.6** | 14 位受試者中位數後的平均 range | `cross_model_range_mean_subject` |
| **1.9 / 0.9 / 11.0** | AlphaPose／Detectron／OpenPose 對 Xsens 的 MAE | `xsens_agreement` |
| **.988 / .995 / .312** | 同上，Pearson r | `xsens_agreement` |
| **0.76 / 0.85 / 0.26** | AlphaPose／OpenPose／Detectron 平均踝信心 | `conf_mean` |
| **ρ = .07, p = .45, n = 116** | OpenPose 信心 vs 共識偏離 | `op_conf_vs_dev` |
| **1.41 / 4.44 / 0.89** | median3／mean3／oracle MAE | `extra_numbers.json` |
| **11 / 14** | Xsens 可用受試者 | `n_xsens` |
| **83 / 394** | 缺 `RAnkle_conf` 的檔案 | `missing_rconf_files` |

> **層級要說清楚：** 11.9 與 89.2 是 clip-level；28.6 與 9.6 是 subject-level。不要把 28.6 說成「同一段影片」。

---

## 5. 重建指令

### 5.1 Pilot

```bash
export TOAGA_ROOT=/path/to/toaga
cd docs/proposal-2026-11-18/pilot

python analyze.py        --root "$TOAGA_ROOT"
python extra_analysis.py --root "$TOAGA_ROOT"
python build_xsens.py    --root "$TOAGA_ROOT"
python final_figs.py     --root "$TOAGA_ROOT"
python deck_figs.py      --root "$TOAGA_ROOT" --out figures/deck
```

`analyze.py` 會產生中間檔（`sequence_features.csv`、`subject_features.csv` 等）；`final_figs.py` 讀這些檔並輸出 `deck_numbers.json`。若只重跑 `final_figs.py`，需要先有中間檔。

### 5.2 簡報

```bash
cd docs/proposal-2026-11-18
uv run python build_pilot_deck.py

# PDF 備份
libreoffice --headless --convert-to pdf --outdir . 先導提案_2026-11-18.pptx
```

公式由 `pdflatex` 產生 PDF 後，以 `pdftocairo` 轉成 PNG 再嵌入 PPTX；重建環境需要 TeX Live（`standalone`、`amsmath`）與 poppler-utils。

簡報圖來自 `pilot/figures/deck/`；若要改圖，先跑 `deck_figs.py`，再跑 `build_pilot_deck.py`。

### 5.3 雜湊檢查

```bash
cd docs/proposal-2026-11-18
sha256sum build_pilot_deck.py 先導提案_2026-11-18.pptx 先導提案_2026-11-18.pdf
```

完整清單見 `pilot/MANIFEST.md`。每次重建簡報或 PDF，請同步更新 manifest 的雜湊。

---

## 6. 已知邊界（報告時要一起說）

1. **相機與 Xsens 沒有同步**：只比較聚合 cadence 與 step-time 分布，不做 event-by-event。
2. **top / bottom 沒有同步**：不做跨視角一致性 endpoint。
3. **11 位 Xsens 可用**：3 位校正失敗；不做次組宣稱。
4. **83/394 缺 `RAnkle_conf`**：改用 `LAnkle_conf` 或標記，需敏感度分析。
5. **`GaitVariables.m` 互動式且不完整**：B0 是文件化 reimplementation，不是原稿逐行執行。
6. **先導研究是描述性**：沒有訓練／測試切分、沒有調參；不能當 out-of-sample 效能。
7. **沒有相機校正**：cadence 是 scale-invariant，所以可當 primary；步長、步寬不在 primary。
8. **公開 `Table1.xlsx` 沒有 MMSE**：論文方法有做，但 released table 沒有；不插補、不推測。

---

## 7. 未 commit 說明

- 這個資料夾目前是 **untracked working tree**，沒有 commit。
- `data/` 沒有變動；原始影片、frames、pose dumps 不在 repo 內。
- 報告結束後再決定是否 commit；commit 前請確認：
  - `git status --short` 只有 `docs/proposal-2026-11-18/`；
  - 沒有 `data/`、影片、個資或 `.env`；
  - `pilot/MANIFEST.md` 的雜湊與檔案一致。

---

## 8. 最後更新

- 2026-11-16：建立索引；修正 11.9／89.2／28.6 的層級標示；新增 Q&A 與兩天清單；重新輸出 PDF。
- 2026-11-16：簡報文字改寫為白話版，補充核心技術（深度學習／影像處理）與 TOAGA 資料集說明；文字顏色改為深色中性灰與深紅，避開咖啡色；同步重建 PPTX／PDF 與 manifest 雜湊。
- 2026-11-16：簡報全部文字放大 4pt；「Pilot」改為「先導研究（Pilot）」，第 2 頁定義、第 5 頁說明不是正式實驗；修正放大後的版面重疊並重建 PPTX／PDF。
