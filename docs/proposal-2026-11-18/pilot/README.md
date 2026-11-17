# Pilot 分析包 — TOAGA baseline 與可靠度診斷

這個資料夾是 2026-11-18 專題提案的 **pilot 分析**，用來回答三件事：

1. 三個公開姿態模型（AlphaPose、OpenPose、Detectron）在同一個高齡者資料集上，cadence 差多少？
2. 這些差異是隨機雜訊，還是可預測的系統性偏差？
3. 原始信心分數能不能當成跨模型的可靠度權重？

> 這不是正式實驗。沒有訓練／測試切分、沒有調參、沒有預註冊分析計畫。它的角色是 **可行性證據與變異數估計**，不是假設檢定。正式實驗的設計見 `../研究計畫共識書.md`。

---

## 1. 資料來源

| 項目 | 內容 |
|---|---|
| 資料集 | The Toronto Older Adults Gait Archive（TOAGA） |
| 論文 | Mehdizadeh et al., *Scientific Data* 9:398, 2022 |
| DOI | [10.1038/s41597-022-01495-z](https://doi.org/10.1038/s41597-022-01495-z) |
| 資料授權 | CC0 |
| 論文授權 | CC BY 4.0 |
| 受試者 | 14 位高齡者（86.7 歲，75–99；11 女 / 3 男） |
| 攝影 | 2 機位（top / bottom），1080p、30 fps；兩機位**沒有同步** |
| 姿態模型 | AlphaPose、OpenPose、Detectron（資料集已附 pose CSV） |
| Xsens | 14 位都有紀錄，但 3 位校正失敗；**11 位可用**，100 Hz |
| 同步 | 相機與 Xsens **沒有硬體同步** |

### 必要輸入

```
<TOAGA_ROOT>/
├── Table1.xlsx
├── GaitVariables.m                  # 只作為 B0 的參考，不直接執行
├── pose/Pose Tracking/
│   ├── Alphapose/OAW01/*.csv
│   ├── Detectron/OAW01/*.csv
│   └── OpenPose/OAW01/*.csv
├── xsens/Xsens/
│   ├── OAW01.bvh
│   ├── OAW01.csv
│   └── ...
└── results/                         # 腳本輸出
```

下載檔案的 SHA256 見 `MANIFEST.md`。原始影片沒有下載，也不需要：這個 pilot 只使用 released pose CSV、Table1 與 Xsens BVH/CSV。

---

## 2. 環境

此分析包在以下環境驗證：

| 套件 | 版本 |
|---|---|
| Python | 3.12.3 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| pandas | 3.1.1 |
| matplotlib | 3.11.2 |

字型使用 `Noto Sans CJK TC`（簡報圖）；如果系統沒有這個字型，圖上的中文會變成方塊，但數值不受影響。

此資料夾是 standalone 分析，不新增 `requirements.txt`，以免與 repo 的 `pyproject.toml` / `uv.lock` 形成第二套依賴來源。若要在 repo 環境重跑，請用 `uv run python` 並確認上述套件已在鎖檔中。

---

## 3. 重跑順序

```bash
export TOAGA_ROOT=/path/to/toaga

python analyze.py        --root "$TOAGA_ROOT"
python extra_analysis.py --root "$TOAGA_ROOT"
python build_xsens.py    --root "$TOAGA_ROOT"
python final_figs.py     --root "$TOAGA_ROOT"
python deck_figs.py      --root "$TOAGA_ROOT" --out figures/deck
```

| 腳本 | 產出 | 說明 |
|---|---|---|
| `analyze.py` | `sequence_features.csv`、`subject_features.csv`、`excluded.csv`、`cross_view.csv`、`cross_model.csv`、`subject_clinical.csv`、`summary.json` | 重採樣、帶通、峰值、受試者聚合、臨床相關 |
| `extra_analysis.py` | `b0_b1_sequences.csv`、`b0_b1_subject.csv`、`extra_numbers.json` | B0/B1 前處理比較、fusion ceilings |
| `build_xsens.py` | `subject_xsens_rebuilt.csv`、`xsens_rebuild_check.json` | 從 BVH 做 FK、踝高度極小值、步幅，重建 Xsens cadence |
| `final_figs.py` | `deck_numbers.json`、`fig1`–`fig5`（有標題版） | 簡報數字的權威來源 |
| `deck_figs.py` | `figures/deck/fig1`–`fig5`（無標題版） | 給 PPT 用；標題由投影片承擔 |

`final_figs.py` 與 `deck_figs.py` 都讀 `$TOAGA_ROOT/results/subject_xsens.csv`。這個檔是 **frozen reference table**，已附在本包的 `results/`；第一次重跑前，先把它複製到資料根目錄：

```bash
mkdir -p "$TOAGA_ROOT/results"
cp results/subject_xsens.csv "$TOAGA_ROOT/results/"
```

`build_xsens.py` 會 independent 重建並輸出比較，不會覆蓋這張表。理由見 §5。

---

## 4. 關鍵數字

以下數字全部來自 `results/deck_numbers.json` 與 `results/extra_numbers.json`。

### 4.1 Cadence 與跨模型分歧

| 模型 | Cadence 平均 ± SD（步／分，subject-level） | Clip 最大值 |
|---|---:|---:|
| AlphaPose | 108.8 ± 10.4 | 128.6 |
| Detectron | 108.0 ± 9.8 | 128.6 |
| OpenPose | 116.7 ± 11.0 | 200.0 |

- 116 段三模型交集：逐段平均差距 **11.9 步／分**
- 最差單段：**89.2 步／分**（OpenPose 200 vs 另兩模型 111–118）
- 受試者層級最大差距：**28.6 步／分**（每位受試者取中位數後）
- 跨模型平均 SD：**6.65 步／分**
- OpenPose：**10/125** 段 >140、**4** 段 >160、最高 **200**
- **4 位**受試者偏離另兩個模型 >10 步／分

> 11.9 與 89.2 是 clip-level；28.6 是 subject-level。簡報與共識書已分開標示，避免把 28.6 說成「同一段影片」。

### 4.2 對 Xsens（n = 11）

| 模型 | Pearson r | MAE（步／分） |
|---|---:|---:|
| AlphaPose | .988 | 1.9 |
| Detectron | .995 | 0.9 |
| OpenPose | .312 | 11.0 |

### 4.3 信心度

| 模型 | 平均踝關節信心度 |
|---|---:|
| AlphaPose | 0.76 |
| OpenPose | 0.85 |
| Detectron | 0.26 |

- OpenPose 信心度 vs 偏離共識：Spearman **ρ = 0.07**、**p = 0.45**、**n = 116**
- 注意：這是「信心 vs 跨模型共識偏離」，不是「信心 vs Xsens 真值誤差」；後者是 H1b 要測的
- 三個模型的信心尺度不同，不能直接加權

### 4.4 前處理與融合天花板

| 模型 | B0 MAE | B1 MAE |
|---|---:|---:|
| OpenPose | 10.36 | 11.00 |
| AlphaPose | 3.16 | 1.92 |
| Detectron | 2.62 | 0.93 |

| 融合方式 | MAE（步／分） |
|---|---:|
| mean3 | 4.44 |
| median3 | 1.41 |
| oracle best single | 0.89 |

> `oracle` 是每位受試者挑最好的單一模型，**不可部署**；它只表示「如果選對了，天花板在哪」。

### 4.5 Xsens 重建檢查

`build_xsens.py` 用 BVH forward kinematics + 踝高度極小值重建 cadence，與 frozen reference table 比較：

| 指標 | 數值 |
|---|---:|
| 可比受試者 | 11 |
| 中位絕對差 | **0.57 步／分** |
| 最大絕對差 | **2.10 步／分** |
| Pearson r | **0.997** |

這表示 frozen table 不是黑箱：獨立重建的結果與它高度一致。

---

## 5. 已知偏差與限制

這些不是附註，是解讀數字時必須一起看的邊界。

1. **Xsens reference table 是 frozen 的。** `subject_xsens.csv` 是 deck 使用的參考表；`build_xsens.py` 是獨立重建，兩者中位差 0.57 步／分、最大 2.10。deck 的數字使用 frozen table，以保持與已完成簡報一致；重建檔 `subject_xsens_rebuilt.csv` 已附上，差異不改變任何結論。
2. **相機與 Xsens 沒有同步。** 因此只能比較**聚合 cadence** 與**步時間隔的分布**（中位數、IQR），不能做 event-by-event 配對，也不能宣稱 frame-level 3D 真值。
3. **top / bottom 兩機位沒有同步。** 因此不做跨視角一致性 endpoint；`cross_view.csv` 只是探索性描述，不能當成同步驗證。
4. **83/394 個檔案缺 `RAnkle_conf`。** 分析改用 `LAnkle_conf` 或標記；這不是「全部可用」。正式實驗要加缺值敏感度分析。
5. **時戳不是等間距。** pose CSV 會掉幀；所有時序特徵都先重採樣到 30 Hz。正式實驗要記錄原始 dt 分布，並做「不重採樣」敏感度分析。
6. **`GaitVariables.m` 不是可直接重現的腳本。** 它是互動式（`uigetfile`），且原始碼不完整（`Rsteptime`、`Lsteptime`、`l` 未定義）。B0 是文件化的 reimplementation，不是原稿逐行執行。
7. **11 段被排除。** 原因都是 `no_periodicity`；這會讓「383 段」成為 conditional on usable clip，而不是全資料。
8. **Pilot 沒有訓練／測試切分、沒有調參。** 所有數字是描述性；不能當成 out-of-sample 效能。
9. **信心尺度不同。** AlphaPose 0.76、OpenPose 0.85、Detectron 0.26 不代表可靠度排序；它們是不同模型的輸出介面。
10. **樣本小。** 14 位、11 位 Xsens；不做次組宣稱，也不做正式 power calculation。
11. **沒有相機校正。** cadence 是 scale-invariant，所以可作為 primary endpoint；步長、步寬等空間量不在這個 pilot 的 primary 範圍。
12. **公開 `Table1.xlsx` 沒有 MMSE 欄位。** 論文方法有做 MMSE，但 released table 沒有；本分析不使用 MMSE，也不推測。

---

## 6. 檔案地圖

```
pilot/
├── analyze.py                 # 主分析
├── extra_analysis.py          # B0/B1 + fusion ceilings
├── build_xsens.py             # Xsens BVH → cadence 重建
├── final_figs.py              # 權威數字 + 有標題圖
├── deck_figs.py               # 無標題圖（PPT 用）
├── results/
│   ├── deck_numbers.json      # 簡報數字（權威）
│   ├── extra_numbers.json     # B0/B1、fusion ceilings
│   ├── excluded.csv           # 11 段排除清單
│   ├── subject_xsens.csv      # frozen reference table（deck 用）
│   ├── subject_xsens_rebuilt.csv
│   └── xsens_rebuild_check.json
├── figures/                   # 有標題版（文件用）
│   └── deck/                  # 無標題版（PPT 用）
└── MANIFEST.md                # SHA256、指令、環境
```

---

## 7. 引用

若使用這個分析包，請引用：

- Mehdizadeh, S., Nabavi, H., Sabo, A., Arora, T., Iaboni, A., & Taati, B. (2022). The Toronto Older Adults Gait Archive: video and 3D inertial motion capture data of older adults' walking. *Scientific Data*, 9, 398. https://doi.org/10.1038/s41597-022-01495-z
- Cao, Z., Hidalgo, G., Simon, T., Wei, S.-E., & Sheikh, Y. (2021). OpenPose: Realtime Multi-Person 2D Pose Estimation Using Part Affinity Fields. *IEEE TPAMI*, 43(1), 172–186. https://doi.org/10.1109/TPAMI.2019.2929257
- Ng, K.-D., et al. (2020). Measuring Gait Variables Using Computer Vision to Assess Mobility and Fall Risk in Older Adults With Dementia. *IEEE JTEHM*, 8, 2100609. https://doi.org/10.1109/JTEHM.2020.2998326
