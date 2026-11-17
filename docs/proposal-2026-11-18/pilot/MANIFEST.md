# MANIFEST — 先導研究（Pilot）分析包

**建立日期：** 2026-11-16  
**範圍：** `docs/proposal-2026-11-18/pilot/` 與 `簡報_2026-11-18.pptx`  
**狀態：** working tree，未 commit；原始資料不在 repo 內。

> 這份 manifest 的用途是讓每一個出現在簡報上的數字，都能追溯到「哪個輸入、哪個腳本、哪個輸出」。雜湊值以 SHA256 表示。

---

## 1. 輸入資料（不在 repo 內）

資料集：TOAGA，DOI [10.1038/s41597-022-01495-z](https://doi.org/10.1038/s41597-022-01495-z)。資料 CC0；論文 CC BY 4.0。

| 檔案 | 大小 | SHA256 |
|---|---:|---|
| `PoseTracking.zip` | 49,067,638 bytes | `708b942b910f6f20cbc58e8d4fc2c25002cf82c730c04bcbeed2026430d5b40a` |
| `Table1.xlsx` | 11,712 bytes | `5b9d1e4541c045cc25c452eb719e7438f38408d83e1600a582648a62533c6e24` |
| `Xsens.zip` | 18,202,622 bytes | `5b8452f2b04651ba4f180062226b1b0cd16477f736ae6630aad60fbd46fde635` |
| `GaitVariables.m` | 6,946 bytes | `a6d1684f63f09fe6139230f1d4995b07be6ddd9c4fa840aefca24e5d71134498` |

### 解壓後結構

```
<TOAGA_ROOT>/
├── Table1.xlsx
├── GaitVariables.m
├── pose/Pose Tracking/
│   ├── Alphapose/01..14/*.csv       # 130 個
│   ├── Detectron/01..14/*.csv       # 132 個
│   └── OpenPose/01..14/*.csv        # 132 個
└── xsens/Xsens/
    ├── OAW01.bvh ... OAW14.bvh
    └── OAW01.csv ... OAW14.csv
```

> 原始影片沒有下載；此分析不需要影片。`GaitVariables.m` 只作為 B0 的參考，沒有直接執行（原因見 §5）。

---

## 2. 分析環境

| 項目 | 版本 |
|---|---|
| Python | 3.12.3 |
| numpy | 2.5.5 |
| scipy | 1.18.1 |
| pandas | 3.1.1 |
| matplotlib | 3.11.2 |
| 中文字型 | Noto Sans CJK TC |
| 簡報 | python-pptx；LibreOffice 渲染檢查 |

此分析包沒有新增依賴檔；版本記錄於此，避免與 repo 的 `pyproject.toml` / `uv.lock` 形成第二套來源。

---

## 3. 重跑指令

```bash
export TOAGA_ROOT=/path/to/toaga
cd docs/proposal-2026-11-18/pilot

python analyze.py        --root "$TOAGA_ROOT"
python extra_analysis.py --root "$TOAGA_ROOT"
python build_xsens.py    --root "$TOAGA_ROOT"
python final_figs.py     --root "$TOAGA_ROOT"
python deck_figs.py      --root "$TOAGA_ROOT" --out figures/deck

cd ..
PYTHONPATH=/path/to/python-libs python3 build_deck.py
```

`final_figs.py` 與 `deck_figs.py` 需要 `$TOAGA_ROOT/results/subject_xsens.csv`（frozen reference table）。此檔已附在本包的 `results/`；第一次重跑前，先把它複製到資料根目錄：

```bash
mkdir -p "$TOAGA_ROOT/results"
cp results/subject_xsens.csv "$TOAGA_ROOT/results/"
```

它是由 Xsens 資料產生的參考表，`build_xsens.py` 會 independently 重建並輸出比較結果。所有腳本的輸出會寫到 `$TOAGA_ROOT/results` 與 `$TOAGA_ROOT/figures`；本包的 `results/` 與 `figures/` 是最終挑選、複製的版本。

---

## 4. 程式碼雜湊

| 檔案 | SHA256 |
|---|---|
| `pilot/analyze.py` | `c91b9f727733f9827a1f71a91c338d6e9a647d363ebbec8774bc7364dcf7ffe1` |
| `pilot/extra_analysis.py` | `77c9104f842a6b659de9e69d61e405b89b5abc65d6dbc707ee44fc430a6374d7` |
| `pilot/build_xsens.py` | `e3078cdbb32caf0a90a8edfaef6b64f97757d011474f20351b37f7c530446d54` |
| `pilot/final_figs.py` | `f0d641699f6908b57946949f945dfaed3f13932a10694308f695b05a0a960baf` |
| `pilot/deck_figs.py` | `dd4b03bc15dfd9eab5d040368be1c4edb91d63b80bd58e1db77d417ed5cc9702` |
| `build_deck.py` | `5fd377a6e277f86a3f698cd34fa846c3e57f477184758a7bb909fa681c01374c` |

---

## 5. 輸出雜湊

### 5.1 數字與表格

| 檔案 | SHA256 | 用途 |
|---|---|---|
| `pilot/results/deck_numbers.json` | `aeefed1c6459640a8d5c43e5401ef6a7bbd63f9a96b7625f920a5adbb036b504` | 簡報數字的權威來源（含 clip/subject level 欄位） |
| `pilot/results/extra_numbers.json` | `b486101b07094c42994757289e2bcc0bf6ad7f3beed3a8ad8643421189f86262` | B0/B1、fusion ceilings |
| `pilot/results/excluded.csv` | `8f7aef3cc76f5f482e62b83e5a0c04fcc59fd4c60a2aa831e19ff0b46ffc165b` | 11 段排除清單 |
| `pilot/results/subject_xsens.csv` | `7e593faaca70250e31ca00003c2c60ebb4fb5794c9dca1bdb302e18cb0a3911e` | frozen reference table（deck 用） |
| `pilot/results/subject_xsens_rebuilt.csv` | `0c8ca1ace5c2c17b7b1a3b382ce3b1bc0663d3e99994f60b85208e9aaaa8276a` | BVH 重建結果 |
| `pilot/results/xsens_rebuild_check.json` | `2391135a42f7dad7fbcbb339356e90afe74c77a2a3ed6eb77bcd4d707446e894` | 重建比較 |

### 5.2 圖（文件用，有標題）

| 檔案 | SHA256 |
|---|---|
| `pilot/figures/fig1_confidence_scale.png` | `16f6df7ed9abf17bfee3047cf222bf84d0b87655812ff450a1af86fbefa181e2` |
| `pilot/figures/fig2_cadence_models.png` | `5a71aa50e7ed8752fa64c8ac394cfbe5a900dfb080a9957d91e9d6544bcde4f0` |
| `pilot/figures/fig3_pose_vs_xsens.png` | `d0051422d36057e08ece613a9c4187c8ced3a182edff82ab013e911c51d5773b` |
| `pilot/figures/fig4_confidence_vs_error.png` | `714090d9af25c667505afa64830c63fc384ff73998c3f00a4a9223ec20bbfdc0` |
| `pilot/figures/fig5_preprocess.png` | `b48281c403a4b88335e71c958bb5e719e9e556ab518fd228f9e80639b5ef3d36` |

### 5.3 圖（PPT 用，無標題）

| 檔案 | SHA256 |
|---|---|
| `pilot/figures/deck/fig1_confidence_scale.png` | `59118eaefecdf72b5661d317ed3137e0784dbf0f9ec0ac542b6ab07760f363f0` |
| `pilot/figures/deck/fig2_cadence_models.png` | `030542df0c4a47330cb9fdeaa0863b5e320b61ea3f530d8839a8ef7e00a694ca` |
| `pilot/figures/deck/fig3_pose_vs_xsens.png` | `8442538f98351c5bf8f1ef14d5ce68e3388b5a2001fb341333bf6764ce66bc03` |
| `pilot/figures/deck/fig4_confidence_vs_error.png` | `4e52cebfd751128339e7197f0c109e9422b10c6b5be728a5a9bcdd404b9e7c39` |
| `pilot/figures/deck/fig5_preprocess.png` | `347386a10768a3f39e1cfd2a1b95c1aea49f2108c8472861d756f84227394c59` |

---

## 6. 已知偏差（manifest 版）

1. `subject_xsens.csv` 是 frozen reference table；`build_xsens.py` 是獨立重建，中位差 0.57 步／分、最大 2.10、r = .997。deck 使用 frozen table。
2. 相機與 Xsens 未同步：只比較聚合 cadence 與步時間隔分布；沒有 event-level 配對。
3. top / bottom 未同步：不做跨視角一致性 endpoint。
4. 83/394 個檔案缺 `RAnkle_conf`；改用 `LAnkle_conf` 或標記，需敏感度分析。
5. 時戳不等間距；重採樣到 30 Hz。
6. `GaitVariables.m` 互動式且不完整；B0 是文件化 reimplementation，不是原稿逐行執行。
7. 11 段 `no_periodicity` 被排除；383 段是 conditional on usable clip。
8. 沒有訓練／測試切分、沒有調參；先導研究數字是描述性。
9. 14 位受試者、11 位 Xsens；不做次組宣稱。
10. 沒有相機校正；cadence 是 scale-invariant，空間量不在 primary 範圍。

---

## 7. 簡報與提案文件

| 檔案 | SHA256 | 備註 |
|---|---|---|
| `build_deck.py` | `5fd377a6e277f86a3f698cd34fa846c3e57f477184758a7bb909fa681c01374c` | 20 頁簡報產生器 |
| `簡報_2026-11-18.pptx` | `3fba19349e992908e860ef5e56134c6229bccd6e86366f2af78c86bd062af7b4` | 20 頁、16:9 |
| `簡報_2026-11-18.pdf` | `98bbb59d5b0f2462db2bb404735e86419c2c609f4ea0e87126277377028beb16` | LibreOffice 備份；現場優先開這份 |
| `研究計畫共識書.md` | `9dbd0c79251e7caa3ac50ef0ff9dfcb153b1c1e42eed1f2bb6639a5562aacff5` | 問題、假設、方法、評估、時程 |
| `講稿_8分鐘.md` | `342797d433f52a078f96cbdca0be656f2c31621ca203c183dd3041620a21ca34` | 20 頁逐頁秒數 |
| `QA預答.md` | `ae79d3523cdf00fb73c449af15768aece7cea01538fca386b580b25fdd496483` | 21 題 Q&A |
| `兩天執行清單.md` | `418b29327077d80f067436ed1c7e4c4a2927e619255f19148b2929d6ddc127c0` | 11/17–11/18 執行清單 |
| `README.md` | `93ee85759fb5ea7bbb86f7f35e21fd76782f97b0bc2f35ee17348ce167573c02` | 交付索引 |
| `pilot/README.md` | `c1b9086f666ccb87bf4caa693a8b8ee2e730119fdd31100d11771168164ccff5` | pilot 說明 |

簡報由 `build_deck.py` 產生；圖來自 `pilot/figures/deck/`。每次重建簡報或 PDF 後，相關雜湊會變，請同步更新本表。`pilot/MANIFEST.md` 自身的雜湊不列入，因為寫入後會改變。

---

## 8. 完整性檢查

```bash
cd docs/proposal-2026-11-18
sha256sum -c <<'EOF'
<貼上上面的雜湊清單>
EOF
```

或從 `MANIFEST.md` 手動比對。若任何一個檔案變動，先確認是預期重建，再更新雜湊。
