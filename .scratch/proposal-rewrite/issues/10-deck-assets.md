# 10 — 簡報資產

**What to build:** 產生 23 頁簡報所需的公式 PNG、概念圖與資料圖，並提供一個協調腳本重產全部資產；簡報 build 只讀 PNG，不依賴 Draw.io 或 LaTeX。

**Blocked by:** 09 — Image-level 壓力測試.

**Status:** ready-for-agent

- [ ] 公式以 LaTeX 撰寫、`pdflatex` 編譯、`pdftoppm` 輸出 600 dpi PNG，背景 `#F6F4EF`；`.tex` 與 PNG 都進 git
- [ ] 公式至少包含：cadence、ACF、可靠度目標、`σ̂`、融合權重、weighted median、ESS、MAE 與 Pearson r
- [ ] 每個公式頁備妥符號表內容：符號、定義、單位／範圍三欄
- [ ] Draw.io 概念圖 7 張：五階段架構、前處理流程、光流原理、可靠度特徵、融合變數、外部驗證流程、三週甘特圖；`.drawio` 與 PNG 都進 git
- [ ] Matplotlib 資料圖：模型差異點圖、confidence 散點、coverage–error 曲線、校準圖、壓力測試長條圖
- [ ] 資料圖只讀結果 JSON，不硬編碼數字；座標軸有單位，數字 tabular 對齊
- [ ] Node 協調腳本可一個指令重產全部資產；缺檔時回報失敗
- [ ] 簡報 build 不呼叫 Draw.io 或 LaTeX；Draw.io AppImage 不進 git
- [ ] 色彩使用既有 PAPER／INK／TEAL／ORANGE／GOLD／MUTED／RULE；同一意義只用一種顏色
- [ ] 每張圖有 caption、來源註與一句文字摘要
