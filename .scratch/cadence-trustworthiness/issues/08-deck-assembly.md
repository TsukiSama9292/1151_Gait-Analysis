# 08 — 主題式 deck 組裝（Must）

**What to build:** 用 ReportData 與 visual assets 產生 PPTX＋PDF 的主題式期末報告：十個區段、20–27 頁、區段名稱當標題、TOC 頁碼正確、每頁有 takeaway 與來源、沒有硬編碼數字或 placeholder。

**Blocked by:** 07 — 證據圖表與 visual asset registry（Must）

**Status:** ready-for-agent

- [ ] PPTX 與 PDF 都含十個區段；除首頁與尾頁外，每頁標題直接使用區段名稱。
- [ ] 頁數落在 20–27；TOC 頁碼與實際頁碼一致；PDF 與 PPTX 頁數一致。
- [ ] 所有數字來自 deck_numbers.json；number audit 通過，沒有硬編碼數字。
- [ ] 每個內容區段至少一張視覺；每張圖有 alt text、圖說、來源；data chart 另需 n 與單位，schematic 不宣稱 sample size 或單位。
- [ ] Speaker notes 為成果與 transport 區段的數字提供來源。
- [ ] QA 抓到 placeholder、文字溢出／裁切、缺視覺、頁數不一致、TOC 不一致。
- [ ] 測試涵蓋 fake ReportData 建 deck 與 QA failure cases。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
