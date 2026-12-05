# 07 — 25 頁期末報告與 deck QA（Must）

**What to build:** 把三幕故事做成 25 頁、10 分鐘的期末報告：11 個段落、三幕 3／3／4、90% 取捨在逐人頁、權重探索 1 頁、跨相機與共同失效 1 頁；每頁有 takeaway 與 speaker notes；資料頁視覺至少 40%；所有數字來自 deck numbers。

**Blocked by:** 06 — 10 分鐘講稿、Q&A 與排練檢查（Must）

**Status:** ready-for-agent

- [ ] 25 頁、11 段落、三幕 3／3／4；目錄頁碼與實際起始頁一致。
- [ ] 90% 取捨在逐人頁；權重探索主故事 1 頁；跨相機與共同失效主故事 1 頁；完整細節在備份與問答。
- [ ] 每頁有 takeaway；成果區段數字有 speaker notes 來源；沒有硬編碼測量值。
- [ ] 報告不出現 G1／G2／G3／G4、「第二次」、診斷／跌倒預測／治療／外部驗證宣稱。
- [ ] 無 placeholder、空文字框、溢出；PDF 與 PPTX 都是 25 頁；資料頁視覺至少 40% 面積。
- [ ] QA 檢查抓到注入的錯誤 coverage／數字；隱私檢查通過；375／768／1024／1440 預覽無重疊、裁切或意外水平滾動。
- [ ] 使用 canonical report、visuals、speaker script；缺檔或 stale 時 fail closed；`uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
