# 04 — 報告資料契約與 25 頁結構（Must）

**What to build:** 把校準、權重與風險條件式結果接進 typed report data，建立 11 個段落、25 頁的期末報告結構；所有新數字進 deck numbers 並保留 provenance；缺檔、dirty 或 design incomplete 一律 fail closed。

**Blocked by:** 03 — 風險條件式校準（Should）

**Status:** ready-for-agent

- [ ] 新增 `calibration` 與 `weights` typed 面板；88 段主要與 97 段靈敏度的 key 分開，不互相覆蓋。
- [ ] 段落順序為封面、目錄、背景、動機、目的、方法、三幕、最終研究成果、結論、參考文獻、謝謝；共 11 個段落。
- [ ] 25 頁計畫：三幕 3／3／4 頁，最終研究成果 3 頁；目錄頁碼與實際起始頁一致。
- [ ] 每個新數字記錄來源 artefact、run_id、欄位路徑、SHA256；找不到來源就 fail，不產生預設數字。
- [ ] report payload 可往返；fixture 測試覆蓋新面板、段落、TOC、25 頁與缺檔／dirty fail-closed。
- [ ] 不把 88 段與 97 段混在同一個 key；不把 exploratory 權重結果標成主要 claim。
- [ ] 既有 report、deck、speaker script 的 consumers 全部更新到新段落與頁數；沒有殘留舊段落名稱或舊頁數。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
