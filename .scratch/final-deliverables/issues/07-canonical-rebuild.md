# 07: 單一重建路徑與 canonical 編排

**What to build:** 把新的 22 頁簡報、完整講稿與 5 頁論文接進單一重建路徑。簡報子命令改為產生 20 分鐘版本，輸出檔名為「期末報告_20分鐘_YYYY-MM-DD.pptx」；論文子命令輸出「成果報告書_YYYY-MM-DD.docx」。`gait canonical` 的順序加入論文步驟，依序重建報告資料、視覺、講稿、簡報與論文；任何一步失敗就停止，不留半成品。所有 manifest 以原子方式寫入，記錄程式版本、設定、輸入與輸出雜湊、`git_dirty`；canonical 發布拒絕髒工作樹。更新指令說明與相關文件，確認舊的 25 頁版本不再被當成 canonical，PPTX、PDF、DOCX 仍不進版控。

**Blocked by:** 03. 反 AI slop 視覺系統與全部圖表; 04. 22 頁完整逐字講稿與問答; 05. 5 頁純中文研討會論文; 06. README 與 MIT 開源整備.

**Status:** ready-for-agent

## Skills to load

這一張要驗證簡報與論文都能從指令重建，開始前先載入：

- `pptx`：檢查重新產生的 22 頁 PPTX、備忘稿、頁數與檔名。
- `docx`：檢查重新產生的 5 頁 DOCX、頁面設定與圖表。
- `pdf`：檢查 PPTX 與 DOCX 轉出的 PDF 是否完整、頁數正確。
- `frontend-slides`：確認整份簡報的節奏與頁序在重建後沒有走鐘。

- [ ] `gait deck` 產生 22 頁、20 分鐘版本，檔名為「期末報告_20分鐘_YYYY-MM-DD.pptx」，並同步產生 PDF。
- [ ] `gait paper` 產生 5 頁 DOCX，檔名為「成果報告書_YYYY-MM-DD.docx」，並以 PDF 檢查頁數。
- [ ] `gait canonical` 依序執行報告資料、視覺、講稿、簡報與論文；每一步都使用同一份 canonical 報告版本。
- [ ] 任一階段失敗就停止，回傳具名錯誤，不留下看似成功的半成品、舊 manifest 或誤導性的輸出。
- [ ] 所有輸出與 manifest 以原子方式寫入；manifest 記錄程式版本、設定、輸入與輸出雜湊、`git_dirty=false`。
- [ ] 髒工作樹不得發布 canonical；錯誤訊息要說明如何處理，而不是默默繼續。
- [ ] 指令說明、README 與相關文件同步更新；舊 25 頁版本不再被文件或指令稱為 canonical。
- [ ] PPTX、PDF、DOCX 與第三方 skill 目錄都沒有進版控；文字來源、manifest 與開源文件有進版控。
- [ ] 測試涵蓋完整編排順序、論文步驟、檔名、原子寫入、失敗停止、manifest provenance 與乾淨工作樹要求。
