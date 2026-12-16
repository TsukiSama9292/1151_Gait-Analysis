# 06: README 與 MIT 開源整備

**What to build:** 把 README 改成繁體中文主體，讓第一次看到專案的人能在幾分鐘內理解：研究動機與銀髮族關聯、2026-11-18 提案到 2026-12-05 結案的 Before/After、資料來源與分析集、主要結果與限制、交付物清單、重建指令、IEEE 參考文獻，以及資料與隱私邊界。新增 MIT `LICENSE`（著作權人為「2026 Gait-Analysis contributors」）、`CITATION.cff`、`CONTRIBUTING.md` 與資料使用聲明。資料使用聲明要清楚寫出：本專案不是臨床工具、不得用於診斷或跌倒預測、不得重新散布參與者資料、外部資料集各自受其授權條款約束。這次只做最低限度的公開閱讀與合法使用整備，不建立 CI、Issue 模板或 release。

**Blocked by:** 02. IEEE 文獻與誠實研究定位; 05. 5 頁純中文研討會論文.

**Status:** ready-for-agent

## Skills to load

這一張會重塑專案首頁與開源文件，開始前先載入：

- `frontend-design`：決定 README 的資訊層級、掃讀動線與版面節奏。
- `design-taste-frontend`：套用本專案的反 slop 檢查，避免 README 變成模板化的徽章牆或條列堆疊。

- [ ] README 為繁體中文主體，涵蓋研究動機與銀髮族關聯、Before/After、資料來源與分析集、主要結果、限制、交付物、重建指令、IEEE 文獻與隱私邊界。
- [ ] README 的數字、頁數、檔名、指令與研究主張和簡報、論文、講稿一致；不把舊的 25 頁版本稱為 canonical。
- [ ] 新增 MIT `LICENSE`，著作權人為「2026 Gait-Analysis contributors」，內容為標準 MIT 授權文字。
- [ ] 新增 `CITATION.cff`，專案名稱、作者占位符、版本與 README／論文題目一致。
- [ ] 新增 `CONTRIBUTING.md`，說明開發環境、品質檢查、分支與 PR 流程，以及不得提交參與者資料或機密資訊。
- [ ] 新增資料使用聲明，涵蓋非臨床工具、不得診斷或跌倒預測、不得重新散布參與者資料、外部資料集授權與保留期限。
- [ ] `.gitignore` 已排除 DOCX 與四個第三方 skill 目錄；PPTX、PDF、DOCX 二進位都沒有進版控。
- [ ] 沒有建立 CI、Issue 模板、release 或部署流程。
- [ ] 測試涵蓋授權與文件存在、README 必要章節、數字與交付物一致、`.gitignore` 規則，以及公開文件無參與者資料與無內部代號。
