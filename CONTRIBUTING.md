# 參與貢獻

本專案是高齡者步態分析的研究與測量工具，不是臨床工具。貢獻程式碼、文件或分析前，請先閱讀 `README.md`、`DATA_USE.md` 與 `AGENTS.md`。

## 開發環境

- 使用 Python 3.12 與 `uv`；`pyproject.toml` 與 `uv.lock` 是唯一依賴來源，不要引入 pip、poetry、conda 或第二份鎖定檔。
- 首次設定與同步環境：

```bash
uv sync
```

- 需要 Node.js 時只用來執行既有的文件與機密掃描腳本，不新增前端建置流程。
- 若環境沒有 LibreOffice 或 PDF（可攜式文件格式）工具，相關測試會明確跳過；回報時要說明哪些檢查沒有執行，不得假裝通過。

## 品質檢查

提交任何變更前，請在乾淨的環境執行以下檢查並確認全部通過：

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
node scripts/check-tracked-secrets.cjs
```

若改動分析管線、幾何或指標，請在小型片段或合成 fixture（測試資料）上跑一次小型煙霧測試（smoke test）。若改動報告、視覺、講稿、簡報或論文產生器，請重新產生對應 manifest（產出清單），並確認 `git_dirty` 為 false 且輸出的雜湊與文字來源一致。若環境缺少 PDF 轉檔工具，請在 Pull Request（拉取請求）說明跳過的測試與原因。

## 分支與 Pull Request（拉取請求）流程

1. 先確認工作樹乾淨並同步遠端主線：`git status --short`、`git fetch origin`，再從最新的 `origin/main` 建立分支。
2. 分支名稱使用 `<類型>/<簡短主題>`，例如 `feat/cadence-interval` 或 `fix/manifest-hash`；不要在 `main` 直接開發。
3. 小步提交，commit subject 使用英文祈使句，內容說明為何修改、修改了什麼、跑過哪些檢查。程式識別字、API（應用程式介面）、檔名與 commit subject 維持英文；人類可讀文件與說明使用繁體中文（臺灣）。
4. 一個人類可讀交付物或分析變更完成後，先跑品質檢查與相關測試，再送出 Pull Request。Pull Request 描述需包含：問題背景、變更摘要、影響的交付物或資料契約、實際執行的檢查指令與結果、以及任何未執行或跳過的檢查。
5. Pull Request 需通過至少一位維護者審查；審查通過且檢查全綠後才可合併。不要繞過 commit hook，也不要把未通過檢查的變更合併到主線。
6. 本專案目前沒有 CI（持續整合）流程；上述檢查是每位貢獻者提交前必須自行完成的門檻。

## 資料、隱私與機密規則

完整資料治理、同意與保留期限規範見 `DATA_USE.md`；貢獻時至少遵守：

- **除已記錄的凍結例外外，不得提交參與者資料。** 原始影片、影格、姿勢原始檔、嵌入向量、可辨識衍生資料與任何識別資訊都不可進版控；`data/` 除 `data/README.md` 外由 `.gitignore` 排除，參與者資料應留在受控儲存位置。既有版本控制中少數去識別、匿名的公開資料集凍結衍生 CSV（逗號分隔值，包含參與者層級與片段層級）屬已記錄例外，詳見 `DATA_USE.md`，不得新增同類檔案。
- **不得提交機密資訊。** 不要提交 `.env`、憑證、權杖、私鑰或任何存取密碼；`.env.example` 只能放占位符。提交前務必執行 `node scripts/check-tracked-secrets.cjs`。
- 不在程式碼、日誌（log）、Issue（問題單）、Pull Request、commit message 或提示詞中貼上參與者資料或可識別資訊；參與者一律使用匿名編號，身分對照表留在倉庫之外。
- 不得重新散布外部資料集（例如 TOAGA（多倫多高齡者步態資料庫）、Health & Gait（公開步態資料集））；外部資料集各自受其授權條款約束。
- 產生的 PPTX 格式簡報檔、PDF 與 DOCX 格式 Word 文件檔二進位不進版控，只提交文字來源、manifest 與可重建的設定。
- 不得把研究結果寫成診斷、跌倒預測、治療建議或外部驗證；新增文件與圖表需保留品質旗標、不確定性與限制。

## 文件與代理規則

根目錄 `AGENTS.md` 由 `.opencode/prompts/` 的片段自動產生，不要直接手改；請修改片段後執行：

```bash
node scripts/build-agents-md.cjs
```

一般文件修改請同步更新 `README.md`、對應的功能（feature）規格文件（完成後封存於 `.scratch/archive/`）與相關測試，避免文件與實際輸出分叉。
