# 06 — ReportData 與 deck_numbers 單一來源（Must）

**What to build:** 建立 typed ReportData 與 deck_numbers.json，讓 deck 的每個數字都能追溯到 canonical artifact；缺來源、dirty、或狀態不一致時 builder 直接 fail，不產生看起來完整的 deck。

**Blocked by:** 05 — 跨模型一致與 common-mode（Should）

**Status:** ready-for-agent

- [ ] ReportData 覆蓋十個區段：cover、toc、purpose、motivation、methods、results、limitations、conclusion、references、closing；每段有區段名稱、內容、來源。
- [ ] TOC entries 含各內容區段起始頁碼，由 builder 依最終頁數計算，不硬編碼。
- [ ] deck_numbers.json 的每個數值欄位記錄來源 artifact、run_id、field path；找不到來源就 fail。
- [ ] Builder 在 required artifact 缺失、git_dirty=true、gate 狀態缺失、或 Should panel 啟用但沒有 canonical result 時 fail。
- [ ] Should panel 有明確 enable／disable 設定；disabled panel 要被記錄，不能靜默省略。
- [ ] 測試用 fake canonical artifacts 涵蓋成功、缺失、dirty、不一致、disabled panel。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
- [ ] 若 03–05 有任一降級，本票仍可從前一張綠燈狀態開始，並在 deck data 記錄該 panel disabled。
