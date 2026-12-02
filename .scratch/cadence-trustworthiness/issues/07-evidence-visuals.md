# 07 — 證據圖表與 visual asset registry（Must）

**What to build:** 從 canonical 資料產生 deck 需要的所有視覺素材：資料圖、資料結構圖、synthetic skeleton；建立 visual_assets.json 與 QA，確保每張圖有來源、n、單位、alt text，且沒有可識別影像。

**Blocked by:** 06 — ReportData 與 deck_numbers 單一來源（Must）

**Status:** ready-for-agent

- [ ] A 類 canonical 圖至少包含：MAE dot plot＋CI、per-subject errors、Bland–Altman、calibration bins、coverage curve、stress family plot、window curve、agreement scatter、transport dumbbell、dataset readiness matrix。
- [ ] B 類資料結構圖至少包含：資料夾樹、CSV 表頭＋synthetic／redacted rows、JSON schema／manifest 範例；不得貼真實 participant row。
- [ ] C 類 synthetic skeleton／overlay 由 fixture 產生、deterministic、標示 illustrative。
- [ ] 每個素材有 id、section、type、source、license、SHA256、alt text、synthetic flag；visual_assets.json 可被驗證。
- [ ] QA 在缺區段視覺、檔案不存在、alt text 為空、授權不明、含可識別影像時 fail。
- [ ] 每張資料圖有單位、n、來源、文字 takeaway；不用 3D 或裝飾性 gradient。
- [ ] 測試涵蓋 registry 驗證與 QA failure cases。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
