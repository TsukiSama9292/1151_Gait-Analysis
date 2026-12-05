# 06 — 10 分鐘講稿、Q&A 與排練檢查（Must）

**What to build:** 把 25 頁報告的故事寫成 570 秒（9:30）的講稿，留 30 秒緩衝；逐段秒數加總正確；Q&A 至少 12 題，含臨床邊界、外部驗證、11 人樣本、權重負結果的短答；未實測前維持 draft。

**Blocked by:** 05 — 校準與權重視覺（Must）

**Status:** ready-for-agent

- [ ] 總預算 570 秒，分段秒數加總 570；工具估算落在目標內；buffer 30 秒。
- [ ] Q&A 至少 12 題；每題有短答與邊界句；不出現診斷、跌倒預測、治療建議或外部驗證宣稱。
- [ ] 講稿數字只透過 report 的 `number_text` 取得；與 deck 共用 deck numbers；沒有未審計的測量值。
- [ ] 不使用 G1／G2／G3／G4 或「第二次」框架；人名、單位、相機視角與 calibration 狀態正確。
- [ ] `check_rehearsal` 接受 570–600 秒；低於 570 或高於 600 fail；沒有實測時 `rehearsal.status=pending_human`、artifact 維持 draft。
- [ ] 產出 speaker script artifact、manifest、`docs/speaker-script.md` 與 `docs/qa.md`；`uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈。
