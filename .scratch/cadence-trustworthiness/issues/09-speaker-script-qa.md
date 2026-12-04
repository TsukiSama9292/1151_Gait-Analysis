# 09 — 8 分鐘講稿、Q&A 與計時（Must）

**What to build:** 寫出可實測 7:26–8:00 的逐段講稿與 12 題 Q&A，讓報告者能在 8 分鐘內講完必要證據，且被問到邊界問題時有預先準備的短答。

**Blocked by:** 08 — 主題式 deck 組裝（Must）

**Status:** completed (draft script; human rehearsal pending)

- [x] 講稿依十個區段分配時間，總計 446 秒；另留 34 秒緩衝並記錄。
- [x] 講稿只使用 deck_numbers.json 的數字，不引入新數字。
- [x] 12 題 Q&A 至少涵蓋：為什麼只有 11 位、cross-camera 為何不是 external validation、P2 為何沒有贏、為何不用真實影片、Health&Gait 為何不能測 full scheme、能否臨床使用、common-mode n=1、coverage 不足、G4 CI 跨門檻、Should 降級、可重現性、隱私。
- [ ] 實測排練落在 7:26–8:00；若超時，砍指定內容，不砍證據。
  — 尚未執行：目前沒有人工實測排練可用，artifact 保持 `draft`／`rehearsal.status=pending_human`，工具估算 446 秒不得當成實測。完成排練後以 `--rehearsal-seconds` 重跑才會轉為 `canonical`。
- [x] Speaker notes 與講稿一致，沒有與 deck 矛盾的數字或宣稱。
- [x] QA 將講稿數字與 deck_numbers.json 對照。
- [x] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈（若有新增 script／test）。
