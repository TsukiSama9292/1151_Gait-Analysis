# 12 — 文件同步與封存

**What to build:** 把共識書、QA、README、pilot README 與 MANIFEST 同步到 v2.0，確認所有數字與簡報一致，將 spec 與工單標記 completed 並封存 feature。

**Blocked by:** 11 — 23 頁簡報與 QA.

**Status:** ready-for-agent

- [ ] 共識書改寫為 v2.0：中性標題、H1／H1b-1／H1b-2／H2、P2 方法、G1–G4／S1–S3、三週時程、已知限制、negative result 規則
- [ ] QA 更新 Q4、Q5、Q9，新增外部驗證、Health&Gait 窗口、P2 與 Detectron 的關係、三週可行性、negative result 問答
- [ ] README 更新檔案地圖、23 頁結構、build 指令、關鍵數字、commit 狀態與 superseded 文件標記
- [ ] Pilot README 標明 exploratory，最終數字改由 `src/` 產生，並保留已知偏差清單
- [ ] MANIFEST 記錄 build script、PPTX、PDF、圖表、`.tex`、`.drawio` 的 SHA256 與重建指令；雜湊在最後一次 build 後更新
- [ ] 共識書、QA、README、簡報的數字逐項對照結果 JSON，無矛盾
- [ ] Spec 與 12 張工單的 `Status:` 改為 `completed`
- [ ] `.scratch/proposal-rewrite/` 以 `git mv` 移至 `.scratch/archive/proposal-rewrite/`
- [ ] `node scripts/check-tracked-secrets.cjs` 通過；`git status` 無影片、frames、pose dumps、participant data 或 secrets
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
- [ ] commit＋push 完成，post-commit gate 通過
