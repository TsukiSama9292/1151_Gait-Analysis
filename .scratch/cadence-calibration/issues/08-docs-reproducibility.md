# 08 — 文件同步與可重現性（Must）

**What to build:** 把新研究同步到 README、references、CONTEXT 與語言政策，重建 AGENTS.md；從 clean checkout 依序重跑 calibration、weights、report、visuals、script、deck，確認 manifest、頁數、數字與隱私邊界一致；公開交付物維持兩份。

**Blocked by:** 07 — 25 頁期末報告與 deck QA（Must）

**Status:** ready-for-agent

- [ ] README 說明兩份公開簡報、25 頁／10 分鐘期末報告、完整重跑指令與 clean-tree 要求。
- [ ] references 補齊新方法的完整書目與 DOI；CONTEXT 更新新名詞與狀態；語言政策改為「給人看的台灣繁體中文、給機器看的英文」，並重建 AGENTS.md。
- [ ] 從 clean checkout 重跑 calibration → weights → report → visuals → script → deck，產物與 committed manifest 一致；canonical run `git_dirty=false`。
- [ ] 公開簡報只有先導提案與期末報告兩份；2026-12-02 舊期末報告不合併；期末報告覆蓋 2026-12-09 的 PPTX／PDF。
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest`、`node scripts/check-tracked-secrets.cjs` 全綠；staging 沒有 participant data、影片、frames、pose dumps。
- [ ] 舊的 `cadence-trustworthiness` 文件仍可追溯；不把 exploratory 結果標成主要 claim。
