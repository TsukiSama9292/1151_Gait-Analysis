# Git Hooks — commit → gate → push 流程

每次 `git commit` 都會跑 gate，`git push` 由 post-commit hook 在全量通過後
自動做。不要用 `--no-verify` 繞過：post-commit 的全量檢查一樣會擋下自動
推送，只會留下一個推不出去的 commit。

## pre-commit（`.pre-commit-config.yaml`，追蹤中）

1. **`build-agents-md`**：用 `node scripts/build-agents-md.cjs` 把
   `.opencode/prompts/AGENTS.md`（頭）＋其餘 `*.md`（字母排序）組合成根目錄
   `AGENTS.md`，並 `git add` 暫存。根目錄檔是生成物，手改會被覆蓋——只改
   fragments。hook 暫存新內容時本次提交會被擋下（`files were modified`），
   直接再 `commit` 一次即含新版。
2. **Python gates**：改 `src/`、`tests/` 或 `pyproject.toml` 時跑
   `uv run ruff check .`、`uv run ruff format --check .`、`uv run --group vision pytest`。
3. **secrets**：無 `files:` 過濾，每次提交必跑。

新 clone 安裝一次：`uvx pre-commit install`（或 `pre-commit install`）。

## post-commit（自動推送，local-only＋追蹤備份）

- 實際生效檔是 `.git/hooks/post-commit`（各 clone 本地，不進版控）；
  追蹤中的 source of truth 是 `scripts/git-hooks/post-commit.sh`，
  兩邊內容保持一致，新 clone 裝一次：
  `cp scripts/git-hooks/post-commit.sh .git/hooks/post-commit`。
- 行為：跑 `pre-commit run --all-files` 全量 gate，exit 0 才 `git push`；
  失敗只跳過推送，不會撤銷 commit。
- 不推送測試：`AUTO_PUSH_DRY_RUN=1 sh .git/hooks/post-commit`。

## 常用手動指令

```bash
node scripts/build-agents-md.cjs   # 重建根 AGENTS.md（冪等）
node scripts/check-tracked-secrets.cjs
uv run --group vision pytest
git status --short
```
