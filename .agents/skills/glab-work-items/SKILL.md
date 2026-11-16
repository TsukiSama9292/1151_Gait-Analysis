---
name: glab-work-items
description: Use when submitting, checking, or closing GitLab Work Items with glab work-items. Triggers on glab 提交、Work Items、查 work item、是否已解決.
---

## 提交

```bash
glab work-items create --type issue -t "<標題>" -d "<描述>"
glab work-items create --type task -t "<標題>" -d "<描述>"
```

`--type` 必填（`issue`、`task`、`epic` 等）。跨專案加 `-R OWNER/REPO`，group 層級改用 `-g GROUP`。

## 檢查是否有內容

```bash
glab work-items list --type issue --state opened
glab work-items list --type issue --state all -R OWNER/REPO
```

`--state` 預設只列 `opened`；要含已關閉用 `--state all`，只看已解決用 `--state closed`。

## 已解決即關閉

`work-items update` 無關閉參數，issue 型用：

```bash
glab issue close <iid>
```
