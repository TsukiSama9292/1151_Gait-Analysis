# 07 — Health&Gait ingest 與抽樣

**What to build:** 從 Health&Gait 抽出 40 位 × 2 段（UGS＋FGS）共 80 clips，完成三個模型的 pose 輸入與共同骨架對齊，並以中央 80% 時間窗產生可供外部驗證的序列。

**Blocked by:** 06 — Pose-level 壓力測試.

**Status:** ready-for-agent

- [ ] 抽樣在推論前凍結：40 位、每位 1 段 UGS＋1 段 FGS；分層依官方 Age／Sex partitions，否則用 <40、40–59、60–79、≥80
- [ ] 隨機種子、participant ID、clip ID 與抽樣檔雜湊寫進 manifest；看到結果後不得改抽樣
- [ ] 下載範圍、27 個分割檔清單與雜湊記錄；只保存分析所需檔案
- [ ] AlphaPose 使用官方 released JSON；格式無法對齊時才重跑，並記錄原因
- [ ] OpenPose 與 Detectron2 對 80 段影片推論，輸出 COCO 17 keypoints；模型版本、weights、config、推論參數進 manifest
- [ ] 三個格式映射到共同 COCO 17：踝關節 index 15／16、左右不交換、y 軸方向一致；mapping fixture 測試通過
- [ ] 中央 80% 時間窗為主要分析；用 pose 軌跡確認中間段穩定前進；全段與中央 60% 列為敏感度
- [ ] 80 clips × 3 模型全部產生序列，缺漏者標記原因，不以空白補齊
- [ ] 若 OpenPose／Detectron2 在 Day 10 前未完成，降級為 AlphaPose-only 並如實記錄，不冒充三模型結果
- [ ] `uv run ruff check .`、`uv run ruff format --check .`、`uv run pytest` 綠燈
