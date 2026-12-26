# 影片變差時的步頻量測：重跑說明

這份文件說明怎麼重做「影片變差、修復、再量步頻」的研究。研究內容與限制寫在
[論文稿件](research-paper/paper.md)，規格與每張工單的紀錄在
`.scratch/image-robust-cadence/`。輸出只是量測與決策支援，不是診斷。

## 安裝

需要 `uv`、`ffmpeg`、LibreOffice（產生 PDF）和 NVIDIA 顯示卡。訓練另外需要約 34 GB 放
REDS；顯示記憶體 6 GB 足夠重做步頻量測，訓練時每張顯示卡是 8 GB。

```bash
uv sync --group vision --group pose --group flow
```

YOLO 的套件是 AGPL-3.0，由 `scripts/yolo_pose_worker.py` 自動在獨立環境執行；各模型的權重
與授權見 [姿態模型與授權](pose-models.md)。

## 資料

| 資料 | 用途 | 授權 | 放在哪裡 |
|---|---|---|---|
| TOAGA 走路影片與骨架 | 量步頻；參考值來自慣性感測器 | CC0 | 本機，不進版控 |
| REDS（`train_sharp`、`val_sharp`） | 訓練修復網路、挑選傳統方法 | CC BY 4.0 | 本機，不進版控 |
| Health&Gait | 檢查光流能不能用在另一個資料集；用資料集附的光流圖，讀法為側面影片另外設計 | 依原資料集條款 | 本機，不進版控 |

高齡者影片、影格、骨架檔與網路權重都只留在本機。公開的 `results/` 只有彙總數字，由
`publish-results` 移除參與者與逐段資料後產生。

## 執行順序

每個指令都用 `uv run gait <指令> --help` 查看參數。正式結果必須由已提交的程式產生。

| 步驟 | 指令 | 公開結果 |
|---|---|---|
| 1. 找出每趟走路在影片中的位置 | `video-poses`、`align-clips` | `clip_alignment.json` |
| 2. 用光流量步頻，選定設定（S1） | `flow-clips`、`flow-validate` | `flow_validation.json` |
| 3. 比較姿態模型 | `video-poses`、`pose-cadence`、`compare-models` | `model_comparison.json` |
| 3a. 檢查縮小影格有沒有改變步頻 | `video-poses --frame-height-px`、`pose-cadence`、`compare-frame-sizes` | `frame_size_check.json` |
| 4. 六種劣化的影響 | `treated-clips`、`degradation-gate` | `degradation_gate.json` |
| 5. 替每種劣化選一種傳統修復 | `choose-restoration` | `restoration_choice.json` |
| 6. 選動作目標的權重與步數 | `train-restoration`、`evaluate-restoration`、`choose-motion-weight`、`choose-training-steps` | `motion_weight.json`、`training_steps.json` |
| 7. 正式訓練，在一般影片上比較（S2） | `train-restoration`、`evaluate-restoration` | `restoration_reds.json` |
| 8. 修復後重新量步頻（S3） | `treated-clips`、`compare-restorations` | `restoration_comparison.json` |
| 9. 光流能不能抓出量錯（S4） | `cross-check` | `cross_check.json` |
| 10. 延伸檢查 | `health-gait-plan`、`health-gait-flow`、`compare-anomaly-networks`、`repair-labels`、`clinical-trends` | 依序為 `health_gait_flow_plan.json`、`health_gait_flow.json`、`anomaly_networks.json`、`label_repair.json`、`clinical_trends.json` |
| 11. 圖與論文 | `research-figures`、`research-paper` | `figures/figures.manifest.json`；圖檔、DOCX 與 PDF 不進版控 |

`flow-cadence`（量單一影片）與 `degrade`（只產生變差的影片）是單獨試用的工具，不在正式流程裡。

第 4、8 步最花時間：每一輪要用四個姿態模型加上光流，重新處理 100 趟走路。
`treated-clips` 中斷後再執行一次，會跳過已完成的影片。

## 論文的數字從哪裡來

`docs/research-paper/paper.md` 沒有手打的量測數字。每個數字都寫成
`{{結果檔:鍵:鍵|格式}}`，`research-paper` 產生論文時才從 `results/` 填入，並把用到的每個
數字寫進執行清單。以下情況會停止，不產生論文：

- 找不到數字，或結果來自尚未提交的程式
- 寫成「減少」的數字變成增加
- 圖和目前的結果檔不是同一次的內容
- 引用的文獻不在書目檔，或超過 5 頁

書目檔由 Zotero 的「Gait-Analysis」資料夾產生。

## 使用結果時要記得

- 只有 11 位參與者，都是正面或背面視角，影格率每秒 24 到 30 格。
- 劣化是用程式加的，不等於真實的昏暗或晃動。
- 100 趟裡有量不出來的走路。誤差只算量得出來的，所以要和量得出的趟數一起看。
- 步頻損失把量不出來算 20、誤差超過 20 步算 40，是人為的設定，不是實際誤差。
