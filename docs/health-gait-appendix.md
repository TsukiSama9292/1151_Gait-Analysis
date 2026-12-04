# Health&Gait 單模型附錄

- 這是 AlphaPose-only 的 cadence portability check，不是 full-scheme transport。
- 分析單位是 participant×speed；reference 是 participant-level OptoGait cadence。

## 整體一致性

| 指標 | 值 |
|---|---:|
| 可用 participant×speed units | 41 |
| MAE (steps/min) | 20.89 |
| Bias (steps/min) | 11.44 |
| LoA (steps/min) | -56.31 to 79.19 |
| MAE 95% CI (steps/min) | 12.62 to 30.38 |
| Pearson r | 0.23 |
| Pearson r 95% CI | -0.23 to 0.69 |

## 速度分層

| 速度 | n | MAE (steps/min) | Bias (steps/min) | LoA (steps/min) | r |
|---|---:|---:|---:|---:|---:|
| FGS | 13 | 11.83 | 0.97 | -30.11 to 32.05 | 0.51 |
| UGS | 28 | 25.10 | 16.30 | -61.64 to 94.24 | -0.36 |

## 覆蓋率與資料品質

| 指標 | 值 |
|---|---:|
| 有 reference 的 participant×speed units | 41 |
| 平均 clip 覆蓋率 | 0.92 |
| 最低 clip 覆蓋率 | 0.50 |
| 全部 clip 被接受的 units | 31 |
| 完全沒有可用 clip 的 units | 0 |
| Clip 讀取／管線錯誤 | 0 |
| 平均左腳踝缺值比例 | 0.00 |
| 平均右腳踝缺值比例 | 0.00 |

## 邊界與 confound

- 年齡分布：<40: 38、40-59: 2、60-79: 1、>=80: 0；usable units 中 38 個小於 40 歲。
- Clip 長度（source，含端點）：2.90 to 6.90 秒；短 clip 會放大事件偵測誤差。
- 只有 AlphaPose、沒有來源 RGB；ESS=1、沒有 fusion、沒有 common-mode。
- 不能回答 RQ4，也不是 L4 主證據；不能說這是 external validation 或臨床驗證。

## Provenance

- Run ID：`20261204T154302774653Z-eabc3a3e-8d22b0`。
- Git commit：`08d866fa4aa51b61b457570c14ac915d563217e6`。
- Config SHA256：`eabc3a3e2f8460192cfd9ebc5755d9e629cd6e32dbf422438ef56630892667ea`。
- Pose manifest：`results/health_gait_appendix.pose_manifest.json`（SHA256 `3e2f7e5777918c29901167c5c683fe9a8e886a6379ff7d255d10984deaa77121`）。
- Source rate：30 Hz；camera view：unknown；calibration：`not_applicable`。
